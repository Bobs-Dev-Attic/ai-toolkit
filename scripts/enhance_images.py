"""
enhance_images.py — unified dataset image enhancer.

One tool, several model families, selectable per image:

  Tier 1 (standalone, runs in this env via spandrel — validated):
    * general SR      — Real-ESRGAN / 4x-UltraSharp / SwinIR-class nets
    * face restoration — GFPGAN / CodeFormer, with InsightFace detect→align→
                         restore→paste-back so only faces are reconstructed

  Tier 2 (bridged to the user's ComfyUI — heavy diffusion, reuses working nodes):
    * SeedVR2 — one-step diffusion restoration (ComfyUI native node)
    * SUPIR   — SDXL-based diffusion restoration (ComfyUI workflow)

Design notes
------------
* `--list-models` prints the catalog as JSON (no model load) so the UI/route can
  render the picker and compute time estimates from one source of truth.
* Emits newline-delimited JSON events compatible with the streaming dataset UI,
  including per-image `seconds` so estimates can be sanity-checked.
* Device defaults to CUDA when present (dataset prep is usually done between
  training runs); pass --device cpu to stay off the GPU.
"""

import argparse
import json
import os
import sys
import threading
import time
from pathlib import Path

try:
    import truststore

    truststore.inject_into_ssl()
except ImportError:
    pass

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
from PIL import Image

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}

# --------------------------------------------------------------------------- #
# Model catalog — the single source of truth for both execution and the UI.
#
# est coefficients are rough seconds-per-megapixel used only for the UI's time
# estimate (hardware varies widely, so the UI labels them "~"); load_s is a flat
# model-load/warmup cost. They are deliberately conservative.
# --------------------------------------------------------------------------- #
# est is per-device {per_mp, per_image, load} in seconds. UI estimate:
#   load + sum_over_images(per_mp * megapixels_i + per_image)
# Coefficients calibrated from measured runs on this machine (RTX PRO 4500):
# ESRGAN x4 ~200 s/MP CPU / ~15 s/MP GPU, x2 ~90/~4, face ~0.5 s/img GPU.
# "cpu": null => CPU unsupported (diffusion runs on ComfyUI's GPU).
CATALOG = [
    # ---- Tier 1: general super-resolution (spandrel) --------------------- #
    {
        "id": "realesrgan_x4plus", "label": "Real-ESRGAN x4+", "tier": "general",
        "type": "spandrel_sr", "scale": 4, "vram_gb": 2,
        "source": {"kind": "hf", "repo": "lllyasviel/Annotators", "file": "RealESRGAN_x4plus.pth", "size": 67_000_000},
        "est": {"cpu": {"per_mp": 190, "per_image": 1, "load": 4}, "gpu": {"per_mp": 15, "per_image": 1, "load": 5}},
        "desc": "Reliable general upscaler, good default.",
    },
    {
        "id": "realesrgan_x2", "label": "Real-ESRGAN x2", "tier": "general",
        "type": "spandrel_sr", "scale": 2, "vram_gb": 2,
        "source": {"kind": "hf", "repo": "ai-forever/Real-ESRGAN", "file": "RealESRGAN_x2.pth", "size": 67_000_000},
        "est": {"cpu": {"per_mp": 90, "per_image": 1, "load": 4}, "gpu": {"per_mp": 4, "per_image": 1, "load": 5}},
        "desc": "2x when you want less enlargement.",
    },
    {
        "id": "ultrasharp_x4", "label": "4x-UltraSharp", "tier": "general",
        "type": "spandrel_sr", "scale": 4, "vram_gb": 2,
        "source": {"kind": "hf", "repo": "uwg/upscaler", "file": "ESRGAN/4x-UltraSharp.pth", "size": 67_000_000},
        "est": {"cpu": {"per_mp": 200, "per_image": 1, "load": 4}, "gpu": {"per_mp": 15, "per_image": 1, "load": 5}},
        "desc": "Crisper detail; popular for photos.",
    },
    {
        "id": "nmkd_siax_x4", "label": "4x NMKD-Siax", "tier": "general",
        "type": "spandrel_sr", "scale": 4, "vram_gb": 2,
        "source": {"kind": "hf", "repo": "uwg/upscaler", "file": "ESRGAN/4x_NMKD-Siax_200k.pth", "size": 67_000_000},
        "est": {"cpu": {"per_mp": 200, "per_image": 1, "load": 4}, "gpu": {"per_mp": 15, "per_image": 1, "load": 5}},
        "desc": "Handles mild compression/noise well.",
    },
    # ---- Tier 1: face restoration (spandrel + InsightFace) --------------- #
    # per_image covers face detection + ~1 restored face; multi-face images cost
    # a little more than estimated.
    {
        "id": "gfpgan_1_4", "label": "GFPGAN v1.4 (faces)", "tier": "face",
        "type": "spandrel_face", "scale": 1, "vram_gb": 2,
        "source": {"kind": "url", "url": "https://github.com/TencentARC/GFPGAN/releases/download/v1.3.0/GFPGANv1.4.pth", "size": 348_000_000},
        "est": {"cpu": {"per_mp": 0, "per_image": 3, "load": 6}, "gpu": {"per_mp": 0, "per_image": 0.5, "load": 6}},
        "desc": "Reconstructs faces only; best for people/characters.",
    },
    {
        "id": "codeformer", "label": "CodeFormer (faces)", "tier": "face",
        "type": "spandrel_face", "scale": 1, "vram_gb": 2,
        "source": {"kind": "url", "url": "https://github.com/sczhou/CodeFormer/releases/download/v0.1.0/codeformer.pth", "size": 376_000_000},
        "est": {"cpu": {"per_mp": 0, "per_image": 3, "load": 6}, "gpu": {"per_mp": 0, "per_image": 0.5, "load": 6}},
        "desc": "Face restoration with strong identity fidelity.",
    },
    # ---- Tier 2: diffusion restoration (bridged to ComfyUI) -------------- #
    # Runs on ComfyUI's GPU regardless of the device selector; "cpu": null.
    {
        "id": "seedvr2_3b", "label": "SeedVR2 3B (diffusion)", "tier": "diffusion",
        "type": "comfyui", "scale": 2, "vram_gb": 12,
        "comfyui": {"template": "seedvr2_3b.json"},
        "est": {"cpu": None, "gpu": {"per_mp": 8, "per_image": 3, "load": 30}},
        "desc": "One-step diffusion restoration. Needs ComfyUI running.",
    },
    {
        "id": "supir", "label": "SUPIR (diffusion)", "tier": "diffusion",
        "type": "comfyui", "scale": 2, "vram_gb": 20,
        "comfyui": {"template": "supir.json"},
        "est": {"cpu": None, "gpu": {"per_mp": 20, "per_image": 5, "load": 45}},
        "desc": "Highest quality, heaviest. Needs ComfyUI running.",
    },
]
CATALOG_BY_ID = {m["id"]: m for m in CATALOG}

_emit_lock = threading.Lock()


def emit(event: dict) -> None:
    with _emit_lock:
        sys.stdout.write(json.dumps(event) + "\n")
        sys.stdout.flush()


def public_catalog():
    """Catalog trimmed to what the UI needs (no internal source URLs)."""
    out = []
    for m in CATALOG:
        out.append({
            "id": m["id"], "label": m["label"], "tier": m["tier"],
            "type": m["type"], "scale": m["scale"], "vram_gb": m["vram_gb"],
            "est": m["est"], "desc": m["desc"],
        })
    return out


def load_image_list(list_path: Path):
    images = []
    for raw in list_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line:
            continue
        p = Path(line)
        if p.suffix.lower() in IMAGE_EXTENSIONS and p.is_file():
            images.append(p)
    return images


# --------------------------------------------------------------------------- #
# Weight acquisition (HF hub or direct URL), with coarse download progress.
# --------------------------------------------------------------------------- #
def ensure_weights(source: dict) -> str:
    if source["kind"] == "hf":
        from huggingface_hub import hf_hub_download

        emit({"type": "model_download", "downloadedBytes": 0, "totalBytes": source.get("size", 0)})
        path = hf_hub_download(repo_id=source["repo"], filename=source["file"])
        emit({"type": "model_download", "downloadedBytes": source.get("size", 0), "totalBytes": source.get("size", 0)})
        return path

    # direct URL -> cache under the toolkit models dir
    url = source["url"]
    cache_dir = Path(__file__).resolve().parent.parent / "models" / "enhancers"
    cache_dir.mkdir(parents=True, exist_ok=True)
    dest = cache_dir / url.split("/")[-1]
    if dest.exists() and dest.stat().st_size > 0:
        return str(dest)
    emit({"type": "model_download", "downloadedBytes": 0, "totalBytes": source.get("size", 0)})
    from torch.hub import download_url_to_file

    download_url_to_file(url, str(dest), progress=False)
    emit({"type": "model_download", "downloadedBytes": source.get("size", 0), "totalBytes": source.get("size", 0)})
    return str(dest)


def pick_device(requested: str) -> torch.device:
    if requested == "cpu":
        return torch.device("cpu")
    if requested == "cuda" or requested == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
    return torch.device("cpu")


def downscale_to_max_side(image: Image.Image, max_side: int) -> Image.Image:
    if max_side <= 0:
        return image
    w, h = image.size
    if max(w, h) <= max_side:
        return image
    if w >= h:
        new_w, new_h = max_side, max(1, round(h * max_side / w))
    else:
        new_h, new_w = max_side, max(1, round(w * max_side / h))
    return image.resize((new_w, new_h), Image.LANCZOS)


def out_path(image_path: Path, mode: str, suffix: str) -> Path:
    if mode == "sidecar":
        return image_path.with_name(f"{image_path.stem}.{suffix}.png")
    return image_path.with_suffix(".png")


def maybe_replace(image_path: Path, dest: Path, mode: str):
    if mode == "replace" and dest != image_path and image_path.exists():
        try:
            os.remove(image_path)
        except OSError:
            pass


# --------------------------------------------------------------------------- #
# Tier 1a: general super-resolution via spandrel (with tiling for big images)
# --------------------------------------------------------------------------- #
def run_spandrel_sr(spec, images, device, max_side, output_mode):
    import numpy as np
    import spandrel

    weights = ensure_weights(spec["source"])
    emit({"type": "model_loading"})
    # Use the spandrel DESCRIPTOR as the callable, not desc.model: it normalizes
    # per-architecture output (tuple returns, [-1,1] vs [0,1] ranges) and pads to
    # the model's size requirements. Calling desc.model directly skips all that.
    desc = spandrel.ModelLoader().load_from_file(weights)
    desc.to(device)
    use_half = device.type == "cuda"
    if use_half:
        desc.model.half()
    scale = desc.scale

    def infer(arr):
        t = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(device)
        if use_half:
            t = t.half()
        out = desc(t)
        return out.clamp(0, 1).float().squeeze(0).permute(1, 2, 0).cpu().numpy()

    total = len(images)
    processed = 0
    for i, image_path in enumerate(images):
        emit({"type": "progress", "current": i + 1, "total": total, "image": str(image_path)})
        t0 = time.time()
        try:
            with Image.open(image_path) as op:
                src = op.convert("RGB")
            arr = np.array(src).astype("float32") / 255.0
            # Big GPUs have the VRAM to process far larger tiles; forcing 512 px
            # tiles adds heavy Python/blend overhead. Scale the tile to the device.
            tile = 1024 if device.type == "cuda" else 512
            out = infer_tiled(arr, infer, scale, device, tile=tile)
            result = Image.fromarray((out * 255.0).round().astype("uint8"))
            if max_side > 0:
                result = downscale_to_max_side(result, max_side)
            dest = out_path(image_path, output_mode, f"enhanced{scale}x")
            result.save(dest, "PNG", optimize=True)
            maybe_replace(image_path, dest, output_mode)
            processed += 1
            emit({"type": "image_done", "image": str(image_path), "output": str(dest),
                  "seconds": round(time.time() - t0, 2)})
        except Exception as e:
            emit({"type": "image_error", "image": str(image_path), "message": f"{type(e).__name__}: {e}"})
    emit({"type": "done", "processed": processed, "total": total})


def infer_tiled(arr, infer, scale, device, tile=512, overlap=32):
    """Tile large images to bound memory; seamless via overlap blending."""
    import numpy as np

    h, w, _ = arr.shape
    if max(h, w) <= tile:
        return infer(arr)
    out = np.zeros((h * scale, w * scale, 3), dtype="float32")
    weight = np.zeros((h * scale, w * scale, 1), dtype="float32")
    step = tile - overlap
    for y in range(0, h, step):
        for x in range(0, w, step):
            y2, x2 = min(y + tile, h), min(x + tile, w)
            patch = arr[y:y2, x:x2, :]
            res = infer(patch)
            oy, ox = y * scale, x * scale
            ph, pw, _ = res.shape
            # cosine feather so tile seams disappear
            fy = np.ones((ph, 1), dtype="float32")
            fx = np.ones((1, pw), dtype="float32")
            fade = int(overlap * scale)
            if fade > 0:
                ramp = np.linspace(0, 1, fade, dtype="float32")
                if y > 0:
                    fy[:fade, 0] = ramp
                if x > 0:
                    fx[0, :fade] = ramp
            mask = (fy @ fx)[:, :, None]
            out[oy:oy + ph, ox:ox + pw, :] += res * mask
            weight[oy:oy + ph, ox:ox + pw, :] += mask
    return np.clip(out / np.maximum(weight, 1e-6), 0, 1)


# --------------------------------------------------------------------------- #
# Tier 1b: face restoration via spandrel + InsightFace detect/align/paste
# --------------------------------------------------------------------------- #
def run_spandrel_face(spec, images, device, max_side, output_mode):
    import numpy as np
    import cv2
    import spandrel
    from insightface.app import FaceAnalysis
    from insightface.utils import face_align

    weights = ensure_weights(spec["source"])
    emit({"type": "model_loading"})
    # Descriptor-as-callable (see run_spandrel_sr): essential for face nets, whose
    # forward returns a tuple and whose output range is not [0,1].
    desc = spandrel.ModelLoader().load_from_file(weights)
    desc.to(device)
    use_half = device.type == "cuda"
    if use_half:
        desc.model.half()

    providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if device.type == "cuda" else ["CPUExecutionProvider"]
    fa = FaceAnalysis(name="buffalo_l", providers=providers)
    fa.prepare(ctx_id=0 if device.type == "cuda" else -1, det_size=(640, 640))

    def restore_face(face_bgr):
        rgb = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2RGB).astype("float32") / 255.0
        t = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).to(device)
        if use_half:
            t = t.half()
        out = desc(t)
        out = out.clamp(0, 1).float().squeeze(0).permute(1, 2, 0).cpu().numpy()
        out = (out * 255.0).round().astype("uint8")
        return cv2.cvtColor(out, cv2.COLOR_RGB2BGR)

    total = len(images)
    processed = 0
    for i, image_path in enumerate(images):
        emit({"type": "progress", "current": i + 1, "total": total, "image": str(image_path)})
        t0 = time.time()
        try:
            img = cv2.imread(str(image_path))
            if img is None:
                raise ValueError("could not read image")
            faces = fa.get(img)
            n_faces = 0
            result = img.copy()
            for face in faces:
                # align to 512 using 5-point kps; keep the affine to paste back
                aligned, M = face_align.norm_crop2(img, face.kps, image_size=512)
                restored = restore_face(aligned)
                if restored.shape[:2] != (512, 512):
                    restored = cv2.resize(restored, (512, 512))
                # inverse-warp the restored face back into the full image
                inv = cv2.invertAffineTransform(M)
                h, w = img.shape[:2]
                warped = cv2.warpAffine(restored, inv, (w, h), flags=cv2.INTER_LINEAR)
                mask = np.ones((512, 512), dtype="float32")
                mask = cv2.warpAffine(mask, inv, (w, h), flags=cv2.INTER_LINEAR)
                mask = cv2.GaussianBlur(mask, (0, 0), sigmaX=5)[:, :, None]
                result = (warped * mask + result * (1 - mask)).astype("uint8")
                n_faces += 1

            out_rgb = cv2.cvtColor(result, cv2.COLOR_BGR2RGB)
            pil = Image.fromarray(out_rgb)
            if max_side > 0:
                pil = downscale_to_max_side(pil, max_side)
            dest = out_path(image_path, output_mode, "faces")
            pil.save(dest, "PNG", optimize=True)
            maybe_replace(image_path, dest, output_mode)
            processed += 1
            emit({"type": "image_done", "image": str(image_path), "output": str(dest),
                  "faces": n_faces, "seconds": round(time.time() - t0, 2)})
        except Exception as e:
            emit({"type": "image_error", "image": str(image_path), "message": f"{type(e).__name__}: {e}"})
    emit({"type": "done", "processed": processed, "total": total})


# --------------------------------------------------------------------------- #
# Tier 2: bridge to the user's ComfyUI (SeedVR2 / SUPIR)
# --------------------------------------------------------------------------- #
def run_comfyui(spec, images, device, max_side, output_mode, comfy_url, templates_dir):
    from toolkit.comfy_bridge import ComfyBridge  # local, standalone helper

    template_path = Path(templates_dir) / spec["comfyui"]["template"]
    if not template_path.exists():
        emit({"type": "error", "message":
              f"ComfyUI workflow template missing: {template_path.name}. "
              f"Export a {spec['label']} workflow to {templates_dir} to enable it."})
        return

    bridge = ComfyBridge(comfy_url, log=lambda m: emit({"type": "progress", "message": m}))
    if not bridge.ping():
        emit({"type": "error", "message":
              f"ComfyUI not reachable at {comfy_url}. Start ComfyUI (with {spec['label']} nodes) and retry."})
        return

    total = len(images)
    processed = 0
    for i, image_path in enumerate(images):
        emit({"type": "progress", "current": i + 1, "total": total, "image": str(image_path)})
        t0 = time.time()
        try:
            dest = out_path(image_path, output_mode, spec["id"])
            bridge.run_image_workflow(template_path, str(image_path), str(dest), max_side=max_side)
            maybe_replace(image_path, dest, output_mode)
            processed += 1
            emit({"type": "image_done", "image": str(image_path), "output": str(dest),
                  "seconds": round(time.time() - t0, 2)})
        except Exception as e:
            emit({"type": "image_error", "image": str(image_path), "message": f"{type(e).__name__}: {e}"})
    emit({"type": "done", "processed": processed, "total": total})


def main():
    ap = argparse.ArgumentParser(description="Enhance dataset images (SR, face restoration, diffusion).")
    ap.add_argument("--list-models", action="store_true", help="print the model catalog as JSON and exit")
    ap.add_argument("--image-list")
    ap.add_argument("--model", choices=list(CATALOG_BY_ID.keys()))
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    ap.add_argument("--max-side", type=int, default=2048, help="clamp final longest side (0 disables)")
    ap.add_argument("--output-mode", default="sidecar", choices=["replace", "sidecar"])
    ap.add_argument("--comfy-url", default="http://127.0.0.1:8188")
    ap.add_argument("--templates-dir", default=str(Path(__file__).resolve().parent.parent / "comfy_templates"))
    args = ap.parse_args()

    if args.list_models:
        emit({"type": "catalog", "models": public_catalog()})
        return
    if not args.image_list or not args.model:
        emit({"type": "error", "message": "--image-list and --model are required"})
        sys.exit(1)

    images = load_image_list(Path(args.image_list))
    if not images:
        emit({"type": "done", "processed": 0, "total": 0})
        return

    spec = CATALOG_BY_ID[args.model]
    device = pick_device(args.device)
    emit({"type": "start", "model": spec["id"], "device": device.type, "count": len(images)})

    if spec["type"] == "spandrel_sr":
        run_spandrel_sr(spec, images, device, args.max_side, args.output_mode)
    elif spec["type"] == "spandrel_face":
        run_spandrel_face(spec, images, device, args.max_side, args.output_mode)
    elif spec["type"] == "comfyui":
        run_comfyui(spec, images, device, args.max_side, args.output_mode, args.comfy_url, args.templates_dir)
    else:
        emit({"type": "error", "message": f"unknown model type {spec['type']}"})
        sys.exit(1)


if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except Exception as e:
        emit({"type": "error", "message": f"{type(e).__name__}: {e}"})
        sys.exit(1)
