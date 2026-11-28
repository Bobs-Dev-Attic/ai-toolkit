"""
toolkit.likeness — measure how much generated images resemble a training
dataset, by embedding cosine similarity.

Shared core used by both:
  * scripts/compare_samples.py  — post-hoc, from the analysis UI
  * jobs/process/BaseSDTrainProcess — live, logged as a metric at sample time

Two complementary signals, each a cosine similarity in [-1, 1]:
  * face — ArcFace identity (InsightFace). Offline, best for people/characters.
  * clip — open_clip ViT-B/32 general visual match. Needs a one-time weight
           download; optional so training never stalls on a fetch.

Everything defaults to CPU so a running training job is never starved of VRAM.
"""

from pathlib import Path

import numpy as np

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}


def _noop(*_args, **_kwargs):
    pass


def find_dataset_images(dirs, limit: int = 0):
    """Collect unique images across folders; evenly subsample if over `limit`."""
    images = []
    seen = set()
    for d in dirs:
        if not d:
            continue
        base = Path(d)
        if not base.is_dir():
            continue
        for p in sorted(base.rglob("*")):
            if (
                p.is_file()
                and p.suffix.lower() in IMAGE_EXTENSIONS
                and not p.name.startswith(".")
            ):
                rp = str(p.resolve())
                if rp not in seen:
                    seen.add(rp)
                    images.append(p)
    if limit and len(images) > limit:
        step = len(images) / float(limit)
        images = [images[int(i * step)] for i in range(limit)]
    return images


def load_bgr(path):
    """Load an image as an HxWx3 BGR uint8 array (what InsightFace expects)."""
    try:
        import cv2

        img = cv2.imread(str(path))
        if img is not None:
            return img
    except Exception:
        pass
    try:
        from PIL import Image

        rgb = np.array(Image.open(path).convert("RGB"))
        return rgb[:, :, ::-1].copy()
    except Exception:
        return None


def max_cosine(vec, matrix):
    """Max cosine of a unit vec against rows of a unit matrix; returns (val, idx)."""
    if vec is None or matrix is None or len(matrix) == 0:
        return None, None
    sims = matrix @ vec
    idx = int(np.argmax(sims))
    return float(sims[idx]), idx


def mean(values):
    vals = [v for v in values if v is not None]
    return float(sum(vals) / len(vals)) if vals else None


class FaceEmbedder:
    """ArcFace identity embeddings via InsightFace. CPU by default."""

    def __init__(self, model_name: str = "buffalo_l", device: str = "cpu"):
        from insightface.app import FaceAnalysis

        providers = (
            ["CUDAExecutionProvider", "CPUExecutionProvider"]
            if device == "cuda"
            else ["CPUExecutionProvider"]
        )
        ctx_id = 0 if device == "cuda" else -1
        self.app = FaceAnalysis(name=model_name, providers=providers)
        self.app.prepare(ctx_id=ctx_id, det_size=(640, 640))

    def embed(self, path):
        """L2-normalized embedding of the largest face in the image, or None."""
        img = load_bgr(path)
        if img is None:
            return None
        faces = self.app.get(img)
        if not faces:
            return None

        def area(f):
            x1, y1, x2, y2 = f.bbox
            return max(0.0, (x2 - x1)) * max(0.0, (y2 - y1))

        face = max(faces, key=area)
        emb = getattr(face, "normed_embedding", None)
        if emb is None:
            emb = face.embedding / (np.linalg.norm(face.embedding) + 1e-9)
        return np.asarray(emb, dtype=np.float32)


class ClipEmbedder:
    """open_clip ViT-B/32 image embeddings. Needs weights (download once)."""

    def __init__(self, device: str = "cpu"):
        import open_clip
        import torch

        self.torch = torch
        self.device = device
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(
            "ViT-B-32", pretrained="openai"
        )
        self.model.eval().to(device)

    def embed(self, path):
        from PIL import Image

        try:
            pil = Image.open(path).convert("RGB")
        except Exception:
            return None
        x = self.preprocess(pil).unsqueeze(0).to(self.device)
        with self.torch.no_grad():
            feat = self.model.encode_image(x)
            feat = feat / feat.norm(dim=-1, keepdim=True)
        return feat.squeeze(0).float().cpu().numpy().astype(np.float32)


class LikenessScorer:
    """
    Holds dataset embeddings and scores generated images against them.

    Built lazily on first use so construction is cheap. Designed to never raise
    into a training loop: on any failure it logs via `log` and the affected
    signal becomes unavailable (None).
    """

    def __init__(
        self,
        dataset_dirs,
        device: str = "cpu",
        use_clip: bool = True,
        max_dataset: int = 80,
        face_model: str = "buffalo_l",
        log=_noop,
    ):
        self.dataset_dirs = [d for d in (dataset_dirs or []) if d]
        self.device = device
        self.use_clip = use_clip
        self.max_dataset = max_dataset
        self.face_model = face_model
        self.log = log or _noop

        self._built = False
        self.face = None
        self.clip = None
        self.ds_face_mat = None
        self.ds_face_paths = []
        self.ds_clip_mat = None
        self.dataset_count = 0

    @property
    def face_available(self):
        return self.ds_face_mat is not None

    @property
    def clip_available(self):
        return self.ds_clip_mat is not None

    def _ensure_built(self):
        if self._built:
            return
        self._built = True  # even on failure, don't retry every sample cycle

        images = find_dataset_images(self.dataset_dirs, self.max_dataset)
        self.dataset_count = len(images)
        if not images:
            self.log("likeness: no dataset images found; scoring disabled")
            return

        try:
            self.face = FaceEmbedder(self.face_model, device=self.device)
        except Exception as e:
            self.log(f"likeness: face model unavailable ({e})")
            self.face = None

        if self.use_clip:
            try:
                self.clip = ClipEmbedder(self.device)
            except Exception as e:
                self.log(f"likeness: CLIP unavailable, face-only ({e})")
                self.clip = None

        ds_face, ds_clip = [], []
        for p in images:
            if self.face is not None:
                try:
                    fe = self.face.embed(p)
                except Exception:
                    fe = None
                if fe is not None:
                    ds_face.append(fe)
                    self.ds_face_paths.append(p)
            if self.clip is not None:
                try:
                    ce = self.clip.embed(p)
                except Exception:
                    ce = None
                if ce is not None:
                    ds_clip.append(ce)

        self.ds_face_mat = np.stack(ds_face) if ds_face else None
        self.ds_clip_mat = np.stack(ds_clip) if ds_clip else None
        self.log(
            f"likeness: dataset embedded ({len(self.ds_face_paths)} faces, "
            f"{len(ds_clip)} clip, of {self.dataset_count} images)"
        )

    def score_image(self, path):
        """Return {'face': float|None, 'clip': float|None, 'nearest': str|None}."""
        self._ensure_built()
        face_sim = nearest = clip_sim = None
        if self.face_available and self.face is not None:
            try:
                se = self.face.embed(path)
            except Exception:
                se = None
            face_sim, idx = max_cosine(se, self.ds_face_mat)
            if idx is not None:
                nearest = self.ds_face_paths[idx].name
        if self.clip_available and self.clip is not None:
            try:
                ce = self.clip.embed(path)
            except Exception:
                ce = None
            clip_sim, _ = max_cosine(ce, self.ds_clip_mat)
        return {"face": face_sim, "clip": clip_sim, "nearest": nearest}

    def score_images(self, paths):
        """
        Score a batch and return per-image rows plus the mean of each signal.
        Safe to call with no dataset models loaded (returns None means).
        """
        self._ensure_built()
        rows = []
        for p in paths:
            r = self.score_image(p)
            r["file"] = Path(p).name
            rows.append(r)
        return {
            "face": mean([r["face"] for r in rows]),
            "clip": mean([r["clip"] for r in rows]),
            "face_n": len([r for r in rows if r["face"] is not None]),
            "per_image": rows,
            "face_available": self.face_available,
            "clip_available": self.clip_available,
            "dataset_count": self.dataset_count,
            "dataset_faces": len(self.ds_face_paths),
        }
