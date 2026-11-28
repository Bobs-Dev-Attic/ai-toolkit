"""
compare_samples.py — measure how much a run's generated SAMPLES resemble its
training DATASET, retroactively, from images already on disk.

This is the post-hoc counterpart to the live likeness metric logged during
training (see toolkit.likeness). It does NOT touch the trainer and, by default,
runs on the CPU so it never competes with an in-progress job for VRAM.

Samples are named "<timestamp>__<step>_<index>.<ext>", so results are grouped by
training step to give a resemblance-over-steps trend. The embedding/similarity
core (ArcFace face identity + optional open_clip) lives in toolkit.likeness and
is shared with the trainer.

Output: newline-delimited JSON events on stdout (progress/sample), a final
{"type":"result", ...} summary, and (with --output) that summary written to disk
so the UI can cache it.
"""

import argparse
import json
import os
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

# Only our emit() should reach real stdout — model loaders print banners that
# would corrupt the NDJSON stream. Capture real stdout, then point sys.stdout at
# stderr so stray prints are harmless noise the Node parser ignores.
_REAL_STDOUT = sys.stdout
sys.stdout = sys.stderr

# Make `import toolkit.likeness` work regardless of how the script is launched.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

try:
    import truststore

    truststore.inject_into_ssl()
except Exception:
    pass

from toolkit.likeness import LikenessScorer, find_dataset_images, mean  # noqa: E402

SAMPLE_RE = re.compile(r"__(\d+)_(\d+)\.(jpg|jpeg|png|webp)$", re.IGNORECASE)


def emit(event: dict) -> None:
    _REAL_STDOUT.write(json.dumps(event) + "\n")
    _REAL_STDOUT.flush()


def die(message: str) -> None:
    emit({"type": "error", "message": message})
    sys.exit(1)


def find_sample_images(samples_dir: Path, only_step):
    out = []
    if not samples_dir.is_dir():
        return out
    for p in sorted(samples_dir.iterdir()):
        if not p.is_file():
            continue
        m = SAMPLE_RE.search(p.name)
        if not m:
            continue
        step, index = int(m.group(1)), int(m.group(2))
        if only_step is not None and step != only_step:
            continue
        out.append({"path": p, "step": step, "index": index})
    out.sort(key=lambda s: (s["step"], s["index"]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples-dir", required=True)
    ap.add_argument("--dataset-dir", action="append", default=[], help="repeatable")
    ap.add_argument("--device", default="cpu", help="cpu (default) or cuda; cpu avoids disturbing a running job")
    ap.add_argument("--face-model", default="buffalo_l")
    ap.add_argument("--max-dataset", type=int, default=80, help="cap dataset images for speed")
    ap.add_argument("--step", type=int, default=None, help="only this training step (default: all)")
    ap.add_argument("--no-clip", action="store_true", help="skip CLIP, face-only")
    ap.add_argument("--output", default=None, help="also write the summary JSON here")
    args = ap.parse_args()

    samples = find_sample_images(Path(args.samples_dir), args.step)
    if not samples:
        die("No generated samples found for this run yet.")

    dataset_images = find_dataset_images(args.dataset_dir, args.max_dataset)
    if not dataset_images:
        die("No dataset images found. Check the job's dataset folder(s).")

    emit({"type": "progress", "phase": "start",
          "message": f"{len(samples)} samples vs {len(dataset_images)} dataset images (device={args.device})"})

    scorer = LikenessScorer(
        dataset_dirs=args.dataset_dir,
        device=args.device,
        use_clip=not args.no_clip,
        max_dataset=args.max_dataset,
        face_model=args.face_model,
        log=lambda m: emit({"type": "progress", "phase": "load", "message": m}),
    )
    emit({"type": "progress", "phase": "load", "message": "building dataset embeddings (CLIP may download ~350MB first run)"})
    scorer._ensure_built()

    if scorer.face is not None and not scorer.face_available:
        emit({"type": "progress", "phase": "dataset", "message": "no faces detected in dataset — face score disabled"})
    if not scorer.face_available and not scorer.clip_available:
        die("No embedding model could score the dataset (face and CLIP both unavailable).")

    sample_rows = []
    for i, s in enumerate(samples):
        r = scorer.score_image(s["path"])
        row = {
            "file": s["path"].name,
            "step": s["step"],
            "index": s["index"],
            "face_sim": round(r["face"], 4) if r["face"] is not None else None,
            "clip_sim": round(r["clip"], 4) if r["clip"] is not None else None,
            "nearest": r["nearest"],
        }
        sample_rows.append(row)
        emit({"type": "sample", **row})
        emit({"type": "progress", "phase": "samples", "done": i + 1, "total": len(samples)})

    steps = sorted({r["step"] for r in sample_rows})
    step_rows = []
    for st in steps:
        rs = [r for r in sample_rows if r["step"] == st]
        fvals = [r["face_sim"] for r in rs]
        cvals = [r["clip_sim"] for r in rs]
        step_rows.append({
            "step": st,
            "n_samples": len(rs),
            "face_sim": round(mean(fvals), 4) if mean(fvals) is not None else None,
            "face_sim_n": len([v for v in fvals if v is not None]),
            "clip_sim": round(mean(cvals), 4) if mean(cvals) is not None else None,
        })

    latest = step_rows[-1] if step_rows else None
    summary = {
        "type": "result",
        "ok": True,
        "device": args.device,
        "face_available": scorer.face_available,
        "clip_available": scorer.clip_available,
        "dataset_count": scorer.dataset_count,
        "dataset_faces": len(scorer.ds_face_paths),
        "steps": step_rows,
        "latest": {
            "step": latest["step"],
            "face_sim": latest["face_sim"],
            "clip_sim": latest["clip_sim"],
        } if latest else None,
        "samples": sample_rows,
        "generated_at": datetime.now(timezone.utc).isoformat(),
    }

    if args.output:
        try:
            Path(args.output).parent.mkdir(parents=True, exist_ok=True)
            with open(args.output, "w", encoding="utf-8") as f:
                json.dump({k: v for k, v in summary.items() if k != "type"}, f, indent=2)
        except Exception as e:
            emit({"type": "progress", "phase": "save", "message": f"could not write cache: {e}"})

    emit(summary)
    emit({"type": "end"})


if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except Exception as e:  # pragma: no cover
        emit({"type": "error", "message": f"{type(e).__name__}: {e}"})
        sys.exit(1)
