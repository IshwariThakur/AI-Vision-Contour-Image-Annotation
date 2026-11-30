"""Download Grounding DINO once into weights/ so the app can run it locally.

    python -m scripts.download_grounding_dino                       # grounding-dino-tiny
    python -m scripts.download_grounding_dino --out ../weights/grounding-dino-tiny

This only downloads files from Hugging Face; the app then loads them with
local_files_only=True and never sends images anywhere. SOURCE.json records the
exact model revision (commit), the licence from the model card, the
transformers version and the SHA-256 of the weights, for the report.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model-id", default="IDEA-Research/grounding-dino-tiny")
    ap.add_argument("--revision", default=None, help="commit to download (default: the current main commit)")
    ap.add_argument("--out", type=Path, default=REPO / "weights" / "grounding-dino-tiny")
    args = ap.parse_args()

    try:
        import transformers
        from huggingface_hub import HfApi
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor
    except ImportError as e:
        sys.exit(f"missing package ({e}). Install it first: pip install -r requirements-detector.txt")

    if (args.out / "config.json").exists():
        sys.exit(f"{args.out} already contains a model; delete the folder to download again")
    info = HfApi().model_info(args.model_id, revision=args.revision)
    revision = info.sha
    licence = getattr(info.card_data, "license", None) if info.card_data else None
    print(f"downloading {args.model_id} @ {revision} (licence on model card: {licence or 'see model card'})")
    processor = AutoProcessor.from_pretrained(args.model_id, revision=revision)
    model = AutoModelForZeroShotObjectDetection.from_pretrained(args.model_id, revision=revision)
    args.out.mkdir(parents=True, exist_ok=True)
    processor.save_pretrained(args.out)
    model.save_pretrained(args.out, safe_serialization=True)
    weights = sorted(args.out.glob("*.safetensors"))
    source = {
        "model_id": args.model_id, "revision": revision, "licence": licence,
        "url": f"https://huggingface.co/{args.model_id}",
        "downloaded_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "transformers_version": transformers.__version__,
        "weights": {w.name: {"bytes": w.stat().st_size, "sha256": sha256(w)} for w in weights},
        "weights_sha256": sha256(weights[0]) if len(weights) == 1 else None,
    }
    (args.out / "SOURCE.json").write_text(json.dumps(source, indent=1))
    # prove that the saved folder loads on its own, without the internet
    AutoProcessor.from_pretrained(args.out, local_files_only=True)
    AutoModelForZeroShotObjectDetection.from_pretrained(args.out, local_files_only=True)
    total = sum(w["bytes"] for w in source["weights"].values()) / 1e6
    print(f"saved to {args.out} ({total:.0f} MB of weights) and loaded again from disk: OK")


if __name__ == "__main__":
    main()
