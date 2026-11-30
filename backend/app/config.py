"""Paths and settings, all overridable with environment variables so the same
code runs locally, on the DataLab kernel, or in Docker."""
import os
from pathlib import Path

REPO_DIR = Path(__file__).resolve().parents[2]

DATA_DIR = Path(os.environ.get("DATA_DIR", REPO_DIR / "data"))
IMAGES_DIR = DATA_DIR / "images"
CACHE_DIR = DATA_DIR / "cache"
DB_PATH = DATA_DIR / "annotator.db"

ALLOWED_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}

# Segment Anything (runs locally; the checkpoint is downloaded once, see README)
SAM_CHECKPOINT = Path(os.environ.get("SAM_CHECKPOINT", REPO_DIR / "weights" / "sam_vit_b_01ec64.pth"))
SAM_MODEL_TYPE = os.environ.get("SAM_MODEL_TYPE", "vit_b")          # vit_b | vit_l | vit_h
SAM_DEVICE = os.environ.get("SAM_DEVICE", "auto")                   # auto | cuda | cpu
SAM_CACHE_SIZE = int(os.environ.get("SAM_CACHE_SIZE", "16"))        # image embeddings kept in memory


def ensure_dirs() -> None:
    for d in (DATA_DIR, IMAGES_DIR, CACHE_DIR):
        d.mkdir(parents=True, exist_ok=True)

# Grounding DINO (open-vocabulary detector, optional; runs locally from a downloaded folder)
DETECTOR_DIR = Path(os.environ.get("DETECTOR_DIR", REPO_DIR / "weights" / "grounding-dino-tiny"))
DETECTOR_DEVICE = os.environ.get("DETECTOR_DEVICE", "auto")         # auto | cuda | cpu
