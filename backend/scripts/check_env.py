"""Print the environment the app runs in: interpreter, package versions, GPU,
SAM checkpoint. Paste the output into the report as 'tested versions'.

    python backend/scripts/check_env.py
"""
import importlib
import os
import platform
import sys
from pathlib import Path

PACKAGES = ["fastapi", "uvicorn", "pydantic", "multipart", "numpy", "cv2", "PIL", "pycocotools",
            "torch", "torchvision", "segment_anything"]


def main():
    print(f"python      {sys.version.split()[0]}  ({sys.executable})")
    print(f"platform    {platform.platform()}")
    missing = []
    for name in PACKAGES:
        try:
            mod = importlib.import_module(name)
            print(f"{name:<17}{getattr(mod, '__version__', 'installed')}")
        except ImportError:
            print(f"{name:<17}MISSING")
            missing.append(name)
    try:
        import torch
        print(f"cuda        {torch.cuda.is_available()}"
              + (f"  ({torch.cuda.get_device_name(0)}, CUDA {torch.version.cuda})" if torch.cuda.is_available() else ""))
    except ImportError:
        pass
    root = Path(__file__).resolve().parents[2]
    ckpt = Path(os.environ.get("SAM_CHECKPOINT", root / "weights" / "sam_vit_b_01ec64.pth"))
    print(f"checkpoint  {ckpt}  {'found, %.0f MB' % (ckpt.stat().st_size / 1e6) if ckpt.exists() else 'NOT FOUND'}")
    try:
        import transformers
        print(f"transformers     {transformers.__version__}  (optional object finder)")
    except ImportError:
        print("transformers     not installed (optional object finder off)")
    det = Path(os.environ.get("DETECTOR_DIR", root / "weights" / "grounding-dino-tiny"))
    src = det / "SOURCE.json"
    state = "found" if (det / "config.json").exists() else "NOT FOUND (optional)"
    if src.exists():
        import json
        info = json.loads(src.read_text())
        state += f", {info.get('model_id')} @ {str(info.get('revision'))[:12]}, licence {info.get('licence')}"
    print(f"detector    {det}  {state}")
    if missing:
        print("\nmissing:", ", ".join(missing))


if __name__ == "__main__":
    main()
