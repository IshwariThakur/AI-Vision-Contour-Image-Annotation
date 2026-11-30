"""Start AI Image Annotator with one command, using the CURRENT Python interpreter
(e.g. your DataLab kernel with its working PyTorch/CUDA setup).

    python run.py                      # http://localhost:8000
    python run.py --port 8010 --data-dir /path/to/vault/annotator-data
    python run.py --build              # rebuild the web UI first (needs Node.js)

The web UI is built once with Node.js (npm). After that only Python is needed.
"""
import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--host", default="127.0.0.1",
                    help="127.0.0.1 = only this machine (and proxies on it); 0.0.0.0 = anyone who can reach it (no login!)")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--data-dir", default=os.environ.get("DATA_DIR", str(ROOT / "data")))
    ap.add_argument("--checkpoint", default=os.environ.get("SAM_CHECKPOINT", str(ROOT / "weights" / "sam_vit_b_01ec64.pth")))
    ap.add_argument("--device", default=os.environ.get("SAM_DEVICE", "auto"), choices=["auto", "cuda", "cpu"])
    ap.add_argument("--build", action="store_true", help="rebuild frontend/dist")
    args = ap.parse_args()

    dist = ROOT / "frontend" / "dist"
    if args.build or not dist.is_dir():
        npm = shutil.which("npm")
        if not npm:
            sys.exit("frontend/dist is missing and npm was not found. Install Node.js 20+ once, or copy a built "
                     "frontend/dist folder into the repository.")
        subprocess.run([npm, "ci", "--no-audit", "--no-fund"], cwd=ROOT / "frontend", check=True)
        subprocess.run([npm, "run", "build"], cwd=ROOT / "frontend", check=True)

    os.environ["DATA_DIR"] = args.data_dir
    os.environ["SAM_CHECKPOINT"] = args.checkpoint
    os.environ["SAM_DEVICE"] = args.device
    if not Path(args.checkpoint).exists():
        print(f"NOTE: no SAM checkpoint at {args.checkpoint}. Manual labelling works; AI assistance stays off "
              "until the checkpoint is downloaded (see README).")
    sys.path.insert(0, str(ROOT / "backend"))
    import uvicorn
    print(f"AI Image Annotator on http://localhost:{args.port}  (data: {args.data_dir}, python: {sys.executable})")
    uvicorn.run("app.main:app", host=args.host, port=args.port, app_dir=str(ROOT / "backend"))


if __name__ == "__main__":
    main()
