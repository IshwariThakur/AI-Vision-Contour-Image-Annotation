"""Container start: make sure the SAM checkpoint exists, then start the app.

Used by the Dockerfile (CMD). On the first start the SAM ViT-B checkpoint (375 MB) is
downloaded into the mounted weights folder and its SHA-256 is checked; later starts
reuse it. The optional Grounding DINO finder is used when weights/grounding-dino-tiny
exists (see README); otherwise the app says the finder is not installed.
"""
import hashlib
import os
import subprocess
import sys
import urllib.request
from pathlib import Path

SAM_URL = "https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth"
SAM_SHA256 = "ec2df62732614e57411cdcf32a23ffdf28910380d03139ee0f4fcbe91eb8c912"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def ensure_checkpoint(path: Path) -> None:
    if path.exists():
        print(f"SAM checkpoint found: {path}", flush=True)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".part")
    print(f"Downloading the SAM checkpoint (375 MB) to {path} - only on the first start ...", flush=True)

    def progress(blocks, block_size, total):
        if total > 0 and blocks % 400 == 0:
            print(f"  {min(100, blocks * block_size * 100 // total)} %", flush=True)

    try:
        urllib.request.urlretrieve(SAM_URL, tmp, progress)
    except Exception as e:  # noqa: BLE001 - any network problem: start without AI, say why
        tmp.unlink(missing_ok=True)
        print(f"Could not download the checkpoint ({e}). The app starts without AI assistance; put "
              f"sam_vit_b_01ec64.pth into the weights folder and restart.", flush=True)
        return
    if sha256(tmp) != SAM_SHA256:
        tmp.unlink(missing_ok=True)
        sys.exit("The downloaded checkpoint has the wrong SHA-256; deleted. Start again to retry.")
    tmp.rename(path)
    print("Checkpoint downloaded and verified.", flush=True)


def main() -> None:
    root = Path(__file__).resolve().parent
    ensure_checkpoint(Path(os.environ.get("SAM_CHECKPOINT", "/weights/sam_vit_b_01ec64.pth")))
    detector = Path(os.environ.get("DETECTOR_DIR", "/weights/grounding-dino-tiny"))
    if not (detector / "config.json").exists():
        print(f"Optional object finder not found in {detector}: 'Find objects' stays off.", flush=True)
    print("Open http://localhost:8000 in your browser.", flush=True)
    sys.exit(subprocess.call([sys.executable, str(root / "run.py"), "--host", "0.0.0.0", "--port", "8000",
                              "--data-dir", os.environ.get("DATA_DIR", "/data")]))


if __name__ == "__main__":
    main()
