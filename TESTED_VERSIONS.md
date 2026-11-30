# Tested versions

Two environments were used. Timings in the report come from the laptop only.

## 1. Laptop (all study trials, the SAM benchmark, the general-purpose projects)

Windows, CPU only. Output of `python backend/scripts/check_env.py` (30 November 2026):

```
python      3.11.9  (...\deepsea-annotator\.venv\Scripts\python.exe)
platform    Windows-10-10.0.26300-SP0
fastapi          0.141.1
uvicorn          0.54.0
pydantic         2.14.4
multipart        0.0.34
numpy            2.4.6
cv2              5.1.0
PIL              13.0.0
pycocotools      installed
torch            2.15.0+cpu
torchvision      0.29.2+cpu
segment_anything installed
cuda        False
checkpoint  ...\deepsea-annotator\weights\sam_vit_b_01ec64.pth  found, 375 MB
transformers     5.24.1  (optional object finder)
detector    ...\deepsea-annotator\weights\grounding-dino-tiny  found, IDEA-Research/grounding-dino-tiny @ a2bb814dd30d, licence apache-2.0
```

Models on this machine:

- SAM ViT-B `sam_vit_b_01ec64.pth`, sha256 `ec2df6273261…` (as printed by `prompted_sam.py`)
- Grounding DINO tiny, `IDEA-Research/grounding-dino-tiny`, revision
  `a2bb814dd30d776dcf7e30523b00659f4f141c71`, Apache-2.0, `model.safetensors` sha256
  `738b69df8016adabd440dd7b49e3356a208e4b981a7857571227ff9b5794cc8c`, downloaded
  2026-11-29 with transformers 5.24.1 (from `weights/grounding-dino-tiny/SOURCE.json`)

## 2. Development test environment (Linux, CPU only)

Where the automated test suite and the browser tests were run before each release:

```
python           3.13
torch            2.15.0 (CPU)
segment_anything 1.0
pytest           64 passed, 1 skipped (real-SAM test; passes with SAM_TEST_CHECKPOINT set)
browser tests    assisted_flow, review_flow, general_flow, detector_flow: all passed
                 (headless Chrome, real SAM ViT-B, tiny random-weight Grounding DINO)
Node.js / npm    react 18.3, konva 9.3, vite 6
```

## 3. Docker on the laptop (30 November 2026)

Docker Desktop 4.99.0, Engine 29.9.3 (linux/amd64). `docker compose up` built the image
(python:3.11-slim, PyTorch CPU build) in one step and started the app; the container found
the SAM checkpoint in the mounted `weights/` and reported no missing object-finder model.
In the browser the existing projects opened (from `docker-data/`, a copy of `data/`) and
SAM produced an outline in the container (301 ms for a click after the image encoding).

## Not tested

- GPU: no experiment in the report ran on a GPU.
