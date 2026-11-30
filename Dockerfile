# Contour in ONE container: web interface + API + local SAM (and the optional finder).
# Start everything with one command from the repository folder:
#     docker compose up            (builds the image automatically the first time)
#     docker compose up --build    (after changing the code: rebuild)
# then open http://localhost:8000
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 \
    DATA_DIR=/data \
    SAM_CHECKPOINT=/weights/sam_vit_b_01ec64.pth \
    DETECTOR_DIR=/weights/grounding-dino-tiny \
    SAM_DEVICE=cpu
WORKDIR /app

# small system library OpenCV needs at runtime
# (named libglib2.0-0t64 on newer Debian, libglib2.0-0 on older; either works)
RUN apt-get update \
    && (apt-get install -y --no-install-recommends libglib2.0-0t64 || apt-get install -y --no-install-recommends libglib2.0-0) \
    && rm -rf /var/lib/apt/lists/*

# PyTorch CPU build (smaller download; the models also run without a GPU)
RUN pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu

COPY backend/requirements.txt backend/requirements-model.txt backend/requirements-detector.txt backend/
RUN pip install -r backend/requirements.txt -r backend/requirements-model.txt -r backend/requirements-detector.txt

# the application (the web interface is the committed build in frontend/dist)
COPY backend/app backend/app
COPY backend/scripts backend/scripts
COPY backend/evaluation backend/evaluation
COPY frontend/dist frontend/dist
COPY run.py docker_start.py ./

EXPOSE 8000
CMD ["python", "docker_start.py"]
