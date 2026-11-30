"""Segment Anything (Kirillov et al., 2023), run locally with the official
`segment-anything` package and a downloaded checkpoint. No hosted API.

How a request works
1. The image encoder turns the image into an embedding (the slow part, done
   once per image and view; cached in memory, LRU).
2. The prompt encoder + mask decoder turn the user's prompt (positive/negative
   points and/or a box) into a mask (fast).
3. When the user refines a suggestion with extra clicks, the low-resolution
   logits of the previous mask are passed back as `mask_input`, as recommended
   by the SAM authors for iterative refinement.

For a single click without a box SAM returns three candidate masks (whole,
part, sub-part) and we keep the one with the highest predicted IoU.
"""
from __future__ import annotations

import hashlib
import threading
import time
from collections import OrderedDict
from pathlib import Path

import numpy as np

from . import config


class ModelUnavailable(RuntimeError):
    pass


class SamService:
    def __init__(self, checkpoint: Path, model_type: str, device: str, cache_size: int):
        self.checkpoint = Path(checkpoint)
        self.model_type = model_type
        self.device_pref = device
        self.cache_size = cache_size
        self.predictor = None
        self.device = None
        self.checkpoint_id = None
        self.load_ms = None
        self.error = None
        self._lock = threading.Lock()
        self._embeddings: OrderedDict = OrderedDict()   # (image_id, variant) -> state
        self._logits: OrderedDict = OrderedDict()       # suggestion uid -> low-res logits

    # ------------------------------------------------------------ status
    def status(self) -> dict:
        return {
            "model": f"SAM {self.model_type}",
            "checkpoint": str(self.checkpoint),
            "checkpoint_present": self.checkpoint.exists(),
            "checkpoint_id": self.checkpoint_id,
            "loaded": self.predictor is not None,
            "device": self.device,
            "load_ms": self.load_ms,
            "error": self.error,
            "cached_embeddings": len(self._embeddings),
        }

    def describe(self) -> tuple[str, str]:
        return f"SAM {self.model_type}", self.checkpoint_id or self.checkpoint.name

    # ------------------------------------------------------------ loading
    def load(self):
        with self._lock:
            self._load_locked()

    def _load_locked(self):
        if self.predictor is not None:
            return
        try:
            import torch
            from segment_anything import SamPredictor, sam_model_registry
        except ImportError as e:
            self.error = f"missing package: {e.name}. Install requirements-model.txt"
            raise ModelUnavailable(self.error)
        if not self.checkpoint.exists():
            self.error = f"checkpoint not found at {self.checkpoint} (see README: download the SAM weights)"
            raise ModelUnavailable(self.error)
        t0 = time.perf_counter()
        if self.device_pref == "auto":
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = self.device_pref
        model = sam_model_registry[self.model_type]()
        # weights_only=True: the file is read as plain tensors, no pickled code is executed
        state = torch.load(self.checkpoint, map_location="cpu", weights_only=True)
        model.load_state_dict(state)
        model.to(self.device).eval()
        self.predictor = SamPredictor(model)
        h = hashlib.sha256()
        with open(self.checkpoint, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        self.checkpoint_id = f"{self.checkpoint.name} sha256:{h.hexdigest()[:12]}"
        self.load_ms = round((time.perf_counter() - t0) * 1000, 1)
        self.error = None

    # ------------------------------------------------------------ prediction
    def predict(self, image_key: tuple, get_rgb, points, labels, box, parent_uid: str | None) -> dict:
        """Returns mask (bool HxW), score, timings and the settings used."""
        import torch

        with self._lock:
            self._load_locked()
            p = self.predictor
            t0 = time.perf_counter()
            cached = image_key in self._embeddings
            if cached:
                st = self._embeddings.pop(image_key)
                self._embeddings[image_key] = st
                p.features, p.original_size, p.input_size = st
                p.is_image_set = True
            else:
                with torch.inference_mode():
                    p.set_image(get_rgb())
                self._embeddings[image_key] = (p.features, p.original_size, p.input_size)
                while len(self._embeddings) > self.cache_size:
                    self._embeddings.popitem(last=False)
            if self.device == "cuda":
                torch.cuda.synchronize()
            embed_ms = (time.perf_counter() - t0) * 1000

            t1 = time.perf_counter()
            pc = np.asarray(points, np.float32) if points else None
            pl = np.asarray(labels, np.int32) if points else None
            bx = np.asarray(box, np.float32) if box else None
            multimask = len(points) == 1 and box is None and parent_uid is None
            mask_input = self._logits.get(parent_uid) if parent_uid else None
            with torch.inference_mode():
                masks, scores, logits = p.predict(
                    point_coords=pc, point_labels=pl, box=bx,
                    mask_input=mask_input[None] if mask_input is not None else None,
                    multimask_output=multimask)
            if self.device == "cuda":
                torch.cuda.synchronize()
            best = int(np.argmax(scores))
            infer_ms = (time.perf_counter() - t1) * 1000

        settings = {
            "multimask_output": multimask,
            "selection": "highest predicted IoU" if multimask else "single output",
            "mask_threshold": float(p.model.mask_threshold),
            "refined_with_previous_logits": mask_input is not None,
            "device": self.device,
        }
        return {
            "mask": masks[best].astype(bool),
            "score": float(scores[best]),
            "logits": logits[best],
            "embed_ms": round(embed_ms, 1),
            "infer_ms": round(infer_ms, 1),
            "cached": cached,
            "settings": settings,
        }

    def prepare(self, image_key: tuple, get_rgb) -> dict:
        """Compute and cache the image embedding ahead of the first click
        (the slow part of SAM), so the user does not wait when they click."""
        import torch

        with self._lock:
            self._load_locked()
            if image_key in self._embeddings:
                self._embeddings.move_to_end(image_key)
                return {"embed_ms": 0.0, "cached": True}
            p = self.predictor
            t0 = time.perf_counter()
            with torch.inference_mode():
                p.set_image(get_rgb())
            self._embeddings[image_key] = (p.features, p.original_size, p.input_size)
            while len(self._embeddings) > self.cache_size:
                self._embeddings.popitem(last=False)
            if self.device == "cuda":
                torch.cuda.synchronize()
            return {"embed_ms": round((time.perf_counter() - t0) * 1000, 1), "cached": False}

    def remember_logits(self, uid: str, logits: np.ndarray):
        self._logits[uid] = logits
        while len(self._logits) > 200:
            self._logits.popitem(last=False)


sam = SamService(config.SAM_CHECKPOINT, config.SAM_MODEL_TYPE, config.SAM_DEVICE, config.SAM_CACHE_SIZE)
