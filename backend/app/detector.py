"""Grounding DINO (Liu et al., 2023), an open-vocabulary object detector, run
locally with the `transformers` library from a downloaded model folder. No
hosted API: the weights are downloaded once (scripts/download_grounding_dino.py)
and loaded with local_files_only=True.

What it adds to the app: the project's OWN label names become text queries,
and the model proposes boxes for them. The person then turns a box into an
outline with SAM, corrects it and accepts it. Nothing is saved without review.

How a request works (our code, not the library's post-processing)
1. All requested labels go into one prompt, "cup . spoon . trash bin .", so the
   image is encoded once. Prompts longer than the text limit are split.
2. For every predicted box the model gives a score per text token. We know
   which tokens belong to which label (character offsets of the prompt), so a
   box's score for a label is the highest score over that label's tokens, and
   the box gets the label with the highest score. A box is therefore always
   tied to one of the project's labels; the model's own text output is not
   parsed or trusted.
3. Boxes below the score threshold are dropped, the rest are clipped to the
   image, tiny boxes removed, and duplicates suppressed (same label IoU > 0.5,
   any label IoU > 0.9; the higher score is kept).

The feature is optional: without `transformers` or the downloaded folder the
app runs as before and the API answers 503 with the reason.
"""
from __future__ import annotations

import json
import threading
import time
from pathlib import Path

import numpy as np

from . import config


class DetectorUnavailable(RuntimeError):
    pass


MAX_PROMPT_TOKENS = 250      # the model reads at most 256 text tokens incl. [CLS]/[SEP]
SAME_LABEL_IOU = 0.5
ANY_LABEL_IOU = 0.9
MIN_BOX_SIDE = 2.0           # px


def query_text(label: str) -> str:
    """'trash_bag' -> 'trash bag': the text the model reads for a label."""
    return " ".join(label.replace("_", " ").replace(".", " ").split()).lower()


def box_iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def build_prompts(queries: list[str], tokenizer) -> list[tuple[str, list[tuple[int, int]]]]:
    """Group label texts into prompts that fit the text limit.
    Returns [(prompt, [(char_start, char_end) of each label in the prompt])]."""
    groups, current, used = [], [], 0
    for q in queries:
        n = len(tokenizer(q + " .", add_special_tokens=False)["input_ids"])
        if current and used + n > MAX_PROMPT_TOKENS:
            groups.append(current)
            current, used = [], 0
        current.append(q)
        used += n
    if current:
        groups.append(current)
    out = []
    for g in groups:
        prompt, spans = "", []
        for q in g:
            spans.append((len(prompt), len(prompt) + len(q)))
            prompt += q + " . "
        out.append((prompt.strip(), spans))
    return out


def label_token_ids(offsets: list[tuple[int, int]], spans: list[tuple[int, int]]) -> list[list[int]]:
    """Token positions of each label: tokens whose character range lies inside the label's span.
    Special tokens have offset (0, 0) and are never included."""
    out = []
    for a, b in spans:
        out.append([i for i, (s, e) in enumerate(offsets) if e > s and s >= a and e <= b])
    return out


def assign_and_filter(token_probs: np.ndarray, boxes_xyxy: np.ndarray, label_tokens: list[list[int]],
                      label_ids: list, threshold: float, width: int, height: int) -> list[dict]:
    """token_probs: (queries, tokens) sigmoid scores; boxes_xyxy: (queries, 4) in pixels.
    Each query gets the label whose tokens score highest; then threshold, clip and dedupe."""
    if not label_tokens or not any(label_tokens):
        return []
    per_label = np.stack([token_probs[:, idx].max(axis=1) if idx else np.zeros(len(token_probs))
                          for idx in label_tokens], axis=1)                     # (queries, labels)
    best = per_label.argmax(axis=1)
    score = per_label[np.arange(len(best)), best]
    dets = []
    for q in np.argsort(-score):
        if score[q] < threshold:
            break
        x0, y0, x1, y1 = (float(v) for v in boxes_xyxy[q])
        if not np.isfinite([x0, y0, x1, y1]).all():
            continue
        x0, x1 = max(0.0, min(x0, width)), max(0.0, min(x1, width))
        y0, y1 = max(0.0, min(y0, height)), max(0.0, min(y1, height))
        if x1 - x0 < MIN_BOX_SIDE or y1 - y0 < MIN_BOX_SIDE:
            continue
        box = (x0, y0, x1, y1)
        label = label_ids[int(best[q])]
        if any(box_iou(box, d["box"]) > (SAME_LABEL_IOU if d["label"] == label else ANY_LABEL_IOU) for d in dets):
            continue
        dets.append({"label": label, "box": box, "score": float(score[q])})
    return dets


class GroundingDinoService:
    def __init__(self, model_dir: Path, device: str):
        self.model_dir = Path(model_dir)
        self.device_pref = device
        self.model = None
        self.processor = None
        self.device = None
        self.load_ms = None
        self.error = None
        self.source = None
        self._lock = threading.Lock()

    def status(self) -> dict:
        return {
            "model": "Grounding DINO",
            "model_dir": str(self.model_dir),
            "present": (self.model_dir / "config.json").exists(),
            "loaded": self.model is not None,
            "device": self.device,
            "load_ms": self.load_ms,
            "source": self.source,
            "error": self.error,
        }

    def describe(self) -> tuple[str, str]:
        src = self.source or {}
        name = src.get("model_id", self.model_dir.name)
        version = src.get("revision") or src.get("weights_sha256") or "unknown"
        return name, version

    def load(self) -> None:
        with self._lock:
            if self.model is not None:
                return
            if not (self.model_dir / "config.json").exists():
                self.error = (f"no Grounding DINO model folder at {self.model_dir}; run "
                              "python -m scripts.download_grounding_dino (see README)")
                raise DetectorUnavailable(self.error)
            try:
                import torch
                from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor
            except ImportError as e:
                self.error = f"the 'transformers' package is not installed ({e}); see requirements-detector.txt"
                raise DetectorUnavailable(self.error) from None
            t = time.perf_counter()
            try:
                device = self.device_pref
                if device == "auto":
                    device = "cuda" if torch.cuda.is_available() else "cpu"
                processor = AutoProcessor.from_pretrained(self.model_dir, local_files_only=True)
                model = AutoModelForZeroShotObjectDetection.from_pretrained(self.model_dir, local_files_only=True)
                model.to(device).eval()
            except Exception as e:  # noqa: BLE001 - reported to the user as is
                self.error = f"loading failed: {e.__class__.__name__}: {e}"
                raise DetectorUnavailable(self.error) from None
            src = self.model_dir / "SOURCE.json"
            self.source = json.loads(src.read_text()) if src.exists() else {"model_id": self.model_dir.name}
            self.processor, self.model, self.device = processor, model, device
            self.load_ms = round((time.perf_counter() - t) * 1000, 1)
            self.error = None

    def detect(self, rgb: np.ndarray, labels: list[tuple[object, str]], threshold: float) -> dict:
        """labels: [(label_id, query text)]. Returns boxes in image pixels with label ids."""
        self.load()
        import torch
        from PIL import Image

        h, w = rgb.shape[:2]
        image = Image.fromarray(rgb)
        tok = self.processor.tokenizer
        ids = [lid for lid, _ in labels]
        texts = [t for _, t in labels]
        t0 = time.perf_counter()
        dets, offset = [], 0
        with self._lock:
            for prompt, spans in build_prompts(texts, tok):
                group_ids = ids[offset: offset + len(spans)]
                offset += len(spans)
                enc = self.processor(images=image, text=prompt, return_tensors="pt")
                offsets = tok(prompt, return_offsets_mapping=True)["offset_mapping"]
                if list(tok(prompt)["input_ids"]) != enc["input_ids"][0].tolist():
                    raise DetectorUnavailable("tokenizer and processor disagree on the prompt tokens")
                tokens = label_token_ids(offsets, spans)
                enc = {k: v.to(self.device) for k, v in enc.items()}
                with torch.inference_mode():
                    out = self.model(**enc)
                n_tok = enc["input_ids"].shape[1]
                probs = out.logits[0, :, :n_tok].sigmoid().float().cpu().numpy()
                cx, cy, bw, bh = out.pred_boxes[0].float().cpu().numpy().T
                boxes = np.stack([(cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h], axis=1)
                dets.extend(assign_and_filter(probs, boxes, tokens, group_ids, threshold, w, h))
        dets.sort(key=lambda d: -d["score"])
        final = []
        for d in dets:                       # dedupe again across prompt groups
            if any(box_iou(d["box"], f["box"]) > (SAME_LABEL_IOU if f["label"] == d["label"] else ANY_LABEL_IOU)
                   for f in final):
                continue
            final.append(d)
        return {"detections": final, "infer_ms": round((time.perf_counter() - t0) * 1000, 1),
                "settings": {"threshold": threshold, "same_label_iou": SAME_LABEL_IOU,
                             "any_label_iou": ANY_LABEL_IOU, "device": self.device}}


detector = GroundingDinoService(config.DETECTOR_DIR, config.DETECTOR_DEVICE)
