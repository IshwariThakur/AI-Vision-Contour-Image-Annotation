"""Helpers for reading COCO-format datasets such as TrashCan."""
from __future__ import annotations

import csv
import json
import re
from pathlib import Path

import numpy as np
from pycocotools import mask as mask_utils

DEFAULT_VIDEO_REGEX = r"(vid_\d+)"


def load(path: Path) -> dict:
    return json.loads(Path(path).read_text())


def parse_named(items: list[str]) -> dict[str, Path]:
    """["train=a.json", "val=b.json"] -> {"train": Path, "val": Path}"""
    out = {}
    for it in items:
        if "=" not in it:
            raise SystemExit(f"expected name=path, got {it!r}")
        k, v = it.split("=", 1)
        out[k] = Path(v)
    return out


def video_id(file_name: str, regex: str = DEFAULT_VIDEO_REGEX) -> str | None:
    """Video id for video-derived datasets; None when the name has none or regex is ''."""
    if not regex:
        return None
    m = re.search(regex, Path(file_name).name)
    return m.group(1) if m else None


def ann_to_mask(ann: dict, h: int, w: int) -> np.ndarray | None:
    """COCO segmentation (polygons, compressed or uncompressed RLE) -> bool mask."""
    seg = ann.get("segmentation")
    if not seg:
        return None
    if isinstance(seg, list):
        rles = mask_utils.frPyObjects(seg, h, w)
        rle = mask_utils.merge(rles)
    elif isinstance(seg.get("counts"), list):
        rle = mask_utils.frPyObjects(seg, h, w)
    else:
        rle = {"size": seg["size"], "counts": seg["counts"].encode("ascii") if isinstance(seg["counts"], str) else seg["counts"]}
    return mask_utils.decode(rle).astype(bool)


def read_manifest(path: Path) -> dict[str, dict]:
    """file_name -> row"""
    with open(path, newline="") as f:
        return {row["file_name"]: row for row in csv.DictReader(f)}
