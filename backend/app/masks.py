"""Mask utilities shared by the app, the exporters and the evaluation scripts.

Masks are stored as COCO run-length encoding (RLE, compressed string form) so
holes and disconnected parts are kept exactly. Polygons are only ever a
*derived, editable approximation* of a mask, and every conversion reports how
much it changed the shape (IoU between the original mask and the polygon).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np
from pycocotools import mask as mask_utils


# ------------------------------------------------------------------ RLE

def encode(mask: np.ndarray) -> dict:
    """bool/uint8 HxW -> {"size": [H, W], "counts": str}"""
    rle = mask_utils.encode(np.asfortranarray(mask.astype(np.uint8)))
    return {"size": [int(rle["size"][0]), int(rle["size"][1])], "counts": rle["counts"].decode("ascii")}


def decode(rle: dict) -> np.ndarray:
    """{"size", "counts"} (compressed str or uncompressed list) -> bool HxW"""
    h, w = rle["size"]
    counts = rle["counts"]
    if isinstance(counts, list):  # uncompressed COCO RLE
        r = mask_utils.frPyObjects({"size": [h, w], "counts": counts}, h, w)
    else:
        r = {"size": [h, w], "counts": counts.encode("ascii") if isinstance(counts, str) else counts}
    return mask_utils.decode(r).astype(bool)


def area(mask: np.ndarray) -> int:
    return int(mask.sum())


def bbox(mask: np.ndarray) -> list[float] | None:
    """Tight [x, y, w, h] in pixel-edge coordinates (a 1-pixel mask has w = h = 1)."""
    ys, xs = np.nonzero(mask)
    if not len(xs):
        return None
    x0, y0 = int(xs.min()), int(ys.min())
    return [float(x0), float(y0), float(xs.max() + 1 - x0), float(ys.max() + 1 - y0)]


def iou(a: np.ndarray, b: np.ndarray) -> float:
    inter = np.logical_and(a, b).sum()
    union = np.logical_or(a, b).sum()
    return float(inter / union) if union else 1.0


def dice(a: np.ndarray, b: np.ndarray) -> float:
    s = a.sum() + b.sum()
    return float(2 * np.logical_and(a, b).sum() / s) if s else 1.0


# ------------------------------------------------------------------ polygons

def rasterize_rings(rings: list[list[list[float]]], h: int, w: int) -> np.ndarray:
    """Rings in pixel-edge coordinates -> bool mask, even-odd rule.

    A pixel is inside when its centre (x + 0.5, y + 0.5) is inside, so a polygon
    from (2, 2) to (6, 5) covers exactly 4 x 3 pixels. Several rings combine
    with the even-odd rule, which is how holes are represented.
    """
    out = np.zeros((h, w), bool)
    edges = []
    for ring in rings:
        if len(ring) < 3:
            continue
        p = np.asarray(ring, np.float64)
        q = np.roll(p, -1, axis=0)
        edges.append(np.hstack([p, q]))
    if not edges:
        return out
    e = np.vstack(edges)
    x0, y0, x1, y1 = e.T
    keep = y0 != y1
    x0, y0, x1, y1 = x0[keep], y0[keep], x1[keep], y1[keep]
    ylo, yhi = np.minimum(y0, y1), np.maximum(y0, y1)
    r_start = max(0, int(np.floor(ylo.min())))
    r_end = min(h, int(np.ceil(yhi.max())) + 1)
    for r in range(r_start, r_end):
        yc = r + 0.5
        act = (ylo <= yc) & (yc < yhi)
        if not act.any():
            continue
        xs = x0[act] + (yc - y0[act]) * (x1[act] - x0[act]) / (y1[act] - y0[act])
        xs.sort()
        for xa, xb in zip(xs[0::2], xs[1::2]):
            c0 = max(0, int(np.ceil(xa - 0.5)))
            c1 = min(w, int(np.ceil(xb - 0.5)))
            if c1 > c0:
                out[r, c0:c1] ^= True
    return out


def rasterize_polygon(points: list[list[float]], h: int, w: int) -> np.ndarray:
    return rasterize_rings([points], h, w)


def polygon_area(points) -> float:
    n = len(points)
    if n < 3:
        return 0.0
    s = 0.0
    for i in range(n):
        x1, y1 = points[i]
        x2, y2 = points[(i + 1) % n]
        s += x1 * y2 - x2 * y1
    return abs(s) / 2.0


@dataclass
class Contour:
    points: list[list[float]]  # pixel-edge coordinates
    hole: bool


def contours(mask: np.ndarray, simplify: float = 0.0) -> list[Contour]:
    """Outer boundaries and holes of a mask (for display and polygon editing).

    Coordinates follow pixel edges, so rasterising the rings with the even-odd
    rule reproduces the mask closely. `simplify` is the Douglas-Peucker
    tolerance in pixels (0 = keep every boundary vertex).
    """
    m = mask.astype(np.uint8)
    if not m.any():
        return []
    # upscale x2 with nearest neighbour so contour points land on pixel edges
    big = cv2.resize(m, (m.shape[1] * 2, m.shape[0] * 2), interpolation=cv2.INTER_NEAREST)
    found, hier = cv2.findContours(big, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    out = []
    if hier is None:
        return out
    for c, h in zip(found, hier[0]):
        if simplify > 0:
            c = cv2.approxPolyDP(c, simplify * 2, True)
        pts = (c.reshape(-1, 2).astype(np.float64) + 0.5) / 2.0
        if len(pts) < 3:
            continue
        out.append(Contour(points=np.round(pts, 2).tolist(), hole=bool(h[3] >= 0)))
    return out


@dataclass
class Conversion:
    polygon: list[list[float]]
    iou: float
    n_components: int
    n_holes: int
    lossy: bool          # True when parts or holes were dropped
    message: str


MIN_POLYGON_AREA = 1.0  # px²; the same limit the save validation applies to drawn polygons


def mask_to_polygon(mask: np.ndarray, simplify: float = 1.0) -> Conversion | None:
    """Largest outer boundary as ONE polygon, with the error this introduces.

    Simplification can collapse thin or tiny shapes (a 1-pixel-high strip has
    no area left after Douglas-Peucker), so the unsimplified boundary is used
    when simplifying leaves nothing usable. Returns None only for an empty
    mask; use `polygon_problem` to check that the result is a valid polygon."""
    cs = contours(mask, simplify=simplify)
    outers = [c for c in cs if not c.hole]
    if simplify > 0 and (not outers or max(polygon_area(c.points) for c in outers) < MIN_POLYGON_AREA):
        cs = contours(mask, simplify=0.0)
        outers = [c for c in cs if not c.hole]
    holes = [c for c in cs if c.hole]
    if not outers:
        return None
    best = max(outers, key=lambda c: polygon_area(c.points))
    poly_mask = rasterize_polygon(best.points, *mask.shape)
    score = iou(mask, poly_mask)
    lossy = len(outers) > 1 or len(holes) > 0
    parts = []
    if len(outers) > 1:
        parts.append(f"{len(outers) - 1} separate part(s) dropped")
    if holes:
        parts.append(f"{len(holes)} hole(s) filled")
    msg = ("; ".join(parts) + f"; IoU with original mask {score:.3f}") if parts else f"IoU with original mask {score:.3f}"
    return Conversion(best.points, score, len(outers), len(holes), lossy, msg)


def polygon_problem(conv: Conversion | None, mask_area: int | None = None) -> str | None:
    """Why a converted mask cannot be exported as a polygon, or None if it can."""
    size = f" ({mask_area} px)" if mask_area is not None else ""
    if conv is None:
        return f"the mask is empty{size}"
    if len(conv.polygon) < 3:
        return f"the mask{size} has no outline with 3 or more points"
    if polygon_area(conv.polygon) < MIN_POLYGON_AREA:
        return (f"the mask{size} is too small or too thin: its outline would cover less than "
                f"{MIN_POLYGON_AREA:g} px²")
    return None


def is_finite(*values: float) -> bool:
    return all(isinstance(v, (int, float)) and math.isfinite(v) for v in values)
