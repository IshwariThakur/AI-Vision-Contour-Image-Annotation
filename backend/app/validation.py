"""Geometry validation against the actual image.

The canvas already keeps shapes valid; the server checks everything again
because data can also arrive through scripts or a buggy client.

| check                                         | prevents                       |
|-----------------------------------------------|--------------------------------|
| coordinates are finite numbers                | NaN / inf in the dataset       |
| boxes have positive width and height          | empty or inverted boxes        |
| shapes lie inside the image                   | objects outside the image      |
| polygons: >= 3 distinct points, area >= 1 px² | degenerate outlines            |
| class belongs to the project                  | wrong category references      |
| mask size equals the image size, area > 0     | misaligned or empty masks      |
"""
from __future__ import annotations

import json

from . import masks as M
from .schemas import AnnotationIn

EPS = 1e-6
MIN_POLYGON_AREA = M.MIN_POLYGON_AREA
MIN_DISTINCT = 1e-3


class GeometryError(ValueError):
    pass


def _check_point(x: float, y: float, W: int, H: int, what: str):
    if not M.is_finite(x, y):
        raise GeometryError(f"{what}: coordinates must be finite numbers")
    if x < -EPS or y < -EPS or x > W + EPS or y > H + EPS:
        raise GeometryError(f"{what}: point ({x:.2f}, {y:.2f}) is outside the {W}x{H} image")


def validate(a: AnnotationIn, W: int, H: int, class_ids: set[int]) -> dict:
    """Return the row values to store, or raise GeometryError."""
    if a.class_id not in class_ids:
        raise GeometryError(f"class {a.class_id} is not part of this project")

    row = {"polygon": None, "rle": None}
    if a.kind == "bbox":
        vals = (a.x, a.y, a.w, a.h)
        if any(v is None for v in vals):
            raise GeometryError("box: x, y, w and h are required")
        if not M.is_finite(*vals):
            raise GeometryError("box: coordinates must be finite numbers")
        if a.w <= 0 or a.h <= 0:
            raise GeometryError("box: width and height must be positive")
        _check_point(a.x, a.y, W, H, "box")
        _check_point(a.x + a.w, a.y + a.h, W, H, "box")
        row.update(x=a.x, y=a.y, w=a.w, h=a.h, area=a.w * a.h)

    elif a.kind == "polygon":
        pts = a.polygon or []
        if any(len(p) != 2 for p in pts):
            raise GeometryError("polygon: points must be [x, y] pairs")
        for x, y in pts:
            _check_point(x, y, W, H, "polygon")
        distinct = []
        for p in pts:
            if all(abs(p[0] - q[0]) > MIN_DISTINCT or abs(p[1] - q[1]) > MIN_DISTINCT for q in distinct):
                distinct.append(p)
        if len(distinct) < 3:
            raise GeometryError("polygon: needs at least 3 distinct points")
        area = M.polygon_area(pts)
        if area < MIN_POLYGON_AREA:
            raise GeometryError(f"polygon: area {area:.2f} px² is too small")
        xs, ys = [p[0] for p in pts], [p[1] for p in pts]
        row.update(x=min(xs), y=min(ys), w=max(xs) - min(xs), h=max(ys) - min(ys),
                   area=area, polygon=json.dumps(pts))

    else:  # mask
        if a.rle is None:
            raise GeometryError("mask: rle is required")
        if list(a.rle.size) != [H, W]:
            raise GeometryError(f"mask: size {a.rle.size} does not match the image ({H}x{W}, rows x cols)")
        try:
            m = M.decode(a.rle.model_dump())
        except Exception as e:  # malformed counts string
            raise GeometryError(f"mask: cannot decode RLE ({e})")
        area = M.area(m)
        if area == 0:
            raise GeometryError("mask: empty mask")
        x, y, w, h = M.bbox(m)
        row.update(x=x, y=y, w=w, h=h, area=float(area), rle=json.dumps(a.rle.model_dump()))
    return row
