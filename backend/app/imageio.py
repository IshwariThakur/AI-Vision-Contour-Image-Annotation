"""Make every uploaded image look the same to the browser, to the model and to
the exports.

Three readers see an image: the browser (canvas), OpenCV (model input) and
Pillow (stored width/height). They disagree on some ordinary files:
- phone photos store their rotation as an EXIF tag; browsers and OpenCV apply
  it, Pillow's size does not, so masks would not fit the image;
- browsers cannot show TIFF;
- 16-bit and float images (e.g. microscopy, medical, thermal) are shown and
  read with different scaling, often almost black;
- transparent pixels look like the page background in the browser but black
  to OpenCV.

Files without any of these issues are stored byte for byte. Otherwise the
pixels are rotated / converted once and stored as lossless PNG, and a note says
what was done.
"""
from __future__ import annotations

import io
from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

BROWSER_FORMATS = {"JPEG", "MPO", "PNG", "WEBP", "BMP"}  # MPO: multi-picture JPEG from phones
PLAIN_MODES = {"RGB", "L"}


@dataclass
class Normalized:
    data: bytes
    suffix: str          # suffix of the stored file
    width: int
    height: int
    notes: list[str]     # empty when the original bytes are kept


def _to_8bit(im: Image.Image) -> Image.Image:
    """16-bit / 32-bit / float grayscale -> 8-bit, scaled between the 0.5th and
    99.5th percentile so that low-range data (e.g. 12-bit in 16-bit) is visible."""
    a = np.asarray(im, dtype=np.float64)
    finite = a[np.isfinite(a)]
    lo, hi = (np.percentile(finite, [0.5, 99.5]) if finite.size else (0.0, 1.0))
    if hi <= lo:
        hi = lo + 1.0
    out = np.clip((np.nan_to_num(a, nan=lo) - lo) / (hi - lo), 0, 1) * 255
    return Image.fromarray(out.round().astype(np.uint8), "L")


def normalize(filename: str, data: bytes, suffix: str) -> Normalized:
    try:
        im = Image.open(io.BytesIO(data))
        im.load()
    except (UnidentifiedImageError, Image.DecompressionBombError, OSError, SyntaxError) as e:
        raise ValueError(f"not a readable image: {filename} ({e.__class__.__name__})") from None
    notes = []
    fmt = im.format
    if getattr(im, "n_frames", 1) > 1 and fmt != "MPO":
        im.seek(0)
        notes.append("first page/frame only")
    orientation = im.getexif().get(0x0112, 1)
    if orientation not in (1, None):
        im = ImageOps.exif_transpose(im)
        notes.append(f"rotated upright from its EXIF orientation tag ({orientation})")
    if fmt not in BROWSER_FORMATS:
        notes.append(f"converted from {fmt} (not shown by browsers) to PNG")
    if im.mode in ("I;16", "I;16B", "I;16L", "I", "F"):
        im = _to_8bit(im)
        notes.append("high bit-depth image scaled to 8-bit (0.5-99.5 percentile)")
    elif (im.mode == "P" and "transparency" in im.info) or im.mode in ("RGBA", "LA", "PA", "RGBa", "La"):
        rgba = im.convert("RGBA")
        if rgba.getextrema()[3][0] < 255:
            white = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
            im = Image.alpha_composite(white, rgba).convert("RGB")
            notes.append("transparent areas filled with white")
        else:
            im = rgba.convert("RGB")
            notes.append("unused (fully opaque) alpha channel removed")
    elif im.mode not in PLAIN_MODES:
        source_mode = im.mode
        im = im.convert("RGB")
        notes.append(f"converted from {source_mode} to RGB")
    if not notes:
        return Normalized(data, suffix, im.width, im.height, [])
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return Normalized(buf.getvalue(), ".png", im.width, im.height, notes)
