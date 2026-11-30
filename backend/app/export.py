"""Exporters, written from the format specifications.

Formats (all zipped with the images, grouped by experimental split):

coco            COCO instances JSON per split. Boxes, polygons and masks (RLE) are
                kept as they are; box-only objects have an empty segmentation and
                annotation_kind = "bbox".
yolo-detect     YOLO detection labels. Every reviewed object as a box (boxes of
                polygons/masks are derived from their shape).
yolo-seg        YOLO segmentation labels. Only real polygons and masks. A mask is
                converted to one polygon and the conversion error (IoU) is reported.
                Box-only objects are never turned into rectangles of "object pixels":
                the user must decide to skip them (box_only=skip). Masks too small or
                thin to give a polygon of >= 1 px² are listed before anything is
                written; the user fixes them or skips them (unconvertible=skip), and
                skipped ones are named in export_report.json. COCO keeps such masks
                unchanged as RLE.
semantic        One PNG per image: 0 = verified background, k = class k, 255 = not
                verified / ignore. Box-only regions become 255 (after a decision).
instance        One 16-bit PNG per image with a separate id per object, plus a JSON
                list linking ids to objects and classes, plus COCO JSON.
classification  Image-level labels: user tags and classes derived from reviewed objects.

Images without a split go into an "unsplit" group, and no training config is
written that would pretend otherwise.
"""
from __future__ import annotations

import csv
import io
import json
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

from . import masks as M

FORMATS = ("coco", "yolo-detect", "yolo-seg", "semantic", "instance", "classification")
SPLIT_ORDER = ("train", "val", "test", "unsplit")


class NeedsDecision(Exception):
    """The export cannot continue without a user decision (409 in the API)."""
    def __init__(self, msg: str, count: int, kind: str = "box_only", objects: list[dict] | None = None):
        super().__init__(msg)
        self.count = count
        self.kind = kind
        self.objects = objects or []


# ---------------------------------------------------------------- geometry helpers

def object_mask(a: dict, h: int, w: int) -> np.ndarray | None:
    if a["kind"] == "mask":
        return M.decode(a["rle"])
    if a["kind"] == "polygon":
        return M.rasterize_polygon(a["polygon"], h, w)
    return None


def yolo_box(a: dict, W: int, H: int) -> tuple[float, float, float, float]:
    """Clip the CORNERS to the image first, then recompute centre and size."""
    x0, y0 = min(max(a["x"], 0.0), W), min(max(a["y"], 0.0), H)
    x1, y1 = min(max(a["x"] + a["w"], 0.0), W), min(max(a["y"] + a["h"], 0.0), H)
    return ((x0 + x1) / 2 / W, (y0 + y1) / 2 / H, (x1 - x0) / W, (y1 - y0) / H)


def _group(im: dict) -> str:
    return im.get("split") or "unsplit"


# ---------------------------------------------------------------- COCO

def build_coco(project, classes, images, anns, tags) -> dict:
    cat_id = {c["id"]: i + 1 for i, c in enumerate(classes)}
    name = {c["id"]: c["name"] for c in classes}
    out = {
        "info": {"description": f"{project['name']} - exported from AI Image Annotator",
                 "date_created": datetime.now(timezone.utc).isoformat()},
        "licenses": [],
        "categories": [{"id": cat_id[c["id"]], "name": c["name"], "supercategory": "",
                        "source_category_id": c.get("source_category_id")} for c in classes],
        "images": [], "annotations": [],
    }
    for im in images:
        out["images"].append({
            "id": im["id"], "file_name": im["filename"], "width": im["width"], "height": im["height"],
            "split": im.get("split"), "reviewed": im["status"] == "done",
            "empty_confirmed": bool(im.get("empty_confirmed")), "video_id": im.get("video_id"),
            "source_image_id": im.get("source_image_id"), "source_filename": im.get("source_filename"),
            "uploaded_as": im.get("uploaded_as", im["filename"]),
            "tags": [name[c] for c in tags.get(im["id"], [])],
        })
    for a in anns:
        if a["kind"] == "polygon":
            seg = [[round(v, 2) for p in a["polygon"] for v in p]]
        elif a["kind"] == "mask":
            seg = a["rle"]
        else:
            seg = []
        out["annotations"].append({
            "id": a["id"], "image_id": a["image_id"], "category_id": cat_id[a["class_id"]],
            "bbox": [round(a["x"], 2), round(a["y"], 2), round(a["w"], 2), round(a["h"], 2)],
            "area": round(a["area"], 2), "segmentation": seg, "iscrowd": 0,
            "annotation_kind": a["kind"], "uid": a["uid"], "origin": a["origin"], "edited": bool(a["edited"]),
        })
    return out


# ---------------------------------------------------------------- main entry

def export_filename(im: dict) -> str:
    """Name of the image file inside the export. Upload normalisation may store a
    photo as PNG (rotated phone photo, TIFF, 16-bit ...): the exported file then
    gets the extension of what it really contains."""
    name, stored = Path(im["filename"]), Path(im["stored_name"]).suffix.lower()
    same = {name.suffix.lower(), stored} <= {".jpg", ".jpeg"} or name.suffix.lower() == stored
    return name.name if same else name.stem + stored


def build_zip(fmt: str, project: dict, classes: list[dict], images: list[dict], anns: list[dict],
              tags: dict, images_dir: Path, box_only: str = "ask", only_done: bool = True,
              unconvertible: str = "ask") -> bytes:
    images = [dict(im, filename=export_filename(im), uploaded_as=im["filename"]) for im in images]
    stems = [Path(im["filename"]).stem.lower() for im in images]
    for im, stem in zip(images, stems):      # "a.jpg" and "a.png" would share YOLO label "a.txt"
        if stems.count(stem) > 1:
            im["filename"] = f"{im['id']}_{im['filename']}"
    if fmt not in FORMATS:
        raise ValueError(f"unknown format {fmt}")
    by_image: dict[int, list[dict]] = {}
    for a in anns:
        by_image.setdefault(a["image_id"], []).append(a)
    class_index = {c["id"]: i for i, c in enumerate(classes)}
    class_name = {c["id"]: c["name"] for c in classes}
    groups: dict[str, list[dict]] = {}
    for im in images:
        groups.setdefault(_group(im), []).append(im)

    n_box_only = sum(1 for a in anns if a["kind"] == "bbox")
    if fmt in ("yolo-seg", "semantic", "instance") and n_box_only and box_only != "skip":
        raise NeedsDecision(
            f"{n_box_only} object(s) only have a box. A box contains water and background, so it cannot be "
            f"exported as segmentation pixels. Export with box_only=skip to leave them out (semantic maps mark "
            f"their area as 'ignore' = 255), or outline them first.", n_box_only)

    # yolo-seg: convert every mask BEFORE writing anything, so a mask that cannot
    # become a polygon gives a clear decision instead of a broken export
    conversions_by_uid: dict[str, M.Conversion] = {}
    unconvertible_objs = []
    if fmt == "yolo-seg":
        image_name = {im["id"]: im["filename"] for im in images}
        for a in anns:
            if a["kind"] != "mask":
                continue
            m = M.decode(a["rle"])
            conv = M.mask_to_polygon(m, simplify=0.5)
            problem = M.polygon_problem(conv, int(m.sum()))
            if problem:
                unconvertible_objs.append({"image_id": a["image_id"], "image": image_name[a["image_id"]],
                                           "uid": a["uid"], "class": class_name[a["class_id"]],
                                           "area_px": int(m.sum()), "problem": problem})
            else:
                conversions_by_uid[a["uid"]] = conv
        if unconvertible_objs and unconvertible != "skip":
            raise NeedsDecision(
                f"{len(unconvertible_objs)} mask(s) are too small or too thin to become a YOLO polygon. "
                f"Open the image(s) and redraw or delete the object, or export with these objects left out "
                f"(they are listed in export_report.json; COCO export keeps them as masks).",
                len(unconvertible_objs), kind="unconvertible", objects=unconvertible_objs)
    skip_uids = {o["uid"] for o in unconvertible_objs}

    report = {"format": fmt, "created": datetime.now(timezone.utc).isoformat(), "only_done": only_done,
              "images": {g: len(v) for g, v in groups.items()}, "objects": len(anns),
              "objects_by_kind": {k: sum(1 for a in anns if a["kind"] == k) for k in ("bbox", "polygon", "mask")},
              "notes": []}
    if "unsplit" in groups:
        report["notes"].append(f"{len(groups['unsplit'])} image(s) have no split and are in 'unsplit'.")

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for g, ims in groups.items():
            for im in ims:
                zf.write(images_dir / im["stored_name"], f"images/{g}/{im['filename']}")

        if fmt == "coco":
            for g, ims in groups.items():
                ids = {im["id"] for im in ims}
                coco = build_coco(project, classes, ims, [a for a in anns if a["image_id"] in ids], tags)
                zf.writestr(f"annotations/{g}.json", json.dumps(coco))

        elif fmt in ("yolo-detect", "yolo-seg"):
            conversions, skipped = [], []
            for g, ims in groups.items():
                for im in ims:
                    W, H = im["width"], im["height"]
                    lines = []
                    for a in by_image.get(im["id"], []):
                        k = class_index[a["class_id"]]
                        if fmt == "yolo-detect":
                            cx, cy, bw, bh = yolo_box(a, W, H)
                            lines.append(f"{k} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
                            continue
                        if a["kind"] == "bbox":
                            skipped.append({"image": im["filename"], "uid": a["uid"], "class": class_name[a["class_id"]]})
                            continue
                        if a["uid"] in skip_uids:
                            continue
                        if a["kind"] == "polygon":
                            pts = a["polygon"]
                        else:
                            conv = conversions_by_uid[a["uid"]]
                            pts = conv.polygon
                            conversions.append({"image": im["filename"], "uid": a["uid"], "iou": round(conv.iou, 4),
                                                "lossy": conv.lossy, "message": conv.message})
                        coords = " ".join(f"{min(max(x / W, 0), 1):.6f} {min(max(y / H, 0), 1):.6f}" for x, y in pts)
                        lines.append(f"{k} {coords}")
                    stem = Path(im["filename"]).stem
                    zf.writestr(f"labels/{g}/{stem}.txt", "\n".join(lines) + ("\n" if lines else ""))
            # quoted (JSON strings are valid YAML), so label names such as "red: cup", "yes" or
            # "#fragment" stay text instead of breaking the file or turning into booleans / comments
            names = "\n".join(f"  {i}: {json.dumps(c['name'], ensure_ascii=False)}" for i, c in enumerate(classes))
            if {"train", "val"} <= set(groups) and "unsplit" not in groups:
                test = "test: images/test\n" if "test" in groups else ""
                zf.writestr("data.yaml", f"path: .\ntrain: images/train\nval: images/val\n{test}names:\n{names}\n")
            else:
                report["notes"].append("No data.yaml written: a training config needs separate train and val "
                                       "images and no unsplit images. Assign splits first.")
                zf.writestr("classes.yaml", f"names:\n{names}\n")
            if fmt == "yolo-seg":
                report["mask_to_polygon"] = {
                    "count": len(conversions),
                    "lossy": sum(c["lossy"] for c in conversions),
                    "mean_iou": round(float(np.mean([c["iou"] for c in conversions])), 4) if conversions else None,
                    "min_iou": min((c["iou"] for c in conversions), default=None),
                    "objects": conversions,
                }
                report["box_only_skipped"] = skipped
                report["unconvertible_skipped"] = unconvertible_objs
                if skipped:
                    report["notes"].append(f"{len(skipped)} box-only object(s) were left out. Their images now look "
                                           "like those objects are background: do not train on them unless outlined.")
                if unconvertible_objs:
                    report["notes"].append(f"{len(unconvertible_objs)} mask(s) too small or thin for a polygon were "
                                           "left out (see unconvertible_skipped); the COCO export keeps them.")

        elif fmt in ("semantic", "instance"):
            overlaps, skipped = 0, []
            legend = {"0": "background (verified: image reviewed)", "255": "ignore / not verified"}
            legend.update({str(i + 1): c["name"] for i, c in enumerate(classes)})
            for g, ims in groups.items():
                for im in ims:
                    W, H = im["width"], im["height"]
                    reviewed = im["status"] == "done"
                    objs = []
                    for a in by_image.get(im["id"], []):
                        m = object_mask(a, H, W)
                        if m is None:
                            skipped.append({"image": im["filename"], "uid": a["uid"]})
                        objs.append((a, m))
                    stem = Path(im["filename"]).stem
                    # larger objects first so smaller ones stay visible on top
                    order = sorted([o for o in objs if o[1] is not None], key=lambda o: -o[0]["area"])
                    if fmt == "semantic":
                        out = np.full((H, W), 0 if reviewed else 255, np.uint8)
                        painted = np.zeros((H, W), bool)
                        for a, _ in objs:
                            if a["kind"] == "bbox":
                                x0, y0 = int(np.floor(a["x"])), int(np.floor(a["y"]))
                                x1, y1 = int(np.ceil(a["x"] + a["w"])), int(np.ceil(a["y"] + a["h"]))
                                out[y0:y1, x0:x1] = 255
                        for a, m in order:
                            k = class_index[a["class_id"]] + 1
                            overlaps += int((painted & m & (out != k)).sum())
                            out[m] = k
                            painted |= m
                        ok, png = cv2.imencode(".png", out)
                        zf.writestr(f"semantic/{g}/{stem}.png", png.tobytes())
                    else:
                        out = np.zeros((H, W), np.uint16)
                        listing = []
                        for i, (a, m) in enumerate(order, start=1):
                            overlaps += int(((out > 0) & m).sum())
                            out[m] = i
                            listing.append({"instance_id": i, "uid": a["uid"], "class": class_name[a["class_id"]],
                                            "kind": a["kind"], "area": a["area"]})
                        ok, png = cv2.imencode(".png", out)
                        zf.writestr(f"instance/{g}/{stem}.png", png.tobytes())
                        zf.writestr(f"instance/{g}/{stem}.json", json.dumps({
                            "image": im["filename"], "reviewed": reviewed, "instances": listing}))
            if fmt == "instance":
                for g, ims in groups.items():
                    ids = {im["id"] for im in ims}
                    zf.writestr(f"annotations/{g}.json", json.dumps(
                        build_coco(project, classes, ims, [a for a in anns if a["image_id"] in ids], tags)))
            zf.writestr("classes.json", json.dumps(legend, indent=1))
            report["overlap_pixels_overwritten"] = overlaps
            report["box_only_skipped"] = skipped
            report["notes"].append("Overlaps: objects are painted from largest to smallest area, so a smaller "
                                   "object on top of a larger one keeps its pixels.")

        elif fmt == "classification":
            rows = []
            for g, ims in groups.items():
                for im in ims:
                    reviewed = im["status"] == "done"
                    derived = sorted({class_name[a["class_id"]] for a in by_image.get(im["id"], [])})
                    rows.append({
                        "file": f"images/{g}/{im['filename']}", "split": g, "reviewed": reviewed,
                        "no_objects_confirmed": bool(im.get("empty_confirmed")) and reviewed,
                        "user_tags": ";".join(sorted(class_name[c] for c in tags.get(im["id"], []))),
                        "classes_from_objects": ";".join(derived) if reviewed else "",
                    })
            s = io.StringIO()
            w = csv.DictWriter(s, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
            zf.writestr("labels.csv", s.getvalue())
            report["notes"].append("classes_from_objects is only filled for reviewed images; an empty value for an "
                                   "unreviewed image means 'not labelled yet', not 'no objects'.")

        zf.writestr("export_report.json", json.dumps(report, indent=1))
    return buf.getvalue()
