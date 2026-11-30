"""Why do app annotations and reference labels disagree? Object-level diagnosis plus pictures.

For every reviewed image of the given projects, each app object and each reference
object is put into exactly one group (IoU = mask IoU when both have a shape, else box IoU):

App objects (predictions)
- match: same category as a reference object and IoU >= --iou (a true positive, as in
  annotation_quality.py);
- other_label: IoU >= --iou with a reference object of ANOTHER category
  (the right object, a different label);
- loose_outline: same category, but best IoU only between --touch and --iou
  (the right object, outline does not fit well enough);
- other_overlap: overlaps a reference object (IoU >= --touch) that does not fit the
  groups above;
- not_in_reference: no reference object overlaps (IoU < --touch); either a false
  detection or an object the reference does not label.
Reference objects: match / other_label / loose_outline / other_overlap / missed (nothing
drawn on it).

Outputs in --out: diagnosis.csv (one row per object), summary.json (counts per project),
and for each project a sheet of side-by-side pictures (reference left, app right),
project<id>_sheet_<n>.jpg, for the report.

    python -m evaluation.study_diagnosis --project-id 11 12 13 14 \\
        --coco .../instances_train_trashcan.json .../instances_val_trashcan.json --out reports/diagnosis
"""
import argparse
import csv
import json
import sqlite3
import sys
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app import config  # noqa: E402
from app import masks as M  # noqa: E402
from evaluation.annotation_quality import box_iou, greedy_match  # noqa: E402
from scripts.coco_utils import ann_to_mask  # noqa: E402

PANEL_W = 480


def iou(p, r):
    if p["mask"] is not None and r["mask"] is not None:
        return M.iou(p["mask"], r["mask"])
    return box_iou(p["box"], r["box"])


def classify(finals, refs, thr, touch):
    """Group labels for app objects and reference objects of one image (see module doc)."""
    f_group, r_group = ["?"] * len(finals), ["?"] * len(refs)
    # 1. true positives exactly as annotation_quality.py: greedy one-to-one per category
    for cat in {o["cat"] for o in finals} | {r["cat"] for r in refs}:
        P = [i for i, o in enumerate(finals) if o["cat"] == cat]
        R = [j for j, r in enumerate(refs) if r["cat"] == cat]
        for i, j, _ in greedy_match([finals[i] for i in P], [refs[j] for j in R], iou, thr):
            f_group[P[i]], r_group[R[j]] = "match", "match"
    ious = np.array([[iou(o, r) for r in refs] for o in finals]) if finals and refs else np.zeros((len(finals), len(refs)))
    for i, o in enumerate(finals):
        if f_group[i] != "?":
            continue
        row = ious[i] if refs else np.zeros(0)
        same = [v for v, r in zip(row, refs) if r["cat"] == o["cat"]]
        other = [v for v, r in zip(row, refs) if r["cat"] != o["cat"]]
        if other and max(other) >= thr:
            f_group[i] = "other_label"
        elif same and max(same) >= touch:
            f_group[i] = "loose_outline"
        elif len(row) and row.max() >= touch:
            f_group[i] = "other_overlap"
        else:
            f_group[i] = "not_in_reference"
    for j, r in enumerate(refs):
        if r_group[j] != "?":
            continue
        col = ious[:, j] if finals else np.zeros(0)
        same = [v for v, o in zip(col, finals) if o["cat"] == r["cat"]]
        other = [v for v, o in zip(col, finals) if o["cat"] != r["cat"]]
        if other and max(other) >= thr:
            r_group[j] = "other_label"
        elif same and max(same) >= touch:
            r_group[j] = "loose_outline"
        elif len(col) and col.max() >= touch:
            r_group[j] = "other_overlap"
        else:
            r_group[j] = "missed"
    best = [(float(ious[i].max()) if refs else 0.0) for i in range(len(finals))]
    best_r = [(float(ious[:, j].max()) if finals else 0.0) for j in range(len(refs))]
    return f_group, r_group, best, best_r


def color_of(name: str):
    h = (sum(map(ord, name)) * 37) % 180
    hsv = np.uint8([[[h, 200, 255]]])
    return tuple(int(c) for c in cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0, 0])


def draw(img, objs, title):
    out = img.copy()
    for o in objs:
        c = color_of(o["cat"])
        if o["mask"] is not None:
            cs, _ = cv2.findContours(o["mask"].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            overlay = out.copy()
            cv2.drawContours(overlay, cs, -1, c, -1)
            out = cv2.addWeighted(overlay, 0.25, out, 0.75, 0)
            cv2.drawContours(out, cs, -1, c, 2)
        else:
            x, y, w, h = [int(round(v)) for v in o["box"]]
            cv2.rectangle(out, (x, y), (x + w, y + h), c, 2)
        x, y = int(o["box"][0]), max(12, int(o["box"][1]) - 3)
        cv2.putText(out, o["cat"], (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(out, o["cat"], (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, c, 1, cv2.LINE_AA)
    s = PANEL_W / out.shape[1]
    out = cv2.resize(out, (PANEL_W, int(round(out.shape[0] * s))), interpolation=cv2.INTER_AREA)
    bar = np.full((22, PANEL_W, 3), 255, np.uint8)
    cv2.putText(bar, title, (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (30, 30, 30), 1, cv2.LINE_AA)
    return np.vstack([bar, out])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--project-id", type=int, nargs="+", required=True)
    ap.add_argument("--coco", type=Path, nargs="+", required=True, help="reference COCO JSON file(s)")
    ap.add_argument("--db", type=Path, default=config.DB_PATH)
    ap.add_argument("--images-dir", type=Path, default=None, help="default: 'images' next to the database")
    ap.add_argument("--iou", type=float, default=0.5)
    ap.add_argument("--touch", type=float, default=0.1, help="IoU from which two objects count as overlapping")
    ap.add_argument("--per-sheet", type=int, default=6, help="images per picture sheet")
    ap.add_argument("--out", type=Path, default=Path("reports/diagnosis"))
    args = ap.parse_args()
    images_dir = args.images_dir or args.db.parent / "images"

    ref_images, ref_anns, ref_cats = {}, defaultdict(list), {}
    for path in args.coco:
        d = json.loads(path.read_text())
        ref_cats.update({c["id"]: c["name"] for c in d["categories"]})
        by_id = {im["id"]: im["file_name"] for im in d["images"]}
        for im in d["images"]:
            ref_images[im["file_name"]] = im
        for a in d["annotations"]:
            ref_anns[by_id[a["image_id"]]].append(a)

    conn = sqlite3.connect(args.db)
    conn.row_factory = sqlite3.Row
    args.out.mkdir(parents=True, exist_ok=True)
    rows, summary = [], {}
    for pid in args.project_id:
        proj = conn.execute("SELECT name FROM projects WHERE id = ?", (pid,)).fetchone()
        if proj is None:
            raise SystemExit(f"project {pid} not found in {args.db}")
        modes = sorted({r[0] for r in conn.execute(
            "SELECT DISTINCT t.mode FROM trials t JOIN events e ON e.trial_id = t.id JOIN images i ON i.id = e.image_id "
            "WHERE i.project_id = ?", (pid,))})
        classes = {r["id"]: ref_cats.get(r["source_category_id"], r["name"]) for r in conn.execute(
            "SELECT id, name, source_category_id FROM classes WHERE project_id = ?", (pid,))}
        fc, rc, panels = Counter(), Counter(), []
        kinds = Counter()
        images = [dict(r) for r in conn.execute(
            "SELECT * FROM images WHERE project_id = ? AND status = 'done' ORDER BY id", (pid,))]
        for k, im in enumerate(images, 1):
            key = im["source_filename"] or im["filename"]
            if key not in ref_images:
                continue
            H, W = im["height"], im["width"]
            refs = [{"cat": ref_cats[a["category_id"]], "mask": ann_to_mask(a, H, W), "box": a["bbox"]}
                    for a in ref_anns[key]]
            finals = []
            for a in conn.execute("SELECT * FROM annotations WHERE image_id = ?", (im["id"],)):
                m = None
                if a["kind"] == "mask":
                    m = M.decode(json.loads(a["rle"]))
                elif a["kind"] == "polygon":
                    m = M.rasterize_polygon(json.loads(a["polygon"]), H, W)
                finals.append({"cat": classes[a["class_id"]], "mask": m, "box": [a["x"], a["y"], a["w"], a["h"]],
                               "kind": a["kind"], "origin": a["origin"]})
                kinds[a["kind"]] += 1
            fg, rg, best, best_r = classify(finals, refs, args.iou, args.touch)
            fc.update(fg)
            rc.update(rg)
            for o, g, b in zip(finals, fg, best):
                rows.append({"project_id": pid, "image": key, "side": "app", "category": o["cat"], "kind": o["kind"],
                             "origin": o["origin"], "group": g, "best_iou_any": round(b, 3)})
            for r, g, b in zip(refs, rg, best_r):
                rows.append({"project_id": pid, "image": key, "side": "reference", "category": r["cat"], "kind": "mask",
                             "origin": "reference", "group": g, "best_iou_any": round(b, 3)})
            img = cv2.imread(str(images_dir / im["stored_name"]), cv2.IMREAD_COLOR)
            if img is None:
                img = np.full((H, W, 3), 90, np.uint8)
            left = draw(img, refs, f"{k}. reference ({len(refs)})")
            right = draw(img, finals, f"{k}. app ({len(finals)}): " + ", ".join(sorted(set(fg))) if finals
                         else f"{k}. app: nothing labelled")
            h = max(left.shape[0], right.shape[0])
            pad = lambda p: np.vstack([p, np.full((h - p.shape[0], PANEL_W, 3), 255, np.uint8)])
            panels.append(np.hstack([pad(left), np.full((h, 6, 3), 255, np.uint8), pad(right)]))
        for s in range(0, len(panels), args.per_sheet):
            chunk = panels[s:s + args.per_sheet]
            w = max(p.shape[1] for p in chunk)
            sheet = np.vstack([np.vstack([np.hstack([p, np.full((p.shape[0], w - p.shape[1], 3), 255, np.uint8)]),
                                          np.full((8, w, 3), 255, np.uint8)]) for p in chunk])
            cv2.imwrite(str(args.out / f"project{pid}_sheet_{s // args.per_sheet + 1}.jpg"), sheet,
                        [cv2.IMWRITE_JPEG_QUALITY, 88])
        summary[str(pid)] = {"name": proj["name"], "modes": modes, "images": len(images),
                             "app_objects": dict(fc), "app_object_kinds": dict(kinds), "reference_objects": dict(rc)}
    with open(args.out / "diagnosis.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["project_id", "image", "side", "category", "kind", "origin", "group",
                                          "best_iou_any"])
        w.writeheader()
        w.writerows(rows)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=1))
    for pid, s in summary.items():
        print(f"project {pid} ({s['name']}, {'/'.join(s['modes']) or 'no trial'}): {s['images']} images")
        print(f"   app objects:       {s['app_objects']}   kinds {s['app_object_kinds']}")
        print(f"   reference objects: {s['reference_objects']}")
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
