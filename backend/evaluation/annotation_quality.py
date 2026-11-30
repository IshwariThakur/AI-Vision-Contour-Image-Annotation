"""Quality of annotations made in the app, against separate reference labels.

Two things are measured separately, on the same reference objects:
- raw model output: the SAM mask exactly as suggested (before any human edit),
  for every suggestion the user accepted;
- final reviewed annotations: what the user saved after correction.
A good final dataset can come from a poor raw mask that was heavily corrected,
so the two numbers are reported side by side, with the suggestion outcomes.

Matching: per image and category, greedy one-to-one by IoU (mask IoU when both
sides have a shape, box IoU when the app object is box-only). A match needs
IoU >= --iou. Reference objects are linked to app images through the
original file name kept by the importer.

    python -m evaluation.annotation_quality --project-id 3 \
        --coco .../instances_val_trashcan.json [--coco .../instances_train_trashcan.json] \
        --out reports/annotation_quality
"""
import argparse
import csv
import json
import sqlite3
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app import config  # noqa: E402
from app import masks as M  # noqa: E402
from scripts.coco_utils import ann_to_mask  # noqa: E402


def box_iou(a, b):
    ax0, ay0, aw, ah = a
    bx0, by0, bw, bh = b
    iw = max(0.0, min(ax0 + aw, bx0 + bw) - max(ax0, bx0))
    ih = max(0.0, min(ay0 + ah, by0 + bh) - max(ay0, by0))
    inter = iw * ih
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0 else 0.0


def greedy_match(preds, refs, iou_fn, thr):
    pairs = sorted(((iou_fn(p, r), i, j) for i, p in enumerate(preds) for j, r in enumerate(refs)), reverse=True)
    used_p, used_r, matches = set(), set(), []
    for v, i, j in pairs:
        if v < thr:
            break
        if i in used_p or j in used_r:
            continue
        used_p.add(i)
        used_r.add(j)
        matches.append((i, j, v))
    return matches


def prf(tp, fp, fn):
    """Precision, recall and F1 = 2TP / (2TP + FP + FN).

    A value is None only when it cannot be computed: precision without any
    prediction, recall without any reference object, F1 when there are
    neither. Predictions and references that do not match give F1 = 0."""
    p = tp / (tp + fp) if tp + fp else None
    r = tp / (tp + fn) if tp + fn else None
    f = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None
    return {"tp": tp, "fp": fp, "fn": fn, "precision": p, "recall": r, "f1": f}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--project-id", type=int, required=True)
    ap.add_argument("--coco", type=Path, nargs="+", required=True, help="reference COCO JSON file(s)")
    ap.add_argument("--db", type=Path, default=config.DB_PATH)
    ap.add_argument("--iou", type=float, default=0.5)
    ap.add_argument("--reviewed-only", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--out", type=Path, default=Path("reports/annotation_quality"))
    args = ap.parse_args()

    ref_images, ref_anns, ref_cats = {}, defaultdict(list), {}
    for path in args.coco:
        d = json.loads(path.read_text())
        ref_cats.update({c["id"]: c["name"] for c in d["categories"]})
        for im in d["images"]:
            ref_images[im["file_name"]] = im
        by_id = {im["id"]: im["file_name"] for im in d["images"]}
        for a in d["annotations"]:
            ref_anns[by_id[a["image_id"]]].append(a)

    conn = sqlite3.connect(args.db)
    conn.row_factory = sqlite3.Row
    # app label -> reference category name: through the original category id kept by the
    # importer (so a renamed label still matches), otherwise by name
    classes = {r["id"]: ref_cats.get(r["source_category_id"], r["name"]) for r in conn.execute(
        "SELECT id, name, source_category_id FROM classes WHERE project_id = ?", (args.project_id,))}
    q = "SELECT * FROM images WHERE project_id = ?" + (" AND status = 'done'" if args.reviewed_only else "")
    images = [dict(r) for r in conn.execute(q, (args.project_id,))]

    final_counts, raw_counts = defaultdict(Counter), defaultdict(Counter)
    final_ious, raw_ious, paired = [], [], []
    per_object = []
    no_reference = 0
    outcome = Counter()
    for im in images:
        key = im["source_filename"] or im["filename"]
        if key not in ref_images:
            no_reference += 1
            continue
        H, W = im["height"], im["width"]
        refs = []
        for a in ref_anns[key]:
            m = ann_to_mask(a, H, W)
            refs.append({"cat": ref_cats[a["category_id"]], "mask": m, "box": a["bbox"], "id": a["id"]})
        anns = [dict(r) for r in conn.execute("SELECT * FROM annotations WHERE image_id = ?", (im["id"],))]
        sugg = {r["id"]: dict(r) for r in conn.execute("SELECT * FROM suggestions WHERE image_id = ?", (im["id"],))}
        for s in sugg.values():
            outcome[s["status"]] += 1
        finals = []
        for a in anns:
            m = None
            if a["kind"] == "mask":
                m = M.decode(json.loads(a["rle"]))
            elif a["kind"] == "polygon":
                m = M.rasterize_polygon(json.loads(a["polygon"]), H, W)
            finals.append({"cat": classes[a["class_id"]], "mask": m, "box": [a["x"], a["y"], a["w"], a["h"]],
                           "uid": a["uid"], "kind": a["kind"], "origin": a["origin"], "edited": bool(a["edited"]),
                           "suggestion": sugg.get(a["suggestion_id"])})
            if a["origin"] == "sam":
                outcome["accepted_edited" if a["edited"] else "accepted_unchanged"] += 1

        def iou_fn(p, r):
            if p["mask"] is not None and r["mask"] is not None:
                return M.iou(p["mask"], r["mask"])
            return box_iou(p["box"], r["box"])

        for cat in {o["cat"] for o in finals} | {r["cat"] for r in refs}:
            P = [o for o in finals if o["cat"] == cat]
            R = [r for r in refs if r["cat"] == cat]
            matches = greedy_match(P, R, iou_fn, args.iou)
            final_counts[cat].update(tp=len(matches), fp=len(P) - len(matches), fn=len(R) - len(matches))
            for i, j, v in matches:
                final_ious.append(v)
                o, r = P[i], R[j]
                row = {"image": key, "ref_id": r["id"], "category": cat, "uid": o["uid"], "kind": o["kind"],
                       "origin": o["origin"], "edited": o["edited"], "final_iou": round(v, 4), "raw_iou": None}
                if o["suggestion"] is not None and r["mask"] is not None:
                    raw = M.decode(json.loads(o["suggestion"]["rle"]))
                    rv = M.iou(raw, r["mask"])
                    row["raw_iou"] = round(rv, 4)
                    raw_ious.append(rv)
                    paired.append((rv, v))
                per_object.append(row)
            # raw model output as its own detector-free measurement: accepted raw masks vs reference
            raws = [{"mask": M.decode(json.loads(o["suggestion"]["rle"])), "box": o["box"]}
                    for o in P if o["suggestion"] is not None]
            rm = greedy_match(raws, R, iou_fn, args.iou)
            raw_counts[cat].update(tp=len(rm), fp=len(raws) - len(rm), fn=0)

    def total(counts):
        c = sum(counts.values(), Counter())
        return prf(c["tp"], c["fp"], c["fn"])

    summary = {
        "iou_threshold": args.iou, "images_evaluated": len(images) - no_reference,
        "images_without_reference": no_reference,
        "final_reviewed": {"overall": total(final_counts),
                           "per_category": {c: prf(v["tp"], v["fp"], v["fn"]) for c, v in sorted(final_counts.items())},
                           "matched_mean_iou": round(float(np.mean(final_ious)), 4) if final_ious else None},
        "raw_model_output": {
            "note": "Accepted SAM suggestions exactly as produced, matched to the same references. "
                    "Rejected and superseded suggestions are counted under suggestion_outcomes.",
            "matched_mean_iou": round(float(np.mean(raw_ious)), 4) if raw_ious else None,
            "precision_of_accepted_raw_masks": total(raw_counts)["precision"],
        },
        "raw_vs_final_on_same_objects": {
            "n": len(paired),
            "mean_raw_iou": round(float(np.mean([p[0] for p in paired])), 4) if paired else None,
            "mean_final_iou": round(float(np.mean([p[1] for p in paired])), 4) if paired else None,
        },
        "suggestion_outcomes": dict(outcome),
    }
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=1))
    with open(args.out / "per_object.csv", "w", newline="") as f:
        if per_object:
            w = csv.DictWriter(f, fieldnames=list(per_object[0]))
            w.writeheader()
            w.writerows(per_object)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
