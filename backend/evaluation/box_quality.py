"""Box-level quality: the same metric for every annotation type.

annotation_quality.py compares masks with masks and falls back to box IoU only for
box-only objects. When one condition drew boxes and the other masks (study round 1),
those two scores use different metrics. This script compares everything as boxes:
the app object's bounding box (boxes as drawn; polygons and masks by their extent)
against the reference object's COCO bbox, greedy one-to-one by IoU >= --iou.

Two results per project:
- class-aware: matched within the same category (precision / recall / F1);
- class-agnostic ("found"): a reference box counts as found when any app box
  overlaps it with IoU >= --iou, whatever the label.

    python -m evaluation.box_quality --project-id 11 12 13 14 \\
        --coco .../instances_train_trashcan.json .../instances_val_trashcan.json --out reports/box_quality
"""
import argparse
import json
import sqlite3
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app import config  # noqa: E402
from evaluation.annotation_quality import box_iou, greedy_match, prf  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--project-id", type=int, nargs="+", required=True)
    ap.add_argument("--coco", type=Path, nargs="+", required=True)
    ap.add_argument("--db", type=Path, default=config.DB_PATH)
    ap.add_argument("--iou", type=float, default=0.5)
    ap.add_argument("--out", type=Path, default=Path("reports/box_quality"))
    args = ap.parse_args()

    ref_boxes, ref_cats = defaultdict(list), {}
    for path in args.coco:
        d = json.loads(path.read_text())
        ref_cats.update({c["id"]: c["name"] for c in d["categories"]})
        name = {im["id"]: im["file_name"] for im in d["images"]}
        for a in d["annotations"]:
            ref_boxes[name[a["image_id"]]].append({"cat": a["category_id"], "box": a["bbox"]})

    conn = sqlite3.connect(args.db)
    conn.row_factory = sqlite3.Row
    fn = lambda p, r: box_iou(p["box"], r["box"])  # noqa: E731
    summary = {}
    for pid in args.project_id:
        classes = {r["id"]: ref_cats.get(r["source_category_id"], r["name"]) for r in conn.execute(
            "SELECT id, name, source_category_id FROM classes WHERE project_id = ?", (pid,))}
        tp = fp = fnn = found = n_ref = n_app = 0
        ious, kinds = [], defaultdict(int)
        for im in conn.execute("SELECT * FROM images WHERE project_id = ? AND status = 'done'", (pid,)):
            key = im["source_filename"] or im["filename"]
            refs = [{"cat": ref_cats[r["cat"]], "box": r["box"]} for r in ref_boxes.get(key, [])]
            apps = [{"cat": classes[a["class_id"]], "box": [a["x"], a["y"], a["w"], a["h"]]}
                    for a in conn.execute("SELECT * FROM annotations WHERE image_id = ?", (im["id"],))]
            for a in conn.execute("SELECT kind FROM annotations WHERE image_id = ?", (im["id"],)):
                kinds[a["kind"]] += 1
            n_ref += len(refs)
            n_app += len(apps)
            found += len(greedy_match(apps, refs, fn, args.iou))          # any label
            for cat in {o["cat"] for o in apps} | {r["cat"] for r in refs}:
                P = [o for o in apps if o["cat"] == cat]
                R = [r for r in refs if r["cat"] == cat]
                m = greedy_match(P, R, fn, args.iou)
                tp += len(m)
                fp += len(P) - len(m)
                fnn += len(R) - len(m)
                ious += [v for _, _, v in m]
        summary[str(pid)] = {
            "project": conn.execute("SELECT name FROM projects WHERE id = ?", (pid,)).fetchone()[0],
            "app_object_kinds": dict(kinds), "reference_objects": n_ref, "app_objects": n_app,
            "found_any_label": found, "class_aware": prf(tp, fp, fnn),
            "matched_mean_box_iou": round(sum(ious) / len(ious), 4) if ious else None}
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(f"| project | kinds | found (any label, box IoU >= {args.iou}) | precision | recall | F1 | mean box IoU |")
    print("|---|---|---|---|---|---|---|")
    for s in summary.values():
        c = s["class_aware"]
        f = lambda v: "-" if v is None else f"{v:.2f}"  # noqa: E731
        print(f"| {s['project']} | {', '.join(f'{k} {v}' for k, v in s['app_object_kinds'].items())} | "
              f"{s['found_any_label']} of {s['reference_objects']} | {f(c['precision'])} | {f(c['recall'])} | "
              f"{f(c['f1'])} | {f(s['matched_mean_box_iou'])} |")


if __name__ == "__main__":
    main()
