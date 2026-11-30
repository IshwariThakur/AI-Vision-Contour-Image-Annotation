"""How well does the object finder (Grounding DINO, zero-shot) find a dataset's
categories when only their NAMES are given? Uses exactly the app's detector
code (app/detector.py), on any COCO-format dataset.

    python -m evaluation.detector_benchmark --coco <instances.json> --images <folder> \\
        --model-dir ../weights/grounding-dino-tiny --limit-images 300 --out ../reports/detector_test

For each image, all category names (e.g. "trash bag", "animal fish") are the
queries. A predicted box is correct if it has the right category and IoU >= 0.5
with a reference box not matched yet (greedy, highest score first).

Reported per category and overall:
- AP50: average precision at IoU 0.5 (all-point interpolation), from all boxes
  above --min-score; the standard detection measure.
- precision / recall at --threshold (the app's default "normal" setting).
- mean IoU of the correct boxes, boxes per image, detector time per image.
COCO "crowd" regions are not counted as objects (and boxes on them are neither
right nor wrong). This is zero-shot: the model was never trained on the dataset.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.detector import GroundingDinoService, box_iou, query_text  # noqa: E402
from scripts.coco_utils import read_manifest  # noqa: E402


def average_precision(scores: list[float], correct: list[bool], n_ref: int) -> float | None:
    if n_ref == 0:
        return None
    if not scores:
        return 0.0
    order = np.argsort(-np.asarray(scores))
    tp = np.asarray(correct, float)[order]
    ctp, cfp = np.cumsum(tp), np.cumsum(1 - tp)
    recall = ctp / n_ref
    precision = ctp / np.maximum(ctp + cfp, 1e-9)
    r = np.concatenate([[0.0], recall, [1.0]])
    p = np.concatenate([[1.0], precision, [0.0]])
    for i in range(len(p) - 2, -1, -1):
        p[i] = max(p[i], p[i + 1])
    idx = np.where(r[1:] != r[:-1])[0]
    return float(np.sum((r[idx + 1] - r[idx]) * p[idx + 1]))


def match(dets: list[dict], refs: list[dict]) -> list[dict]:
    """Greedy matching per category, highest score first. Marks each detection."""
    used = set()
    out = []
    for d in sorted(dets, key=lambda d: -d["score"]):
        best, best_iou = None, 0.5
        crowd_hit = False
        for i, r in enumerate(refs):
            if r["cat"] != d["label"]:
                continue
            iou = box_iou(d["box"], r["box"])
            if r["crowd"]:
                crowd_hit = crowd_hit or iou >= 0.5
                continue
            if i not in used and iou >= best_iou:
                best, best_iou = i, iou
        if best is not None:
            used.add(best)
            out.append({**d, "correct": True, "iou": best_iou, "ignore": False})
        else:
            out.append({**d, "correct": False, "iou": 0.0, "ignore": crowd_hit})
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--coco", required=True, type=Path, nargs="+")
    ap.add_argument("--images", required=True, type=Path, nargs="+", help="image folder per COCO file, same order")
    ap.add_argument("--manifest", type=Path, default=None)
    ap.add_argument("--split", choices=["train", "val", "test"], default=None)
    ap.add_argument("--model-dir", type=Path, required=True)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--limit-images", type=int, default=None)
    ap.add_argument("--min-score", type=float, default=0.05, help="lowest box score kept (for AP)")
    ap.add_argument("--threshold", type=float, default=0.30, help="score for precision/recall (app default)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", type=Path, default=Path("reports/detector_benchmark"))
    args = ap.parse_args()
    if len(args.coco) != len(args.images):
        ap.error("give one --images folder per --coco file")
    manifest = read_manifest(args.manifest) if args.manifest else None

    images, refs_by, cat_names = [], defaultdict(list), {}
    for src, (cpath, idir) in enumerate(zip(args.coco, args.images)):
        coco = json.loads(cpath.read_text())
        for c in coco["categories"]:
            cat_names.setdefault(c["name"], query_text(c["name"]))
        name_of = {c["id"]: c["name"] for c in coco["categories"]}
        for a in coco["annotations"]:
            x, y, w, h = a["bbox"]
            refs_by[(src, a["image_id"])].append({"cat": name_of[a["category_id"]], "box": (x, y, x + w, y + h),
                                                  "crowd": bool(a.get("iscrowd"))})
        for im in coco["images"]:
            if manifest is not None:
                row = manifest.get(im["file_name"])
                if not row or (args.split and row["exp_split"] != args.split):
                    continue
            images.append({**im, "_key": (src, im["id"]), "_dir": idir})
    random.Random(args.seed).shuffle(images)
    if args.limit_images:
        images = images[: args.limit_images]
    names = sorted(cat_names)
    queries = [(n, cat_names[n]) for n in names]

    det = GroundingDinoService(args.model_dir, args.device)
    det.load()
    per_cat = defaultdict(lambda: {"scores": [], "correct": [], "ious": [], "n_ref": 0})
    rows, times, skipped = [], [], defaultdict(int)
    for k, im in enumerate(images):
        bgr = cv2.imread(str(im["_dir"] / im["file_name"]), cv2.IMREAD_COLOR)
        if bgr is None:
            skipped["unreadable_image"] += 1
            continue
        refs = refs_by[im["_key"]]
        for r in refs:
            if not r["crowd"]:
                per_cat[r["cat"]]["n_ref"] += 1
        t = time.perf_counter()
        out = det.detect(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), queries, args.min_score)
        times.append((time.perf_counter() - t) * 1000)
        for d in match(out["detections"], refs):
            if d["ignore"]:
                skipped["box_on_crowd_region"] += 1
                continue
            pc = per_cat[d["label"]]
            pc["scores"].append(d["score"])
            pc["correct"].append(d["correct"])
            if d["correct"]:
                pc["ious"].append(d["iou"])
            rows.append({"image": im["file_name"], "category": d["label"], "score": round(d["score"], 4),
                         "correct": int(d["correct"]), "iou": round(d["iou"], 4),
                         "box": [round(v, 1) for v in d["box"]]})
        if (k + 1) % 50 == 0:
            print(f"{k + 1}/{len(images)} images", flush=True)

    def stats(pc):
        sc, co = np.asarray(pc["scores"]), np.asarray(pc["correct"], bool)
        keep = sc >= args.threshold if len(sc) else np.zeros(0, bool)
        tp = int((co & keep).sum()) if len(sc) else 0
        n_pred = int(keep.sum()) if len(sc) else 0
        return {"references": pc["n_ref"], "ap50": average_precision(pc["scores"], pc["correct"], pc["n_ref"]),
                f"precision@{args.threshold}": tp / n_pred if n_pred else None,
                f"recall@{args.threshold}": tp / pc["n_ref"] if pc["n_ref"] else None,
                "mean_iou_correct": float(np.mean(pc["ious"])) if pc["ious"] else None,
                "boxes_above_threshold": n_pred}

    per = {n: stats(per_cat[n]) for n in names}
    aps = [v["ap50"] for v in per.values() if v["ap50"] is not None]
    allpc = {"scores": [], "correct": [], "ious": [], "n_ref": 0}
    for n in names:
        for key in ("scores", "correct", "ious"):
            allpc[key] += per_cat[n][key]
        allpc["n_ref"] += per_cat[n]["n_ref"]
    overall = stats(allpc)
    summary = {
        "model": det.describe()[0], "version": det.describe()[1], "device": det.device,
        "images": len(times), "categories": len(names), "queries": dict(queries),
        "min_score": args.min_score, "threshold": args.threshold,
        "map50_mean_over_categories": float(np.mean(aps)) if aps else None,
        "overall": overall, "per_category": per, "skipped": dict(skipped),
        "detector_ms_per_image": {"mean": float(np.mean(times)), "median": float(np.median(times))} if times else None,
        "coco": [str(c) for c in args.coco], "split": args.split, "limit_images": args.limit_images, "seed": args.seed,
    }
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=1))
    with open(args.out / "detections.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["image", "category", "score", "correct", "iou", "box"])
        w.writeheader()
        w.writerows(rows)
    fmt = lambda v: "-" if v is None else f"{v:.3f}"  # noqa: E731
    th = args.threshold
    md = [f"# Object finder (zero-shot, label names only): {summary['model']}", "",
          f"{summary['images']} images, {len(names)} categories, device {det.device}. "
          f"mAP50 over categories: **{fmt(summary['map50_mean_over_categories'])}**; "
          f"all boxes: precision {fmt(overall[f'precision@{th}'])}, recall {fmt(overall[f'recall@{th}'])} "
          f"at score {th}. Detector time per image: "
          f"{summary['detector_ms_per_image']['median']:.0f} ms (median)." if times else "no images", "",
          f"| category | query text | objects | AP50 | precision@{th} | recall@{th} | IoU of correct |",
          "|---|---|---|---|---|---|---|"]
    for n in names:
        v = per[n]
        md.append(f"| {n} | {cat_names[n]} | {v['references']} | {fmt(v['ap50'])} | {fmt(v[f'precision@{th}'])} | "
                  f"{fmt(v[f'recall@{th}'])} | {fmt(v['mean_iou_correct'])} |")
    if skipped:
        md += ["", "Skipped: " + ", ".join(f"{k} {v}" for k, v in skipped.items())]
    (args.out / "summary.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
