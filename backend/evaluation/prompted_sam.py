"""Benchmark of SAM as an ASSISTED segmentation tool on reference masks.

What this measures, and what it does not
- A person identifies the object and gives a prompt; SAM draws the mask.
  This is assisted segmentation, NOT automatic detection: the reference
  annotations are used only to place the simulated prompts. The model never
  sees the reference masks or categories.
- Prompts are simulated reproducibly:
    point   one click at the most interior point of the object
            (maximum of the distance transform)
    box     the reference bounding box; with --box-jitter f every side moves
            randomly by up to f x the box size (people do not draw tight boxes),
            so the exact box is an upper bound
    clicks  start with `point`, then up to N corrective clicks, each placed at
            the most interior point of the largest error region: positive if
            object pixels are missing, negative if background was included.
            The previous low-res logits are fed back, as in the app.
- Reported: mask IoU and Dice per prompt type, image view (raw / enhanced),
  category and object size; clicks needed to reach 85 % / 90 % IoU (NoC);
  measured encoder and decoder time on this machine.

    python -m evaluation.prompted_sam \
        --coco .../instances_train_trashcan.json .../instances_val_trashcan.json \
        --images .../train .../val \
        --manifest reports/splits/split_manifest.csv --split test --limit-images 100 \
        --checkpoint weights/sam_vit_b_01ec64.pth --out reports/sam_benchmark
"""
import argparse
import csv
import json
import platform
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app import masks as M  # noqa: E402
from app.enhance import enhance_underwater  # noqa: E402
from app.sam_service import SamService  # noqa: E402
from scripts.coco_utils import ann_to_mask, read_manifest  # noqa: E402


def interior_point(region: np.ndarray) -> tuple[float, float]:
    """Pixel centre farthest from the region border; ties go to the pixel
    closest to the centre of the tied pixels (a natural 'click in the middle')."""
    padded = np.pad(region.astype(np.uint8), 1)
    dist = cv2.distanceTransform(padded, cv2.DIST_L2, 5)[1:-1, 1:-1]
    ys, xs = np.nonzero(dist >= dist.max() - 1e-6)
    cy, cx = ys.mean(), xs.mean()
    i = int(np.argmin((ys - cy) ** 2 + (xs - cx) ** 2))
    return float(xs[i]) + 0.5, float(ys[i]) + 0.5


def size_bucket(area: float) -> str:
    return "small" if area < 32 ** 2 else "medium" if area < 96 ** 2 else "large"


def summarise(values):
    if not values:
        return None
    a = np.asarray(values, float)
    return {"n": int(len(a)), "mean": round(float(a.mean()), 4), "median": round(float(np.median(a)), 4),
            "std": round(float(a.std()), 4)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--coco", required=True, type=Path, nargs="+",
                    help="reference COCO JSON file(s), e.g. the official train and val files")
    ap.add_argument("--images", required=True, type=Path, nargs="+",
                    help="image folder for each --coco file, in the same order")
    ap.add_argument("--manifest", type=Path, default=None)
    ap.add_argument("--split", choices=["train", "val", "test"], default=None, help="experimental split (needs --manifest)")
    ap.add_argument("--limit-images", type=int, default=None)
    ap.add_argument("--min-area", type=float, default=0, help="skip reference objects smaller than this (px)")
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--model-type", default="vit_b")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--variants", nargs="+", default=["raw", "enhanced"], choices=["raw", "enhanced"])
    ap.add_argument("--prompts", nargs="+", default=["point", "box", "clicks"], choices=["point", "box", "clicks"])
    ap.add_argument("--max-clicks", type=int, default=5)
    ap.add_argument("--box-jitter", type=float, default=0.0,
                    help="random shift of each box side, as a fraction of box width/height (e.g. 0.1)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", type=Path, default=Path("reports/sam_benchmark"))
    args = ap.parse_args()

    if len(args.coco) != len(args.images):
        ap.error("give one --images folder per --coco file")
    images, cats, anns_by_image = [], {}, defaultdict(list)
    for src, (cpath, idir) in enumerate(zip(args.coco, args.images)):
        coco = json.loads(cpath.read_text())
        for c in coco["categories"]:
            if cats.setdefault(c["id"], c["name"]) != c["name"]:
                raise SystemExit(f"category id {c['id']} has different names in the given files")
        for im in coco["images"]:
            images.append(dict(im, _key=(src, im["id"]), _dir=idir))
        for a in coco["annotations"]:
            anns_by_image[(src, a["image_id"])].append(a)
    if args.split:
        if not args.manifest:
            ap.error("--split needs --manifest")
        man = read_manifest(args.manifest)
        images = [im for im in images if man.get(im["file_name"], {}).get("exp_split") == args.split]
    images = sorted(images, key=lambda im: im["file_name"])
    random.Random(args.seed).shuffle(images)
    jitter_rng = np.random.default_rng(args.seed)
    if args.limit_images:
        images = images[: args.limit_images]

    svc = SamService(args.checkpoint, args.model_type, args.device, cache_size=2)
    svc.load()
    model, checkpoint = svc.describe()

    args.out.mkdir(parents=True, exist_ok=True)
    rows, click_rows, embed_times, infer_times = [], [], defaultdict(list), []
    skipped = defaultdict(int)
    t_start = time.time()
    for n, im in enumerate(images, 1):
        bgr = cv2.imread(str(im["_dir"] / im["file_name"]))
        if bgr is None:
            skipped["unreadable_image"] += 1
            continue
        H, W = bgr.shape[:2]
        refs = []
        for a in anns_by_image[im["_key"]]:
            if a.get("iscrowd"):            # COCO "crowd" regions are groups, not single objects
                skipped["crowd_region"] += 1
                continue
            m = ann_to_mask(a, H, W)
            if m is None or not m.any():
                skipped["no_segmentation"] += 1
                continue
            if m.sum() < args.min_area:
                skipped["below_min_area"] += 1
                continue
            refs.append((a, m))
        if not refs:
            continue
        for variant in args.variants:
            img = enhance_underwater(bgr) if variant == "enhanced" else bgr
            rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            key = (im["file_name"], variant)
            for a, gt in refs:
                base = {"image": im["file_name"], "ann_id": a["id"], "category": cats[a["category_id"]],
                        "area": int(gt.sum()), "size": size_bucket(gt.sum()), "variant": variant}

                def run(points, labels, box, parent=None):
                    out = svc.predict(key, lambda: rgb, points, labels, box, parent)
                    if not out["cached"]:
                        embed_times[variant].append(out["embed_ms"])
                    infer_times.append(out["infer_ms"])
                    return out

                if "point" in args.prompts or "clicks" in args.prompts:
                    pt = interior_point(gt)
                    out = run([list(pt)], [1], None)
                    if "point" in args.prompts:
                        rows.append(base | {"prompt": "point", "iou": M.iou(out["mask"], gt), "dice": M.dice(out["mask"], gt),
                                            "score": out["score"], "infer_ms": out["infer_ms"]})
                    if "clicks" in args.prompts:
                        points, labels = [list(pt)], [1]
                        ious = [M.iou(out["mask"], gt)]
                        pred = out
                        for k in range(args.max_clicks - 1):
                            fn = gt & ~pred["mask"]
                            fp = pred["mask"] & ~gt
                            if not fn.any() and not fp.any():
                                break
                            n_fn, lab_fn = cv2.connectedComponents(fn.astype(np.uint8))
                            n_fp, lab_fp = cv2.connectedComponents(fp.astype(np.uint8))
                            best_fn = max((lab_fn == i for i in range(1, n_fn)), key=np.sum, default=None)
                            best_fp = max((lab_fp == i for i in range(1, n_fp)), key=np.sum, default=None)
                            use_fn = best_fp is None or (best_fn is not None and best_fn.sum() >= best_fp.sum())
                            region = best_fn if use_fn else best_fp
                            points.append(list(interior_point(region)))
                            labels.append(1 if use_fn else 0)
                            uid = f"bench-{im['_key'][0]}-{im['id']}-{a['id']}-{variant}-{k}"
                            svc.remember_logits(uid, pred["logits"])
                            pred = run(points, labels, None, parent=uid)
                            ious.append(M.iou(pred["mask"], gt))
                        noc = {}
                        for thr in (0.85, 0.90):
                            hit = next((i + 1 for i, v in enumerate(ious) if v >= thr), None)
                            noc[f"noc{int(thr * 100)}"] = hit if hit else args.max_clicks
                            noc[f"reached{int(thr * 100)}"] = hit is not None
                        click_rows.append(base | noc | {"ious": [round(v, 4) for v in ious]})
                if "box" in args.prompts:
                    x, y, w, h = M.bbox(gt)
                    bx = [x, y, x + w, y + h]
                    if args.box_jitter > 0:
                        d = jitter_rng.uniform(-args.box_jitter, args.box_jitter, 4) * [w, h, w, h]
                        bx = [min(max(bx[0] + d[0], 0), W - 1), min(max(bx[1] + d[1], 0), H - 1),
                              min(max(bx[2] + d[2], 1), W), min(max(bx[3] + d[3], 1), H)]
                        if bx[2] <= bx[0] + 1 or bx[3] <= bx[1] + 1:
                            bx = [x, y, x + w, y + h]
                    out = run([], [], bx)
                    rows.append(base | {"prompt": "box", "iou": M.iou(out["mask"], gt), "dice": M.dice(out["mask"], gt),
                                        "score": out["score"], "infer_ms": out["infer_ms"]})
        print(f"[{n}/{len(images)}] {im['file_name']}  objects={len(refs)}", flush=True)

    # -------------------------------------------------------------- summary
    summary = {
        "protocol": ("Simulated user prompts placed from reference masks (interior point, reference box, corrective "
                     "clicks). Assisted segmentation, not automatic detection."),
        "model": model, "checkpoint": checkpoint, "device": svc.device, "machine": platform.platform(),
        "coco": [str(c) for c in args.coco], "split": args.split, "images": len(images), "seed": args.seed,
        "box_jitter": args.box_jitter,
        "objects_evaluated": len({(r["image"], r["ann_id"]) for r in rows} | {(r["image"], r["ann_id"]) for r in click_rows}),
        "skipped": dict(skipped), "runtime_s": round(time.time() - t_start, 1),
        "timing_ms": {"image_encoder": {v: summarise(t) for v, t in embed_times.items()},
                      "prompt_decoder": summarise(infer_times)},
        "iou": {}, "dice": {}, "iou_by_category": {}, "iou_by_size": {}, "clicks": {},
    }
    groups = defaultdict(list)
    for r in rows:
        groups[(r["prompt"], r["variant"])].append(r)
    for (prompt, variant), rs in sorted(groups.items()):
        k = f"{prompt}/{variant}"
        summary["iou"][k] = summarise([r["iou"] for r in rs])
        summary["dice"][k] = summarise([r["dice"] for r in rs])
        by_cat, by_size = defaultdict(list), defaultdict(list)
        for r in rs:
            by_cat[r["category"]].append(r["iou"])
            by_size[r["size"]].append(r["iou"])
        summary["iou_by_category"][k] = {c: summarise(v) for c, v in sorted(by_cat.items())}
        summary["iou_by_size"][k] = {s: summarise(v) for s, v in sorted(by_size.items())}
    for variant in args.variants:
        cr = [r for r in click_rows if r["variant"] == variant]
        if cr:
            summary["clicks"][variant] = {
                "max_clicks": args.max_clicks,
                "mean_noc85": round(float(np.mean([r["noc85"] for r in cr])), 3),
                "mean_noc90": round(float(np.mean([r["noc90"] for r in cr])), 3),
                "reached85": round(float(np.mean([r["reached85"] for r in cr])), 4),
                "reached90": round(float(np.mean([r["reached90"] for r in cr])), 4),
                "mean_iou_after_click": [round(float(np.mean([r["ious"][min(i, len(r["ious"]) - 1)] for r in cr])), 4)
                                         for i in range(args.max_clicks)],
            }

    with open(args.out / "per_object.csv", "w", newline="") as f:
        if rows:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    with open(args.out / "clicks.csv", "w", newline="") as f:
        if click_rows:
            w = csv.DictWriter(f, fieldnames=list(click_rows[0]))
            w.writeheader()
            w.writerows(click_rows)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=1))

    md = ["# SAM prompted-segmentation benchmark", "", summary["protocol"], "",
          f"Model: {model} ({checkpoint}), device: {svc.device}. Images: {len(images)}, "
          f"objects: {summary['objects_evaluated']}. Skipped: {dict(skipped) or 'none'}.", "",
          "| prompt / view | n | mean IoU | median IoU | mean Dice |", "|---|---|---|---|---|"]
    for k, v in summary["iou"].items():
        md.append(f"| {k} | {v['n']} | {v['mean']:.3f} | {v['median']:.3f} | {summary['dice'][k]['mean']:.3f} |")
    if summary["clicks"]:
        md += ["", "| view | mean NoC@85 | reached 85 % | mean NoC@90 | reached 90 % | mean IoU after click 1..N |",
               "|---|---|---|---|---|---|"]
        for v, c in summary["clicks"].items():
            md.append(f"| {v} | {c['mean_noc85']} | {c['reached85']:.1%} | {c['mean_noc90']} | {c['reached90']:.1%} | "
                      f"{', '.join(f'{x:.3f}' for x in c['mean_iou_after_click'])} |")
        md.append(f"\nNoC counts a failure to reach the threshold as {args.max_clicks} clicks.")
    keys = [k for k in summary["iou_by_category"] if not k.startswith("clicks")]
    if keys:
        cats_all = sorted({c for k in keys for c in summary["iou_by_category"][k]})
        md += ["", "Mean IoU per category:", "", "| category | n | " + " | ".join(keys) + " |",
               "|---|---|" + "---|" * len(keys)]
        for c in cats_all:
            n = next((summary["iou_by_category"][k][c]["n"] for k in keys if c in summary["iou_by_category"][k]), 0)
            vals = [f"{summary['iou_by_category'][k][c]['mean']:.3f}" if c in summary["iou_by_category"][k] else "-"
                    for k in keys]
            md.append(f"| {c} | {n} | " + " | ".join(vals) + " |")
    t = summary["timing_ms"]
    md += ["", "Timing on this machine (ms): image encoder "
           + ", ".join(f"{v}: mean {s['mean']}" for v, s in t["image_encoder"].items() if s)
           + (f"; prompt decoder: mean {t['prompt_decoder']['mean']}" if t["prompt_decoder"] else "")]
    (args.out / "summary.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
