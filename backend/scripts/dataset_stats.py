"""Dataset statistics computed directly from the COCO JSON files.

Use these numbers in the report (not the counts printed in a dataset README).

    python -m scripts.dataset_stats \
        --coco train=.../instances_train_trashcan.json val=.../instances_val_trashcan.json \
        --out reports/dataset
"""
import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.coco_utils import DEFAULT_VIDEO_REGEX, load, parse_named, video_id  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--coco", nargs="+", required=True, help="split=path.json pairs")
    ap.add_argument("--video-regex", default=DEFAULT_VIDEO_REGEX)
    ap.add_argument("--out", type=Path, default=Path("reports/dataset"))
    args = ap.parse_args()

    files = parse_named(args.coco)
    data = {s: load(p) for s, p in files.items()}
    splits = list(data)

    cat_names = {}
    for d in data.values():
        for c in d["categories"]:
            if cat_names.setdefault(c["id"], c["name"]) != c["name"]:
                raise SystemExit(f"category id {c['id']} has different names across files")

    per_cat = {s: Counter() for s in splits}
    per_cat_images = {s: defaultdict(set) for s in splits}
    videos = {s: set() for s in splits}
    no_video = Counter()
    empty_images = Counter()
    seg_kinds = Counter()
    for s, d in data.items():
        annotated = set()
        for a in d["annotations"]:
            per_cat[s][a["category_id"]] += 1
            per_cat_images[s][a["category_id"]].add(a["image_id"])
            annotated.add(a["image_id"])
            seg = a.get("segmentation")
            seg_kinds["polygon" if isinstance(seg, list) and seg else
                      "rle" if isinstance(seg, dict) else "none"] += 1
        for im in d["images"]:
            v = video_id(im["file_name"], args.video_regex)
            if v:
                videos[s].add(v)
            else:
                no_video[s] += 1
            if im["id"] not in annotated:
                empty_images[s] += 1

    summary = {
        "files": {s: str(p) for s, p in files.items()},
        "images": {s: len(d["images"]) for s, d in data.items()},
        "annotations": {s: len(d["annotations"]) for s, d in data.items()},
        "images_without_annotations": dict(empty_images),
        "categories": len(cat_names),
        "segmentation_formats": dict(seg_kinds),
        "video_ids": {s: len(v) for s, v in videos.items()},
        "images_without_video_id": dict(no_video),
    }
    summary["total_images"] = sum(summary["images"].values())
    summary["total_annotations"] = sum(summary["annotations"].values())
    if len(splits) >= 2:
        shared = set.intersection(*videos.values())
        summary["video_ids_shared_by_all_splits"] = len(shared)
        summary["shared_video_examples"] = sorted(shared)[:10]
    rows = []
    for cid in sorted(cat_names):
        row = {"id": cid, "name": cat_names[cid]}
        for s in splits:
            row[f"{s}_objects"] = per_cat[s][cid]
            row[f"{s}_images"] = len(per_cat_images[s][cid])
        row["total_objects"] = sum(per_cat[s][cid] for s in splits)
        rows.append(row)
    summary["per_category"] = rows

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "dataset_stats.json").write_text(json.dumps(summary, indent=2))
    lines = ["# Dataset statistics (computed from the JSON files)", ""]
    lines += [f"| | {' | '.join(splits)} | total |", "|---|" + "---|" * (len(splits) + 1)]
    for key in ("images", "annotations"):
        vals = [summary[key][s] for s in splits]
        lines.append(f"| {key} | {' | '.join(map(str, vals))} | {sum(vals)} |")
    lines.append(f"| video IDs | {' | '.join(str(summary['video_ids'][s]) for s in splits)} | |")
    if "video_ids_shared_by_all_splits" in summary:
        lines.append(f"\nVideo IDs present in all splits: **{summary['video_ids_shared_by_all_splits']}**")
    lines += ["", "| id | category | " + " | ".join(f"{s} objects | {s} images" for s in splits) + " | total objects |",
              "|---|---|" + "---|---|" * len(splits) + "---|"]
    for r in rows:
        cells = " | ".join(f"{r[f'{s}_objects']} | {r[f'{s}_images']}" for s in splits)
        lines.append(f"| {r['id']} | {r['name']} | {cells} | {r['total_objects']} |")
    (args.out / "dataset_stats.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
