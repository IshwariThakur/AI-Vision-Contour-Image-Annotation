"""Two image sets of similar difficulty for the manual-vs-assisted study.

Each mode gets DIFFERENT images (no memory effect), but the sets should be
equally hard. The script:
- takes images of one experimental split (default: test) from the manifest;
- keeps images with --min-objects to --max-objects reference objects, so no
  single image dominates the time;
- never puts frames of the same video into both sets (consecutive frames look
  almost the same), and takes at most --per-video images per video;
- can exclude every video already in the app database (e.g. the practice
  project), so practice images are not seen again in the measured tasks;
- searches --trials random assignments and keeps the one whose sets are most
  alike in object count, category mix and object size.

Outputs in --out: set_A.txt and set_B.txt (file names, shuffled order, ready
for import_coco --files) and study_sets.json (statistics of both sets).

    python -m scripts.study_sets --coco $DS/instances_train_trashcan.json $DS/instances_val_trashcan.json \\
        --manifest reports/splits/split_manifest.csv --exclude-videos-from-db data/annotator.db \\
        --per-set 15 --out reports/study_sets
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sqlite3
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.coco_utils import load, read_manifest  # noqa: E402


def set_stats(images: list[dict]) -> dict:
    cats = Counter(c for im in images for c in im["cats"])
    areas = sorted(a for im in images for a in im["areas"])
    return {
        "images": len(images), "videos": len({im["video"] for im in images}),
        "objects": sum(len(im["cats"]) for im in images),
        "categories": dict(sorted(cats.items())),
        "median_object_area_px": areas[len(areas) // 2] if areas else None,
        "small_objects_lt_32x32": sum(a < 32 * 32 for a in areas),
    }


def score(a: dict, b: dict) -> float:
    """0 = identical. Object count, category mix, small-object count and size."""
    s = abs(a["objects"] - b["objects"]) * 2.0
    for c in set(a["categories"]) | set(b["categories"]):
        s += abs(a["categories"].get(c, 0) - b["categories"].get(c, 0))
    s += abs(a["small_objects_lt_32x32"] - b["small_objects_lt_32x32"])
    if a["median_object_area_px"] and b["median_object_area_px"]:
        s += 4.0 * abs(math.log(a["median_object_area_px"] / b["median_object_area_px"]))
    return s


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--coco", type=Path, nargs="+", required=True, help="COCO JSON file(s), e.g. train and val")
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--split", default="test", choices=["train", "val", "test"])
    ap.add_argument("--per-set", type=int, default=15)
    ap.add_argument("--per-video", type=int, default=2)
    ap.add_argument("--min-objects", type=int, default=1)
    ap.add_argument("--max-objects", type=int, default=4)
    ap.add_argument("--exclude-videos-from-db", type=Path, default=None,
                    help="app database; videos of all images already in it are excluded")
    ap.add_argument("--trials", type=int, default=3000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=Path("reports/study_sets"))
    args = ap.parse_args()

    manifest = read_manifest(args.manifest)
    excluded = set()
    if args.exclude_videos_from_db:
        con = sqlite3.connect(args.exclude_videos_from_db)
        excluded = {r[0] for r in con.execute("SELECT DISTINCT video_id FROM images WHERE video_id IS NOT NULL")}

    pool, n_seen, filtered = [], 0, Counter()
    for path in args.coco:
        coco = load(path)
        cat_name = {c["id"]: c["name"] for c in coco["categories"]}
        anns = defaultdict(list)
        for a in coco["annotations"]:
            anns[a["image_id"]].append(a)
        for im in coco["images"]:
            m = manifest.get(im["file_name"])
            if not m or m["exp_split"] != args.split:
                continue
            n_seen += 1
            objs = anns.get(im["id"], [])
            if m["video_id"] in excluded:
                filtered["video already in the app (practice)"] += 1
                continue
            if not args.min_objects <= len(objs) <= args.max_objects:
                filtered[f"not {args.min_objects}-{args.max_objects} objects"] += 1
                continue
            pool.append({"file_name": im["file_name"], "video": m["video_id"],
                         "cats": [cat_name[a["category_id"]] for a in objs],
                         "areas": [float(a.get("area") or a["bbox"][2] * a["bbox"][3]) for a in objs]})

    by_video = defaultdict(list)
    for im in sorted(pool, key=lambda x: x["file_name"]):
        by_video[im["video"]].append(im)
    videos = sorted(by_video)
    need = 2 * args.per_set
    capacity = sum(min(len(v), args.per_video) for v in by_video.values())
    if capacity < need:
        raise SystemExit(f"only {capacity} usable images (from {len(videos)} videos) for {need} needed: "
                         f"lower --per-set, raise --per-video or --max-objects")

    rng = random.Random(args.seed)
    best = None
    for _ in range(args.trials):
        order = videos[:]
        rng.shuffle(order)
        sets, turn = ([], []), 0
        for v in order:
            target = sets[turn]
            if len(target) >= args.per_set:
                turn = 1 - turn
                target = sets[turn]
                if len(target) >= args.per_set:
                    break
            take = rng.sample(by_video[v], min(len(by_video[v]), args.per_video))
            target.extend(take[: args.per_set - len(target)])
            turn = 1 - turn
        if len(sets[0]) < args.per_set or len(sets[1]) < args.per_set:
            continue
        sa, sb = set_stats(sets[0]), set_stats(sets[1])
        sc = score(sa, sb)
        if best is None or sc < best[0]:
            best = (sc, [im for im in sets[0]], [im for im in sets[1]], sa, sb)
    if best is None:
        raise SystemExit("no valid assignment found; lower --per-set")

    sc, A, B, sa, sb = best
    assert not ({im["video"] for im in A} & {im["video"] for im in B})
    rng.shuffle(A)
    rng.shuffle(B)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "set_A.txt").write_text("\n".join(im["file_name"] for im in A) + "\n")
    (args.out / "set_B.txt").write_text("\n".join(im["file_name"] for im in B) + "\n")
    report = {"split": args.split, "seed": args.seed, "trials": args.trials, "per_set": args.per_set,
              "per_video": args.per_video, "objects_per_image": [args.min_objects, args.max_objects],
              "images_in_split": n_seen, "filtered_out": dict(filtered), "excluded_videos": sorted(excluded),
              "candidate_images": len(pool), "candidate_videos": len(videos), "difference_score": round(sc, 3),
              "shared_videos": 0, "set_A": sa, "set_B": sb}
    (args.out / "study_sets.json").write_text(json.dumps(report, indent=1))
    print(f"candidates: {len(pool)} images from {len(videos)} videos (excluded videos: {len(excluded)})")
    for name, s in (("A", sa), ("B", sb)):
        print(f"set {name}: {s['images']} images, {s['videos']} videos, {s['objects']} objects, "
              f"median object area {s['median_object_area_px'] or 0:.0f} px, small {s['small_objects_lt_32x32']}")
        print("   ", ", ".join(f"{k} {v}" for k, v in s["categories"].items()))
    print(f"difference score {sc:.2f} (0 = identical)  -> {args.out}")


if __name__ == "__main__":
    main()
