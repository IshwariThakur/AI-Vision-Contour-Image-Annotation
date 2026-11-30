"""Experimental train/val/test split grouped by source video.

The official TrashCan splits put frames of the same ROV video in both train and
val, so validation frames can be near-copies of training frames. This script
pools the official splits and keeps every video entirely inside ONE
experimental split. Original files are never modified.

How the split is chosen
- Many random video-level splits are generated (--search-seeds). In each, videos
  are visited in random order and given to the split furthest below its target
  number of images.
- Each candidate is scored: first, how many (split, category) pairs have no
  objects at all (only categories that occur in at least 3 videos can be in all
  three splits); second, how far each category's object share per split is from
  the target fractions; third, how far the image fractions are from the target.
- The best candidate is kept, and its seed and score are reported.

Duplicate check (--images-root)
- exact duplicates: identical file content (MD5) in different splits
- near-duplicates: 256-bit difference hash (16x16); the distribution of Hamming
  distances across splits is reported, and the closest pairs are saved side by
  side as JPEGs so they can be inspected by eye before drawing conclusions.

Output: split_manifest.csv (file_name, official_split, source_image_id,
video_id, exp_split) and split_report.json.

    python -m scripts.make_splits \
        --coco train=.../instances_train_trashcan.json val=.../instances_val_trashcan.json \
        --images-root .../instance_version --out reports/splits
"""
import argparse
import csv
import hashlib
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.coco_utils import DEFAULT_VIDEO_REGEX, load, parse_named, video_id  # noqa: E402

SPLITS = ("train", "val", "test")


# ---------------------------------------------------------------- split search

def assign(groups: dict, fractions: dict, rng: random.Random) -> dict:
    total = sum(g["n_images"] for g in groups.values())
    order = list(groups)
    rng.shuffle(order)
    count = {s: 0 for s in fractions}
    out = {}
    for g in order:
        # relative deficit: how far below its target each split is
        best = max(fractions, key=lambda s: ((fractions[s] * total - count[s]) / (fractions[s] * total), rng.random()))
        out[g] = best
        count[best] += groups[g]["n_images"]
    return out


def score(assignment: dict, groups: dict, fractions: dict, eligible: list) -> tuple:
    total = sum(g["n_images"] for g in groups.values())
    imgs = Counter()
    objs = {s: Counter() for s in fractions}
    for vid, s in assignment.items():
        imgs[s] += groups[vid]["n_images"]
        objs[s] += groups[vid]["cats"]
    missing = sum(1 for c in eligible for s in fractions if objs[s][c] == 0)
    cat_dev = 0.0
    for c in eligible:
        tot = sum(objs[s][c] for s in fractions)
        cat_dev += sum(abs(objs[s][c] / tot - fractions[s]) for s in fractions)
    cat_dev /= max(len(eligible), 1)
    img_dev = sum(abs(imgs[s] / total - fractions[s]) for s in fractions)
    return (missing, round(cat_dev + 2 * img_dev, 6))


# ---------------------------------------------------------------- duplicates

def dhash_bits(path: Path, size: int = 16):
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        return None
    small = cv2.resize(img, (size + 1, size), interpolation=cv2.INTER_AREA)
    return (small[:, 1:] > small[:, :-1]).flatten()


def md5(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


def side_by_side(a: Path, b: Path, label: str, out: Path):
    ia, ib = cv2.imread(str(a)), cv2.imread(str(b))
    if ia is None or ib is None:
        return
    h = 240
    ia = cv2.resize(ia, (int(ia.shape[1] * h / ia.shape[0]), h))
    ib = cv2.resize(ib, (int(ib.shape[1] * h / ib.shape[0]), h))
    canvas = np.hstack([ia, np.full((h, 6, 3), 255, np.uint8), ib])
    cv2.putText(canvas, label, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)
    cv2.imwrite(str(out), canvas)


def duplicate_check(rows: list, images_root: Path, out_dir: Path, n_examples: int) -> dict:
    paths, keep = [], []
    for r in rows:
        p = images_root / r["official_split"] / r["file_name"]
        if p.exists():
            paths.append(p)
            keep.append(r)
    md5s = [md5(p) for p in paths]
    by_md5 = defaultdict(list)
    for r, h in zip(keep, md5s):
        by_md5[h].append(r)
    exact_cross = [[x["file_name"] + f" ({x['exp_split']})" for x in g] for g in by_md5.values()
                   if len({x["exp_split"] for x in g}) > 1]
    exact_any = [[x["file_name"] for x in g] for g in by_md5.values() if len(g) > 1]

    bits, ok_rows, ok_paths = [], [], []
    for r, p in zip(keep, paths):
        b = dhash_bits(p)
        if b is not None:
            bits.append(b)
            ok_rows.append(r)
            ok_paths.append(p)
    B = np.asarray(bits, np.float32)
    split = np.array([r["exp_split"] for r in ok_rows])
    nbits = B.shape[1]
    hist = Counter()
    closest = []  # (distance, i, j)
    for i0 in range(0, len(B), 512):
        chunk = B[i0:i0 + 512]
        d = chunk @ (1 - B).T + (1 - chunk) @ B.T          # Hamming distances
        for k in range(len(chunk)):
            i = i0 + k
            row = d[k, i + 1:]
            cross = split[i + 1:] != split[i]
            dist = row[cross].astype(int)
            hist.update(dist[dist <= 32].tolist())
            js = np.nonzero(cross)[0] + i + 1
            if len(js):
                m = int(np.argmin(row[cross]))
                closest.append((int(dist[m]), i, int(js[m])))
    closest.sort()
    ex_dir = out_dir / "near_duplicate_examples"
    ex_dir.mkdir(parents=True, exist_ok=True)
    for old in ex_dir.glob("*.jpg"):
        old.unlink()
    examples = []
    seen = set()
    for dist, i, j in closest:
        if len(examples) >= n_examples:
            break
        key = (min(i, j), max(i, j))
        if key in seen:
            continue
        seen.add(key)
        a, b = ok_rows[i], ok_rows[j]
        name = f"{len(examples):02d}_d{dist}_{a['exp_split']}-{b['exp_split']}.jpg"
        side_by_side(ok_paths[i], ok_paths[j], f"hamming {dist}/{nbits}: {a['file_name']} | {b['file_name']}", ex_dir / name)
        examples.append({"distance": dist, "a": a["file_name"], "a_split": a["exp_split"],
                         "b": b["file_name"], "b_split": b["exp_split"], "image": name})
    cum = {t: sum(v for k, v in hist.items() if k <= t) for t in (0, 4, 8, 12, 16, 24, 32)}
    return {
        "images_checked": len(ok_rows),
        "exact_duplicate_groups_any_split": len(exact_any),
        "exact_duplicates_across_splits": exact_cross,
        "dhash_bits": nbits,
        "cross_split_pairs_with_hamming_at_most": cum,
        "closest_cross_split_pairs": examples,
        "note": "Distances are between perceptual hashes, not proof of duplication. "
                "Inspect the saved examples before reporting near-duplicates.",
    }


# ---------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--coco", nargs="+", required=True, help="split=path.json pairs (official splits)")
    ap.add_argument("--images-root", type=Path, default=None,
                    help="folder with one sub-folder per official split; enables the duplicate check")
    ap.add_argument("--fractions", nargs=3, type=float, default=[0.7, 0.15, 0.15], metavar=("TRAIN", "VAL", "TEST"))
    ap.add_argument("--seed", type=int, default=42, help="first seed of the search")
    ap.add_argument("--search-seeds", type=int, default=300, help="number of candidate splits to try")
    ap.add_argument("--video-regex", default=DEFAULT_VIDEO_REGEX)
    ap.add_argument("--examples", type=int, default=24, help="closest cross-split pairs to save as images")
    ap.add_argument("--out", type=Path, default=Path("reports/splits"))
    args = ap.parse_args()

    fractions = dict(zip(SPLITS, args.fractions))
    if abs(sum(fractions.values()) - 1) > 1e-6:
        raise SystemExit("fractions must sum to 1")

    files = parse_named(args.coco)
    data = {s: load(p) for s, p in files.items()}
    cat_names = {c["id"]: c["name"] for d in data.values() for c in d["categories"]}

    rows = []
    groups = defaultdict(lambda: {"n_images": 0, "cats": Counter(), "rows": []})
    seen_names = set()
    for official, d in data.items():
        cats_by_image = defaultdict(Counter)
        for a in d["annotations"]:
            cats_by_image[a["image_id"]][a["category_id"]] += 1
        for im in d["images"]:
            if im["file_name"] in seen_names:
                raise SystemExit(f"file name {im['file_name']} appears in more than one split file")
            seen_names.add(im["file_name"])
            vid = video_id(im["file_name"], args.video_regex) or f"novideo:{official}:{im['id']}"
            row = {"file_name": im["file_name"], "official_split": official,
                   "source_image_id": im["id"], "video_id": vid}
            rows.append(row)
            g = groups[vid]
            g["n_images"] += 1
            g["cats"] += cats_by_image[im["id"]]
            g["rows"].append(row)

    videos_per_cat = Counter(c for g in groups.values() for c in g["cats"])
    eligible = [c for c in cat_names if videos_per_cat[c] >= 3]
    too_rare = [cat_names[c] for c in cat_names if 0 < videos_per_cat[c] < 3]

    best = None
    for k in range(args.search_seeds):
        seed = args.seed + k
        cand = assign(groups, fractions, random.Random(seed))
        sc = score(cand, groups, fractions, eligible)
        if best is None or sc < best[0]:
            best = (sc, seed, cand)
    (missing_pairs, deviation), seed, assignment = best
    for vid, s in assignment.items():
        for r in groups[vid]["rows"]:
            r["exp_split"] = s

    cov = {s: Counter() for s in fractions}
    img_count, vid_count = Counter(), Counter(assignment.values())
    for vid, s in assignment.items():
        cov[s] += groups[vid]["cats"]
        img_count[s] += groups[vid]["n_images"]
    missing = {s: [cat_names[c] for c in cat_names if videos_per_cat[c] and cov[s][c] == 0] for s in fractions}

    report = {
        "chosen_seed": seed, "seeds_tried": args.search_seeds,
        "score": {"split_category_pairs_without_objects": missing_pairs, "deviation": deviation},
        "fractions_target": fractions,
        "images": dict(img_count),
        "fractions_actual": {s: round(img_count[s] / len(rows), 4) for s in fractions},
        "videos": dict(vid_count),
        "categories_missing": missing,
        "categories_in_fewer_than_3_videos": too_rare,
        "videos_per_category": {cat_names[c]: videos_per_cat[c] for c in sorted(cat_names)},
        "per_category_objects": {cat_names[c]: {s: cov[s][c] for s in fractions} for c in sorted(cat_names)},
    }
    args.out.mkdir(parents=True, exist_ok=True)
    if args.images_root:
        report["duplicates"] = duplicate_check(rows, args.images_root, args.out, args.examples)
    else:
        report["duplicates"] = "not checked (no --images-root)"

    with open(args.out / "split_manifest.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["file_name", "official_split", "source_image_id", "video_id", "exp_split"])
        w.writeheader()
        w.writerows(sorted(rows, key=lambda r: r["file_name"]))
    (args.out / "split_report.json").write_text(json.dumps(report, indent=2))

    print(f"chosen seed {seed} of {args.search_seeds}; split/category pairs without objects: {missing_pairs}")
    print(f"images per split: {dict(img_count)}  (actual fractions {report['fractions_actual']})")
    print(f"videos per split: {dict(vid_count)}")
    for s, m in missing.items():
        if m:
            print(f"WARNING: no objects of {m} in {s}")
    if too_rare:
        print(f"note: in fewer than 3 videos, cannot be in every split: {too_rare}")
    print("objects per category (train / val / test):")
    for c in sorted(cat_names):
        o = report["per_category_objects"][cat_names[c]]
        print(f"  {cat_names[c]:<24} {o['train']:>5} / {o['val']:>4} / {o['test']:>4}   videos: {videos_per_cat[c]}")
    if isinstance(report["duplicates"], dict):
        d = report["duplicates"]
        print(f"exact duplicate files across splits: {len(d['exact_duplicates_across_splits'])} "
              f"(groups of identical files anywhere: {d['exact_duplicate_groups_any_split']})")
        print(f"cross-split image pairs by hash distance (of {d['dhash_bits']} bits): {d['cross_split_pairs_with_hamming_at_most']}")
        print(f"closest pairs saved to {args.out / 'near_duplicate_examples'}")
    print(f"wrote {args.out / 'split_manifest.csv'}")


if __name__ == "__main__":
    main()
