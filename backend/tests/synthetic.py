"""Small TrashCan-like COCO dataset for tests: 480x270 frames named
vid_XXXXXX_frameYYYYYYY.jpg, official train/val splits that share videos,
polygon and RLE segmentations, a net-like object with a hole, and one exact
duplicate image across two videos."""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from app import masks as M

CATS = ["trash_bag", "trash_bottle", "trash_net", "rov", "animal_fish"]
W, H = 480, 270


def _frame(rng, shift):
    img = np.zeros((H, W, 3), np.uint8)
    img[:] = (110, 85, 25)  # BGR, blue-green cast
    img = cv2.add(img, rng.normal(0, 8, img.shape).clip(0, 255).astype(np.uint8))
    objs = []
    m = np.zeros((H, W), np.uint8)
    cv2.ellipse(m, (130 + shift, 140), (60, 35), 15, 0, 360, 1, -1)
    objs.append(("trash_bag", m.astype(bool), (170, 165, 150)))
    m = np.zeros((H, W), np.uint8)
    cv2.rectangle(m, (300 + shift, 60), (340 + shift, 150), 1, -1)
    objs.append(("trash_bottle", m.astype(bool), (60, 90, 40)))
    m = np.zeros((H, W), np.uint8)
    cv2.circle(m, (390 + shift // 2, 200), 45, 1, -1)
    cv2.circle(m, (390 + shift // 2, 200), 20, 0, -1)
    objs.append(("trash_net", m.astype(bool), (150, 200, 210)))
    for _, mask, color in objs:
        img[mask] = color
    return cv2.GaussianBlur(img, (3, 3), 0), objs


def make(root: Path, n_videos: int = 12, frames: int = 4, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    root.mkdir(parents=True, exist_ok=True)
    cats = [{"id": i + 1, "name": n, "supercategory": n.split("_")[0]} for i, n in enumerate(CATS)]
    cat_id = {c["name"]: c["id"] for c in cats}
    splits = {"train": {"images": [], "annotations": [], "categories": cats},
              "val": {"images": [], "annotations": [], "categories": cats}}
    img_id = ann_id = 0
    first_img = None
    for v in range(n_videos):
        for f in range(frames):
            # videos 0-7: frames 0-2 train, frame 3 val (overlap); videos 8-11: val only
            split = "val" if (v >= 8 or f == 3) else "train"
            img_id += 1
            name = f"vid_{v:06d}_frame{f * 17:07d}.jpg"
            img, objs = _frame(rng, shift=v * 3 + f)
            if v == 11 and f == 0 and first_img is not None:
                img = first_img  # exact duplicate of another video's frame
            if first_img is None:
                first_img = img.copy()
            (root / split).mkdir(exist_ok=True)
            cv2.imwrite(str(root / split / name), img)
            splits[split]["images"].append({"id": img_id, "file_name": name, "width": W, "height": H})
            for k, (cname, mask, _) in enumerate(objs):
                ann_id += 1
                if cname == "trash_net":
                    rle = M.encode(mask)
                    seg = {"size": rle["size"], "counts": rle["counts"]}
                else:
                    conv = M.mask_to_polygon(mask, simplify=0.5)
                    seg = [[v for p in conv.polygon for v in p]]
                splits[split]["annotations"].append({
                    "id": ann_id, "image_id": img_id, "category_id": cat_id[cname],
                    "bbox": M.bbox(mask), "area": M.area(mask), "segmentation": seg, "iscrowd": 0,
                })
    for split, data in splits.items():
        (root / f"instances_{split}_trashcan.json").write_text(json.dumps(data))
    return splits


if __name__ == "__main__":
    import sys
    make(Path(sys.argv[1]))
