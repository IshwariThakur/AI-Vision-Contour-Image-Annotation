"""Import images and label names from any COCO-format dataset (e.g. TrashCan) into a project.

Reference annotations are NOT copied into the project: labelling happens in the
app, and the original JSON stays untouched as the reference for evaluation.
Every imported image keeps its origin (dataset, original image id, file name,
official split, video id) and, with --manifest, its experimental split.
Classes keep their original category id. Skipped and missing files are
written to an import report.

    python -m scripts.import_coco --coco .../instances_val_trashcan.json --images .../val \
        --official-split val --manifest reports/splits/split_manifest.csv --only-split test \
        --project-name "TrashCan test" --limit 100
"""
import argparse
import json
import random
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app import db  # noqa: E402
from app.main import add_class, store_image  # noqa: E402
from scripts.coco_utils import DEFAULT_VIDEO_REGEX, read_manifest, video_id  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--coco", required=True, type=Path)
    ap.add_argument("--images", required=True, type=Path, help="folder with the images of this JSON file")
    group = ap.add_mutually_exclusive_group(required=True)
    group.add_argument("--project-name")
    group.add_argument("--project-id", type=int)
    ap.add_argument("--dataset-name", default=None,
                    help="name stored as the images' source dataset (default: the JSON's info.description, "
                         "else the JSON file name)")
    ap.add_argument("--official-split", default=None, help="official split of this file, e.g. train or val")
    ap.add_argument("--manifest", type=Path, default=None, help="split_manifest.csv from make_splits")
    ap.add_argument("--only-split", choices=["train", "val", "test"], default=None,
                    help="import only images assigned to this experimental split (needs --manifest)")
    ap.add_argument("--files", type=Path, default=None,
                    help="text file with one file name per line (e.g. set_A.txt from study_sets); only these "
                         "images are imported (in list order within this JSON file). Names that belong to another JSON "
                         "file are ignored")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--video-regex", default=DEFAULT_VIDEO_REGEX,
                    help="pattern that finds a video id in file names of video-derived datasets (default fits "
                         "TrashCan 'vid_000123_...'); file names without a match simply get no video id; "
                         "pass '' to switch it off")
    ap.add_argument("--report", type=Path, default=None, help="where to write the import report JSON")
    args = ap.parse_args()
    if args.only_split and not args.manifest:
        ap.error("--only-split needs --manifest")

    coco = json.loads(args.coco.read_text())
    if not args.dataset_name:
        args.dataset_name = (coco.get("info") or {}).get("description") or args.coco.stem
    manifest = read_manifest(args.manifest) if args.manifest else {}
    images = coco["images"]
    not_in_manifest = []
    if args.manifest:
        not_in_manifest = [im["file_name"] for im in images if im["file_name"] not in manifest]
    if args.only_split:
        images = [im for im in images if manifest.get(im["file_name"], {}).get("exp_split") == args.only_split]
    listed = None
    if args.files:
        listed = [ln.strip() for ln in args.files.read_text().splitlines() if ln.strip()]
        rank = {name: i for i, name in enumerate(listed)}
        images = sorted((im for im in images if im["file_name"] in rank), key=lambda im: rank[im["file_name"]])
    if args.limit:
        images = sorted(images, key=lambda im: im["file_name"])
        random.Random(args.seed).shuffle(images)
        images = images[: args.limit]

    db.init_db()
    report = {"created": datetime.now(timezone.utc).isoformat(), "coco": str(args.coco),
              "dataset_name": args.dataset_name,
              "images_dir": str(args.images), "manifest": str(args.manifest) if args.manifest else None,
              "only_split": args.only_split, "limit": args.limit, "seed": args.seed,
              "files": str(args.files) if args.files else None,
              "listed_in_files": len(listed) if listed is not None else None,
              "listed_found_in_this_json": len(images) if listed is not None else None,
              "added": 0, "duplicates": [], "missing_files": [], "unreadable": [], "not_in_manifest": not_in_manifest}
    with db.session() as conn:
        if args.project_name:
            pid = conn.execute("INSERT INTO projects (name) VALUES (?)", (args.project_name,)).lastrowid
        else:
            pid = args.project_id
        known = {r["name"].lower() for r in conn.execute("SELECT name FROM classes WHERE project_id = ?", (pid,))}
        mapping = {}
        for cat in sorted(coco["categories"], key=lambda c: c["id"]):
            if " ".join(cat["name"].split()).lower() not in known:     # labels are unique ignoring case
                add_class(conn, pid, cat["name"], source_category_id=cat["id"])
                known.add(" ".join(cat["name"].split()).lower())
            mapping[cat["id"]] = cat["name"]
        report["project_id"] = pid
        report["category_mapping"] = mapping

        for im in images:
            path = args.images / im["file_name"]
            if not path.exists():
                path = args.images / Path(im["file_name"]).name
            if not path.exists():
                report["missing_files"].append(im["file_name"])
                continue
            m = manifest.get(im["file_name"], {})
            try:
                res = store_image(
                    conn, pid, Path(im["file_name"]).name, path.read_bytes(),
                    split=m.get("exp_split"), source_dataset=args.dataset_name, source_image_id=im["id"],
                    source_filename=im["file_name"], official_split=m.get("official_split") or args.official_split,
                    video_id=m.get("video_id") or video_id(im["file_name"], args.video_regex))
            except ValueError as e:
                report["unreadable"].append(f"{im['file_name']}: {e}")
                continue
            if res is None:
                report["duplicates"].append(im["file_name"])
            else:
                report["added"] += 1

    out = args.report or Path(f"import_report_project{pid}.json")
    out.write_text(json.dumps(report, indent=1))
    print(f"project {pid}: added {report['added']}, duplicates {len(report['duplicates'])}, "
          f"missing files {len(report['missing_files'])}, unreadable {len(report['unreadable'])}, "
          f"not in manifest {len(not_in_manifest)}  -> report {out}")


if __name__ == "__main__":
    main()
