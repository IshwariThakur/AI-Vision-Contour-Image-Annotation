"""AI Image Annotator API (general-purpose, user-defined labels)."""
from __future__ import annotations

import io
import json
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

import cv2
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response

from . import config, db, export, imageio
from . import masks as M
from .enhance import enhance_underwater
from .detector import DetectorUnavailable, detector, query_text
from .sam_service import ModelUnavailable, sam
from .schemas import (AnnotationsPut, ClassCreate, CoverChoice, Decision, DetectionDecision, DetectRequest, EventsPost,
                      MaskToPolygon, ProjectCreate, SamRequest, SplitPut, StatusPut, TagsPut, TrialCreate)
from .validation import GeometryError, validate


@asynccontextmanager
async def lifespan(_app):
    db.init_db()
    yield


app = FastAPI(title="AI Image Annotator", version="0.5.4", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------- helpers

def _get_project(conn, pid: int) -> dict:
    row = conn.execute("SELECT * FROM projects WHERE id = ?", (pid,)).fetchone()
    if not row:
        raise HTTPException(404, "project not found")
    return dict(row)


def _get_image(conn, iid: int) -> dict:
    row = conn.execute("SELECT * FROM images WHERE id = ?", (iid,)).fetchone()
    if not row:
        raise HTTPException(404, "image not found")
    return dict(row)


def _classes(conn, pid: int) -> list[dict]:
    rows = conn.execute(
        "SELECT id, name, color, position, source_category_id FROM classes WHERE project_id = ? ORDER BY position",
        (pid,)).fetchall()
    return [dict(r) for r in rows]


def _clean_label(conn, pid: int, name: str, except_id: int | None = None) -> str:
    """Labels are the user's own words: trimmed, non-empty, unique per project
    ignoring case (so 'Shoe' and 'shoe' cannot both exist)."""
    name = " ".join(name.split())
    if not name:
        raise HTTPException(422, "a label needs a name")
    clash = conn.execute("SELECT name FROM classes WHERE project_id = ? AND lower(name) = lower(?) AND id != ?",
                         (pid, name, except_id or -1)).fetchone()
    if clash:
        raise HTTPException(409, f"label '{clash[0]}' already exists in this project")
    return name


def add_class(conn, pid: int, name: str, source_category_id: int | None = None) -> dict:
    name = _clean_label(conn, pid, name)
    pos = conn.execute("SELECT COALESCE(MAX(position) + 1, 0) FROM classes WHERE project_id = ?", (pid,)).fetchone()[0]
    color = db.PALETTE[pos % len(db.PALETTE)]
    cur = conn.execute(
        "INSERT INTO classes (project_id, name, color, position, source_category_id) VALUES (?, ?, ?, ?, ?)",
        (pid, name, color, pos, source_category_id))
    return {"id": cur.lastrowid, "name": name, "color": color, "position": pos,
            "source_category_id": source_category_id}


def _trial_id(conn, trial_uid: str | None) -> int | None:
    if not trial_uid:
        return None
    row = conn.execute("SELECT id FROM trials WHERE uid = ?", (trial_uid,)).fetchone()
    return row[0] if row else None


def _assisted_trial_id(conn, trial_uid: str | None) -> int | None:
    """Trial id for a model request; refused in manual study trials, so the
    'no AI' condition is enforced by the server and not only hidden in the UI."""
    if not trial_uid:
        return None
    row = conn.execute("SELECT id, mode FROM trials WHERE uid = ?", (trial_uid,)).fetchone()
    if row and row["mode"] == "manual":
        raise HTTPException(403, "AI assistance is switched off in manual study trials")
    return row["id"] if row else None


def _with_display(a: dict) -> dict:
    """Masks get their outlines (outer rings + holes) for drawing in the browser."""
    if a["kind"] == "mask" and a["rle"]:
        a["contours"] = [{"points": c.points, "hole": c.hole} for c in M.contours(M.decode(a["rle"]))]
    a["suggestion_uid"] = a.pop("suggestion_uid_join", None)
    return a


def _annotations(conn, iid: int) -> list[dict]:
    rows = conn.execute("""
        SELECT a.*, s.uid AS suggestion_uid_join FROM annotations a
        LEFT JOIN suggestions s ON s.id = a.suggestion_id
        WHERE a.image_id = ? ORDER BY a.id""", (iid,)).fetchall()
    return [_with_display(db.annotation_to_dict(r)) for r in rows]


def _read_rgb(stored_name: str, variant: str):
    bgr = cv2.imread(str(config.IMAGES_DIR / stored_name), cv2.IMREAD_COLOR)
    if bgr is None:
        raise HTTPException(500, "could not decode image")
    if variant == "enhanced":
        bgr = enhance_underwater(bgr)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


# ---------------------------------------------------------------- projects

@app.get("/api/health")
def health():
    return {"ok": True, "version": app.version}


@app.get("/api/projects")
def list_projects():
    with db.session() as conn:
        rows = conn.execute("""
            SELECT p.id, p.name, p.created_at,
                   COUNT(i.id) AS n_images,
                   COALESCE(SUM(CASE WHEN i.status = 'done' THEN 1 ELSE 0 END), 0) AS n_done,
                   COALESCE(SUM(CASE WHEN i.status = 'in_progress' THEN 1 ELSE 0 END), 0) AS n_in_progress
            FROM projects p LEFT JOIN images i ON i.project_id = p.id
            GROUP BY p.id ORDER BY p.id DESC""").fetchall()
        out = []
        for r in rows:
            d = dict(r)
            # the card's contact sheet: the covers the user chose, otherwise up to four images (reviewed first)
            d["cover_ids"] = _chosen_covers(conn, d["id"]) or [x[0] for x in conn.execute(
                "SELECT id FROM images WHERE project_id = ? ORDER BY (status = 'done') DESC, id LIMIT 4", (d["id"],))]
            d["n_classes"] = conn.execute("SELECT COUNT(*) FROM classes WHERE project_id = ?", (d["id"],)).fetchone()[0]
            # last change: project created, an image added, or an object saved
            d["updated_at"] = conn.execute("""
                SELECT MAX(t) FROM (SELECT created_at AS t FROM projects WHERE id = ?
                                    UNION ALL SELECT MAX(created_at) FROM images WHERE project_id = ?
                                    UNION ALL SELECT MAX(a.updated_at) FROM annotations a
                                              JOIN images i ON i.id = a.image_id WHERE i.project_id = ?)""",
                (d["id"], d["id"], d["id"])).fetchone()[0]
            out.append(d)
        return out


@app.post("/api/projects", status_code=201)
def create_project(body: ProjectCreate):
    with db.session() as conn:
        pid = conn.execute("INSERT INTO projects (name) VALUES (?)", (body.name.strip(),)).lastrowid
        seen = set()
        for name in body.classes:
            key = " ".join(name.split()).lower()
            if key and key not in seen:
                seen.add(key)
                add_class(conn, pid, name)
        return {"id": pid, "name": body.name.strip(), "classes": _classes(conn, pid)}


@app.get("/api/projects/{pid}")
def get_project(pid: int):
    with db.session() as conn:
        p = _get_project(conn, pid)
        stats = conn.execute("""
            SELECT COUNT(*) AS n_images,
                   COALESCE(SUM(CASE WHEN status = 'done' THEN 1 ELSE 0 END), 0) AS n_done
            FROM images WHERE project_id = ?""", (pid,)).fetchone()
        n_ann = conn.execute("""
            SELECT COUNT(*) FROM annotations a JOIN images i ON i.id = a.image_id
            WHERE i.project_id = ?""", (pid,)).fetchone()[0]
        splits = dict(conn.execute("""
            SELECT COALESCE(split, 'unsplit'), COUNT(*) FROM images WHERE project_id = ?
            GROUP BY split""", (pid,)).fetchall())
        classes = _classes(conn, pid)
        used = dict(conn.execute("SELECT class_id, COUNT(*) FROM annotations a JOIN classes c ON c.id = a.class_id "
                                 "WHERE c.project_id = ? GROUP BY class_id", (pid,)).fetchall())
        tagged = dict(conn.execute("SELECT class_id, COUNT(*) FROM image_tags t JOIN classes c ON c.id = t.class_id "
                                   "WHERE c.project_id = ? GROUP BY class_id", (pid,)).fetchall())
        for c in classes:
            c["n_objects"], c["n_tags"] = used.get(c["id"], 0), tagged.get(c["id"], 0)
        return p | {"classes": classes, "n_images": stats["n_images"],
                    "n_done": stats["n_done"], "n_annotations": n_ann, "splits": splits,
                    "chosen_cover_ids": _chosen_covers(conn, pid)}


MAX_COVERS = 4


def _chosen_covers(conn, pid: int) -> list[int]:
    return [r[0] for r in conn.execute(
        "SELECT image_id FROM project_covers WHERE project_id = ? ORDER BY position", (pid,))]


@app.put("/api/projects/{pid}/covers")
def set_covers(pid: int, body: CoverChoice):
    """Choose up to four images shown on the project card; an empty list returns to automatic covers."""
    ids = list(dict.fromkeys(body.image_ids))
    if len(ids) > MAX_COVERS:
        raise HTTPException(422, f"choose at most {MAX_COVERS} cover images")
    with db.session() as conn:
        _get_project(conn, pid)
        if ids:
            found = {r[0] for r in conn.execute(
                f"SELECT id FROM images WHERE project_id = ? AND id IN ({','.join('?' * len(ids))})", (pid, *ids))}
            missing = [i for i in ids if i not in found]
            if missing:
                raise HTTPException(422, f"images {missing} are not in this project")
        conn.execute("DELETE FROM project_covers WHERE project_id = ?", (pid,))
        conn.executemany("INSERT INTO project_covers (project_id, image_id, position) VALUES (?, ?, ?)",
                         [(pid, iid, k) for k, iid in enumerate(ids)])
        return {"chosen_cover_ids": ids}


@app.delete("/api/projects/{pid}", status_code=204)
def delete_project(pid: int):
    with db.session() as conn:
        _get_project(conn, pid)
        files = [r["stored_name"] for r in conn.execute(
            "SELECT stored_name FROM images WHERE project_id = ?", (pid,))]
        conn.execute("DELETE FROM events WHERE image_id IN (SELECT id FROM images WHERE project_id = ?)", (pid,))
        conn.execute("DELETE FROM annotations WHERE image_id IN (SELECT id FROM images WHERE project_id = ?)", (pid,))
        conn.execute("DELETE FROM suggestions WHERE image_id IN (SELECT id FROM images WHERE project_id = ?)", (pid,))
        conn.execute("DELETE FROM events WHERE trial_id IN (SELECT id FROM trials WHERE project_id = ?)", (pid,))
        conn.execute("DELETE FROM projects WHERE id = ?", (pid,))
    for f in files:
        (config.IMAGES_DIR / f).unlink(missing_ok=True)
        for cached in (f"enh_{Path(f).stem}.png", f"thumb_{Path(f).stem}.jpg"):
            (config.CACHE_DIR / cached).unlink(missing_ok=True)
    return Response(status_code=204)


@app.post("/api/projects/{pid}/classes", status_code=201)
def create_class(pid: int, body: ClassCreate):
    with db.session() as conn:
        _get_project(conn, pid)
        return add_class(conn, pid, body.name)


def _get_class(conn, cid: int):
    c = conn.execute("SELECT * FROM classes WHERE id = ?", (cid,)).fetchone()
    if not c:
        raise HTTPException(404, "label not found")
    return c


@app.patch("/api/classes/{cid}")
def rename_class(cid: int, body: ClassCreate):
    """Rename a label. Objects keep pointing at the same label, so nothing is lost
    and reviewed images stay reviewed (only the name changes)."""
    with db.session() as conn:
        c = _get_class(conn, cid)
        name = _clean_label(conn, c["project_id"], body.name, except_id=cid)
        conn.execute("UPDATE classes SET name = ? WHERE id = ?", (name, cid))
        return dict(conn.execute("SELECT * FROM classes WHERE id = ?", (cid,)).fetchone())


@app.delete("/api/classes/{cid}")
def delete_class(cid: int, reassign_to: int | None = None):
    """Delete a label. A label that is used by objects or whole-image tags is
    protected: the request is refused with the counts unless `reassign_to` names
    another label of the same project, which then receives those objects and
    tags (an explicit merge, e.g. 'bottel' into 'bottle')."""
    with db.session() as conn:
        c = _get_class(conn, cid)
        n_ann = conn.execute("SELECT COUNT(*) FROM annotations WHERE class_id = ?", (cid,)).fetchone()[0]
        n_tags = conn.execute("SELECT COUNT(*) FROM image_tags WHERE class_id = ?", (cid,)).fetchone()[0]
        moved = {"reassigned_annotations": 0, "reassigned_image_tags": 0}
        if reassign_to is not None:
            target = conn.execute("SELECT * FROM classes WHERE id = ?", (reassign_to,)).fetchone()
            if not target or target["project_id"] != c["project_id"] or target["id"] == cid:
                raise HTTPException(422, "reassign_to must be another label of the same project")
            conn.execute("UPDATE annotations SET class_id = ? WHERE class_id = ?", (reassign_to, cid))
            conn.execute("INSERT OR IGNORE INTO image_tags (image_id, class_id) "
                         "SELECT image_id, ? FROM image_tags WHERE class_id = ?", (reassign_to, cid))
            conn.execute("DELETE FROM image_tags WHERE class_id = ?", (cid,))
            moved = {"reassigned_annotations": n_ann, "reassigned_image_tags": n_tags,
                     "reassigned_to": target["name"]}
        elif n_ann or n_tags:
            return JSONResponse(status_code=409, content={
                "detail": f"label '{c['name']}' is used by {n_ann} object(s) and {n_tags} image tag(s). "
                          f"It cannot be deleted without losing them: reassign them to another label first.",
                "annotations": n_ann, "image_tags": n_tags})
        conn.execute("DELETE FROM classes WHERE id = ?", (cid,))
        return {"deleted": c["name"], **moved}


# ---------------------------------------------------------------- images
@app.delete("/api/images/{iid}")
def delete_image(iid: int):
    """Remove a wrongly uploaded image with its objects, tags and model suggestions.
    An image opened during a study trial is kept: deleting it would also delete
    measured study data (its events)."""
    with db.session() as conn:
        im = _get_image(conn, iid)
        n_trial = conn.execute("SELECT COUNT(*) FROM events WHERE image_id = ? AND trial_id IS NOT NULL",
                               (iid,)).fetchone()[0]
        if n_trial:
            raise HTTPException(409, f"'{im['filename']}' was used in a study trial; deleting it would remove "
                                     f"{n_trial} measured study event(s), so it is kept")
        n_ann = conn.execute("SELECT COUNT(*) FROM annotations WHERE image_id = ?", (iid,)).fetchone()[0]
        conn.execute("DELETE FROM images WHERE id = ?", (iid,))   # objects, tags, suggestions, events cascade
    (config.IMAGES_DIR / im["stored_name"]).unlink(missing_ok=True)
    (config.CACHE_DIR / f"enh_{Path(im['stored_name']).stem}.png").unlink(missing_ok=True)
    (config.CACHE_DIR / f"thumb_{Path(im['stored_name']).stem}.jpg").unlink(missing_ok=True)
    return {"deleted": im["filename"], "objects_removed": n_ann}



def store_image(conn, pid: int, filename: str, data: bytes, **source) -> dict | None:
    """Validate, save to disk and register an image. Returns None for duplicates.
    `source` may hold split, source_dataset, source_image_id, source_filename,
    official_split and video_id (used by the dataset importer)."""
    suffix = Path(filename).suffix.lower()
    if suffix not in config.ALLOWED_SUFFIXES:
        raise ValueError(f"unsupported file type: {filename} (use {', '.join(sorted(config.ALLOWED_SUFFIXES))})")
    if conn.execute("SELECT 1 FROM images WHERE project_id = ? AND filename = ?", (pid, filename)).fetchone():
        return None
    norm = imageio.normalize(filename, data, suffix)
    width, height = norm.width, norm.height
    stored = f"{pid}_{uuid.uuid4().hex}{norm.suffix}"
    (config.IMAGES_DIR / stored).write_bytes(norm.data)
    cols = ["split", "source_dataset", "source_image_id", "source_filename", "official_split", "video_id"]
    vals = [source.get(c) for c in cols]
    cur = conn.execute(
        f"INSERT INTO images (project_id, filename, stored_name, width, height, {', '.join(cols)}) "
        f"VALUES (?, ?, ?, ?, ?, {', '.join('?' * len(cols))})",
        (pid, filename, stored, width, height, *vals))
    return {"id": cur.lastrowid, "filename": filename, "width": width, "height": height, "notes": norm.notes}


@app.post("/api/projects/{pid}/images", status_code=201)
async def upload_images(pid: int, files: list[UploadFile] = File(...)):
    added, skipped, errors = [], [], []
    with db.session() as conn:
        _get_project(conn, pid)
        for f in files:
            name = Path(f.filename or "image").name
            try:
                res = store_image(conn, pid, name, await f.read())
            except ValueError as e:
                errors.append(str(e))
                continue
            (added if res else skipped).append(res or name)
    return {"added": added, "skipped_duplicates": skipped, "errors": errors}


@app.get("/api/projects/{pid}/images")
def list_images(pid: int):
    with db.session() as conn:
        _get_project(conn, pid)
        rows = conn.execute("""
            SELECT i.id, i.filename, i.width, i.height, i.status, i.split, i.video_id,
                   i.empty_confirmed, COUNT(a.id) AS n_annotations
            FROM images i LEFT JOIN annotations a ON a.image_id = i.id
            WHERE i.project_id = ? GROUP BY i.id ORDER BY i.id""", (pid,)).fetchall()
        return [dict(r) for r in rows]


@app.get("/api/images/{iid}")
def get_image(iid: int):
    with db.session() as conn:
        im = _get_image(conn, iid)
        nav = lambda op, order: conn.execute(  # noqa: E731
            f"SELECT id FROM images WHERE project_id = ? AND id {op} ? ORDER BY id {order} LIMIT 1",
            (im["project_id"], iid)).fetchone()
        prev_id, next_id = nav("<", "DESC"), nav(">", "ASC")
        position = conn.execute("SELECT COUNT(*) FROM images WHERE project_id = ? AND id <= ?",
                                (im["project_id"], iid)).fetchone()[0]
        total = conn.execute("SELECT COUNT(*) FROM images WHERE project_id = ?", (im["project_id"],)).fetchone()[0]
        tags = [r[0] for r in conn.execute("SELECT class_id FROM image_tags WHERE image_id = ?", (iid,))]
        im.pop("stored_name")
        return im | {"prev_id": prev_id[0] if prev_id else None,
                     "next_id": next_id[0] if next_id else None,
                     "tags": tags, "empty_confirmed": bool(im["empty_confirmed"]),
                     "position": position, "total": total}


@app.get("/api/images/{iid}/file")
def image_file(iid: int, enhanced: bool = False):
    with db.session() as conn:
        im = _get_image(conn, iid)
    src = config.IMAGES_DIR / im["stored_name"]
    if not enhanced:
        return FileResponse(src)
    cached = config.CACHE_DIR / f"enh_{Path(im['stored_name']).stem}.png"
    if not cached.exists():
        bgr = cv2.imread(str(src), cv2.IMREAD_COLOR)
        if bgr is None:
            raise HTTPException(500, "could not decode image")
        cv2.imwrite(str(cached), enhance_underwater(bgr))
    return FileResponse(cached, media_type="image/png")


THUMB_SIDE = 360


@app.get("/api/images/{iid}/thumb")
def image_thumb(iid: int):
    """Small JPEG for image grids (cached). The editor always uses the full image."""
    with db.session() as conn:
        im = _get_image(conn, iid)
    cached = config.CACHE_DIR / f"thumb_{Path(im['stored_name']).stem}.jpg"
    if not cached.exists():
        bgr = cv2.imread(str(config.IMAGES_DIR / im["stored_name"]), cv2.IMREAD_COLOR)
        if bgr is None:
            raise HTTPException(500, "could not decode image")
        h, w = bgr.shape[:2]
        f = THUMB_SIDE / max(h, w)
        if f < 1:
            bgr = cv2.resize(bgr, (max(1, round(w * f)), max(1, round(h * f))), interpolation=cv2.INTER_AREA)
        cv2.imwrite(str(cached), bgr, [cv2.IMWRITE_JPEG_QUALITY, 82])
    return FileResponse(cached, media_type="image/jpeg", headers={"Cache-Control": "max-age=86400"})


@app.put("/api/images/{iid}/status")
def set_status(iid: int, body: StatusPut):
    with db.session() as conn:
        _get_image(conn, iid)
        n = conn.execute("SELECT COUNT(*) FROM annotations WHERE image_id = ?", (iid,)).fetchone()[0]
        if body.status == "done" and n == 0 and not body.empty_confirmed:
            raise HTTPException(409, "This image has no objects. Confirm that none of the project classes is "
                                     "present (empty_confirmed) before marking it done.")
        empty = int(body.status == "done" and n == 0)
        conn.execute("""UPDATE images SET status = ?, empty_confirmed = ?,
                        reviewed_at = CASE WHEN ? = 'done' THEN datetime('now') ELSE NULL END
                        WHERE id = ?""", (body.status, empty, body.status, iid))
    return {"id": iid, "status": body.status, "empty_confirmed": bool(empty)}


@app.put("/api/images/{iid}/split")
def set_split(iid: int, body: SplitPut):
    with db.session() as conn:
        _get_image(conn, iid)
        conn.execute("UPDATE images SET split = ? WHERE id = ?", (body.split, iid))
    return {"id": iid, "split": body.split}


@app.put("/api/images/{iid}/tags")
def set_tags(iid: int, body: TagsPut):
    with db.session() as conn:
        im = _get_image(conn, iid)
        valid = {c["id"] for c in _classes(conn, im["project_id"])}
        bad = set(body.class_ids) - valid
        if bad:
            raise HTTPException(422, f"classes {sorted(bad)} are not part of this project")
        before = sorted(r[0] for r in conn.execute("SELECT class_id FROM image_tags WHERE image_id = ?", (iid,)))
        after = sorted(set(body.class_ids))
        conn.execute("DELETE FROM image_tags WHERE image_id = ?", (iid,))
        conn.executemany("INSERT INTO image_tags (image_id, class_id) VALUES (?, ?)", [(iid, c) for c in after])
        if after != before and im["status"] == "done":
            _reopen_if_changed(conn, im)
        status = conn.execute("SELECT status FROM images WHERE id = ?", (iid,)).fetchone()[0]
    return {"id": iid, "tags": after, "status": status}


# ---------------------------------------------------------------- annotations

@app.get("/api/images/{iid}/annotations")
def get_annotations(iid: int):
    with db.session() as conn:
        _get_image(conn, iid)
        return _annotations(conn, iid)


@app.put("/api/images/{iid}/annotations")
def put_annotations(iid: int, body: AnnotationsPut):
    """Sync the full annotation set of one image by stable uid: update known
    objects, insert new ones, delete the rest. All-or-nothing: one invalid
    object rejects the whole save, so the client keeps its unsaved state."""
    with db.session() as conn:
        im = _get_image(conn, iid)
        before = _geometry_snapshot(conn, iid)
        class_ids = {c["id"] for c in _classes(conn, im["project_id"])}
        existing = {r["uid"]: r["image_id"] for r in conn.execute(
            "SELECT uid, image_id FROM annotations WHERE uid IN (%s)" % ",".join("?" * len(body.annotations)),
            [a.uid for a in body.annotations])} if body.annotations else {}
        uids = [a.uid for a in body.annotations]
        if len(set(uids)) != len(uids):
            raise HTTPException(422, "duplicate annotation uid in request")
        keep = set()
        for i, a in enumerate(body.annotations):
            try:
                row = validate(a, im["width"], im["height"], class_ids)
            except GeometryError as e:
                raise HTTPException(422, f"object {i + 1} ({a.kind}): {e}")
            if a.uid in existing and existing[a.uid] != iid:
                raise HTTPException(409, f"annotation uid {a.uid} belongs to another image")
            sugg_id = None
            if a.suggestion_uid:
                s = conn.execute("SELECT id, image_id FROM suggestions WHERE uid = ?", (a.suggestion_uid,)).fetchone()
                if not s or s["image_id"] != iid:
                    raise HTTPException(422, f"object {i + 1}: unknown suggestion {a.suggestion_uid}")
                sugg_id = s["id"]
            if a.origin == "sam" and sugg_id is None:
                raise HTTPException(422, f"object {i + 1}: a SAM object must reference its suggestion")
            vals = dict(class_id=a.class_id, kind=a.kind, x=row["x"], y=row["y"], w=row["w"], h=row["h"],
                        polygon=row["polygon"], rle=row["rle"], area=row["area"], origin=a.origin,
                        suggestion_id=sugg_id, edited=int(a.edited),
                        derived_from=json.dumps(a.derived_from) if a.derived_from else None)
            if a.uid in existing:
                sets = ", ".join(f"{k} = ?" for k in vals)
                conn.execute(f"UPDATE annotations SET {sets}, updated_at = datetime('now') WHERE uid = ?",
                             (*vals.values(), a.uid))
            else:
                cols = ", ".join(vals)
                conn.execute(f"INSERT INTO annotations (uid, image_id, {cols}) VALUES (?, ?, {', '.join('?' * len(vals))})",
                             (a.uid, iid, *vals.values()))
            keep.add(a.uid)
        stale = [r[0] for r in conn.execute("SELECT uid FROM annotations WHERE image_id = ?", (iid,))
                 if r[0] not in keep]
        conn.executemany("DELETE FROM annotations WHERE uid = ?", [(u,) for u in stale])
        if _geometry_snapshot(conn, iid) != before:
            _reopen_if_changed(conn, im)
        return _annotations(conn, iid)


def _geometry_snapshot(conn, iid: int) -> dict:
    """What a reviewer has checked: every object's class and shape."""
    return {r["uid"]: (r["class_id"], r["kind"], r["x"], r["y"], r["w"], r["h"], r["polygon"], r["rle"])
            for r in conn.execute("SELECT uid, class_id, kind, x, y, w, h, polygon, rle FROM annotations "
                                  "WHERE image_id = ?", (iid,))}


def _reopen_if_changed(conn, im) -> None:
    """Saved labels changed. A finished image goes back to 'in_progress' and
    loses its review time and 'confirmed empty' flag, so it is neither exported
    as reviewed nor as 'nothing present' until someone presses Done again."""
    if im["status"] in ("new", "done"):
        conn.execute("UPDATE images SET status = 'in_progress', empty_confirmed = 0, reviewed_at = NULL "
                     "WHERE id = ?", (im["id"],))


# ---------------------------------------------------------------- model (SAM)

@app.get("/api/model")
def model_status():
    return sam.status()


@app.post("/api/model/load")
def model_load():
    try:
        sam.load()
    except ModelUnavailable as e:
        raise HTTPException(503, str(e))
    return sam.status()


@app.post("/api/images/{iid}/sam")
def sam_predict(iid: int, body: SamRequest):
    with db.session() as conn:
        im = _get_image(conn, iid)
        trial_id = _assisted_trial_id(conn, body.trial_uid)
        if body.detection_uid:
            det = conn.execute("SELECT image_id, status FROM detections WHERE uid = ?", (body.detection_uid,)).fetchone()
            if not det or det["image_id"] != iid:
                raise HTTPException(422, "unknown detection for this image")
            if det["status"] not in ("pending", "outlined"):
                raise HTTPException(409, f"detection already {det['status']}")
        parent = None
        if body.parent_uid:
            parent = conn.execute("SELECT id, image_id FROM suggestions WHERE uid = ?", (body.parent_uid,)).fetchone()
            if not parent or parent["image_id"] != iid:
                raise HTTPException(422, "unknown parent suggestion")
    W, H = im["width"], im["height"]
    if not body.points and not body.box:
        raise HTTPException(422, "give at least one point or a box")
    if len(body.points) != len(body.labels):
        raise HTTPException(422, "points and labels must have the same length")
    for x, y in body.points:
        if not M.is_finite(x, y) or not (0 <= x <= W and 0 <= y <= H):
            raise HTTPException(422, "points must lie inside the image")
    if body.box:
        x0, y0, x1, y1 = body.box
        if not M.is_finite(*body.box) or not (0 <= x0 < x1 <= W and 0 <= y0 < y1 <= H):
            raise HTTPException(422, "box must be [x0, y0, x1, y1] inside the image")

    try:
        out = sam.predict((iid, body.variant), lambda: _read_rgb(im["stored_name"], body.variant),
                          body.points, body.labels, body.box, body.parent_uid)
    except ModelUnavailable as e:
        raise HTTPException(503, str(e))

    mask = out["mask"]
    rle = M.encode(mask)
    bb = M.bbox(mask)
    uid = "s" + uuid.uuid4().hex
    model_name, checkpoint = sam.describe()
    prompt = {"points": body.points, "labels": body.labels, "box": body.box,
              "variant": body.variant, "parent_uid": body.parent_uid, "detection_uid": body.detection_uid}
    with db.session() as conn:
        if parent:
            conn.execute("UPDATE suggestions SET status = 'superseded', decided_at = datetime('now') "
                         "WHERE id = ? AND status = 'pending'", (parent["id"],))
        conn.execute("""
            INSERT INTO suggestions (uid, image_id, trial_id, parent_id, model_name, checkpoint, settings, prompt,
                                     rle, x, y, w, h, area, score, embed_ms, infer_ms, cached)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (uid, iid, trial_id, parent["id"] if parent else None, model_name, checkpoint,
             json.dumps(out["settings"]), json.dumps(prompt), json.dumps(rle),
             *(bb or [None] * 4), M.area(mask), out["score"], out["embed_ms"], out["infer_ms"], int(out["cached"])))
        if body.detection_uid:
            conn.execute("UPDATE detections SET status = 'outlined', suggestion_uid = ? WHERE uid = ?",
                         (uid, body.detection_uid))
    sam.remember_logits(uid, out["logits"])
    return {
        "uid": uid, "rle": rle, "bbox": bb, "area": M.area(mask), "score": out["score"],
        "contours": [{"points": c.points, "hole": c.hole} for c in M.contours(mask)],
        "embed_ms": out["embed_ms"], "infer_ms": out["infer_ms"], "cached": out["cached"],
        "model": model_name, "checkpoint": checkpoint, "settings": out["settings"],
    }


# ---------------------------------------------------------------- open-vocabulary detector
@app.get("/api/detector")
def detector_status():
    return detector.status()


@app.post("/api/detector/load")
def detector_load():
    try:
        detector.load()
    except DetectorUnavailable as e:
        raise HTTPException(503, str(e))
    return detector.status()


def _detection_out(r) -> dict:
    return {"uid": r["uid"], "run_uid": r["run_uid"], "class_id": r["class_id"], "query": r["query"],
            "box": [r["x"], r["y"], r["w"], r["h"]], "score": r["score"], "status": r["status"],
            "suggestion_uid": r["suggestion_uid"], "annotation_uid": r["annotation_uid"]}


@app.post("/api/images/{iid}/detect")
def detect_objects(iid: int, body: DetectRequest):
    """Grounding DINO proposes boxes for the project's own labels. Boxes are
    stored as pending detections; nothing becomes an annotation until the person
    outlines and accepts it. A new request replaces the image's pending boxes."""
    with db.session() as conn:
        im = _get_image(conn, iid)
        trial_id = _assisted_trial_id(conn, body.trial_uid)
        classes = _classes(conn, im["project_id"])
    if body.class_ids is not None:
        known = {c["id"] for c in classes}
        if not body.class_ids or any(c not in known for c in body.class_ids):
            raise HTTPException(422, "class_ids must be labels of this image's project")
        classes = [c for c in classes if c["id"] in set(body.class_ids)]
    if not classes:
        raise HTTPException(422, "the project has no labels to search for")
    queries = [(c["id"], query_text(c["name"])) for c in classes]
    queries = [q for q in queries if q[1]]
    try:
        out = detector.detect(_read_rgb(im["stored_name"], body.variant), queries, body.threshold)
    except DetectorUnavailable as e:
        raise HTTPException(503, str(e))
    name, version = detector.describe()
    run_uid = "r" + uuid.uuid4().hex
    settings = {**out["settings"], "variant": body.variant}
    query_of = dict(queries)
    with db.session() as conn:
        conn.execute("UPDATE detections SET status = 'rejected', decided_at = datetime('now') "
                     "WHERE image_id = ? AND status = 'pending'", (iid,))
        for d in out["detections"]:
            x0, y0, x1, y1 = d["box"]
            conn.execute("""
                INSERT INTO detections (uid, run_uid, image_id, trial_id, class_id, query, model_name, model_version,
                                        settings, x, y, w, h, score, infer_ms)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                ("d" + uuid.uuid4().hex, run_uid, iid, trial_id, d["label"], query_of[d["label"]], name, version,
                 json.dumps(settings), x0, y0, x1 - x0, y1 - y0, d["score"], out["infer_ms"]))
        rows = conn.execute("SELECT * FROM detections WHERE run_uid = ? ORDER BY score DESC", (run_uid,)).fetchall()
    return {"run_uid": run_uid, "detections": [_detection_out(r) for r in rows], "infer_ms": out["infer_ms"],
            "load_ms": detector.load_ms, "model": name, "version": version, "settings": settings,
            "queries": [{"class_id": c, "query": q} for c, q in queries]}


@app.get("/api/images/{iid}/detections")
def list_detections(iid: int, status: str = Query("open", pattern="^(open|all)$")):
    """Open = boxes still waiting for a decision (pending or outlined)."""
    with db.session() as conn:
        _get_image(conn, iid)
        where = "AND status IN ('pending', 'outlined')" if status == "open" else ""
        rows = conn.execute(f"SELECT * FROM detections WHERE image_id = ? {where} ORDER BY score DESC",
                            (iid,)).fetchall()
    return [_detection_out(r) for r in rows]


@app.post("/api/detections/{uid}/decision")
def detection_decision(uid: str, body: DetectionDecision):
    with db.session() as conn:
        d = conn.execute("SELECT status FROM detections WHERE uid = ?", (uid,)).fetchone()
        if not d:
            raise HTTPException(404, "detection not found")
        if d["status"] in ("accepted", "rejected"):
            raise HTTPException(409, f"detection already {d['status']}")
        conn.execute("UPDATE detections SET status = 'rejected', decided_at = datetime('now') WHERE uid = ?", (uid,))
    return {"uid": uid, "status": "rejected"}


@app.post("/api/images/{iid}/sam/prepare")
def sam_prepare(iid: int, variant: str = Query("raw", pattern="^(raw|enhanced)$")):
    """Warm-up: encode the image in the background when it is opened."""
    with db.session() as conn:
        im = _get_image(conn, iid)
    try:
        return sam.prepare((iid, variant), lambda: _read_rgb(im["stored_name"], variant))
    except ModelUnavailable as e:
        raise HTTPException(503, str(e))


@app.post("/api/suggestions/{uid}/decision")
def sam_decision(uid: str, body: Decision):
    if body.decision == "accepted" and not body.annotation_uid:
        raise HTTPException(422, "accepting needs the annotation uid that stores the result")
    with db.session() as conn:
        s = conn.execute("SELECT status FROM suggestions WHERE uid = ?", (uid,)).fetchone()
        if not s:
            raise HTTPException(404, "suggestion not found")
        if s["status"] != "pending":
            raise HTTPException(409, f"suggestion already {s['status']}")
        conn.execute("UPDATE suggestions SET status = ?, annotation_uid = ?, decided_at = datetime('now') WHERE uid = ?",
                     (body.decision, body.annotation_uid, uid))
        # an outline made from a detector box decides that box too
        conn.execute("UPDATE detections SET status = ?, annotation_uid = ?, decided_at = datetime('now') "
                     "WHERE suggestion_uid = ? AND status = 'outlined'", (body.decision, body.annotation_uid, uid))
    return {"uid": uid, "status": body.decision}


@app.post("/api/geometry/mask-to-polygon")
def mask_to_polygon(body: MaskToPolygon):
    try:
        m = M.decode(body.rle.model_dump())
    except Exception as e:
        raise HTTPException(422, f"cannot decode RLE ({e})")
    conv = M.mask_to_polygon(m, simplify=body.simplify)
    problem = M.polygon_problem(conv, int(m.sum()))
    if problem:
        raise HTTPException(422, f"cannot convert: {problem}. Keep it as a mask or redraw it.")
    return {"polygon": conv.polygon, "iou": round(conv.iou, 4), "lossy": conv.lossy,
            "n_components": conv.n_components, "n_holes": conv.n_holes, "message": conv.message}


# ---------------------------------------------------------------- study trials + effort log

@app.post("/api/trials", status_code=201)
def create_trial(body: TrialCreate):
    with db.session() as conn:
        _get_project(conn, body.project_id)
        conn.execute("INSERT OR IGNORE INTO trials (uid, project_id, participant, mode, note) VALUES (?, ?, ?, ?, ?)",
                     (body.uid, body.project_id, body.participant.strip(), body.mode, body.note))
        return dict(conn.execute("SELECT * FROM trials WHERE uid = ?", (body.uid,)).fetchone())


@app.post("/api/trials/{uid}/end")
def end_trial(uid: str):
    with db.session() as conn:
        t = conn.execute("SELECT * FROM trials WHERE uid = ?", (uid,)).fetchone()
        if not t:
            raise HTTPException(404, "trial not found")
        conn.execute("UPDATE trials SET ended_at = COALESCE(ended_at, datetime('now')) WHERE uid = ?", (uid,))
        return dict(conn.execute("SELECT * FROM trials WHERE uid = ?", (uid,)).fetchone())


@app.get("/api/trials")
def list_trials(project_id: int | None = None):
    with db.session() as conn:
        q = "SELECT * FROM trials" + (" WHERE project_id = ?" if project_id else "") + " ORDER BY id DESC"
        return [dict(r) for r in conn.execute(q, (project_id,) if project_id else ())]


@app.post("/api/events", status_code=201)
def post_events(body: EventsPost):
    """Idempotent: events carry a client uid, so a retried upload never duplicates rows."""
    with db.session() as conn:
        trial_ids = {}
        rows = []
        for e in body.events:
            if e.trial_uid and e.trial_uid not in trial_ids:
                trial_ids[e.trial_uid] = _trial_id(conn, e.trial_uid)
            rows.append((e.uid, trial_ids.get(e.trial_uid), e.participant, e.session_id, e.mode, e.image_id,
                         e.annotation_uid, e.suggestion_uid, e.ts, e.kind,
                         json.dumps(e.payload) if e.payload else None))
        before = conn.total_changes
        conn.executemany("""INSERT OR IGNORE INTO events (uid, trial_id, participant, session_id, mode, image_id,
                            annotation_uid, suggestion_uid, ts, kind, payload)
                            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""", rows)
        stored = conn.total_changes - before
    return {"received": len(body.events), "stored": stored, "acked": [e.uid for e in body.events]}


# ---------------------------------------------------------------- export

SEMANTIC_MAX_LABELS = 254   # 8-bit label maps: 0 = background, 1-254 = labels, 255 = ignore

@app.get("/api/projects/{pid}/export")
def export_project(pid: int,
                   format: str = Query("coco", pattern="^(" + "|".join(export.FORMATS) + ")$"),
                   only_done: bool = True,
                   box_only: str = Query("ask", pattern="^(ask|skip)$"),
                   unconvertible: str = Query("ask", pattern="^(ask|skip)$")):
    with db.session() as conn:
        project = _get_project(conn, pid)
        classes = _classes(conn, pid)
        q = "SELECT * FROM images WHERE project_id = ?" + (" AND status = 'done'" if only_done else "")
        images = [dict(r) for r in conn.execute(q + " ORDER BY id", (pid,))]
        ids = [im["id"] for im in images]
        anns, tags = [], {}
        if ids:
            marks = ",".join("?" * len(ids))
            anns = [db.annotation_to_dict(r) for r in conn.execute(
                f"SELECT * FROM annotations WHERE image_id IN ({marks}) ORDER BY id", ids)]
            for r in conn.execute(f"SELECT image_id, class_id FROM image_tags WHERE image_id IN ({marks})", ids):
                tags.setdefault(r[0], []).append(r[1])
    if not images:
        raise HTTPException(400, "nothing to export: no images" + (" marked reviewed" if only_done else ""))
    if format == "semantic" and len(classes) > SEMANTIC_MAX_LABELS:
        raise HTTPException(422, f"Semantic export supports up to {SEMANTIC_MAX_LABELS} labels (this project has "
                                 f"{len(classes)}): pixel value 0 is background and 255 marks ignored pixels. "
                                 "Use COCO or instance export for projects with more labels.")
    try:
        data = export.build_zip(format, project, classes, images, anns, tags, config.IMAGES_DIR,
                                box_only=box_only, only_done=only_done, unconvertible=unconvertible)
    except export.NeedsDecision as e:
        content = {"detail": str(e), "decision": e.kind, "count": e.count, "objects": e.objects[:50]}
        if e.kind == "box_only":
            content["box_only_objects"] = e.count
        return JSONResponse(status_code=409, content=content)
    safe = "".join(ch if ch.isalnum() else "_" for ch in project["name"])[:40]
    return Response(data, media_type="application/zip",
                    headers={"Content-Disposition": f'attachment; filename="{safe}_{format}.zip"'})


# ---------------------------------------------------------------- built frontend (single-port mode)
# When frontend/dist exists (npm run build, or run.py), the API also serves the UI,
# so the whole app runs from one Python process on one port.
_DIST = config.REPO_DIR / "frontend" / "dist"
if _DIST.is_dir():
    from fastapi.staticfiles import StaticFiles
    app.mount("/", StaticFiles(directory=_DIST, html=True), name="ui")
