"""SQLite storage (schema version 2).

projects      one labelling project
classes       label classes; source_category_id links to the original dataset category
images        uploaded/imported images, their review state, experimental split and origin
image_tags    image-level labels entered by the user (image classification output)
annotations   reviewed objects. kind = bbox | polygon | mask. Masks are COCO RLE;
              the box of a polygon or mask is always derived on the server.
              uid is a stable client-generated id used by logs and history.
suggestions   every model output: model + checkpoint + settings, the user's prompt,
              the raw mask, timings, and what happened to it
trials        one measured study task: participant + fixed mode (manual | assisted)
events        interaction log (deduplicated by uid)
"""
import json
import sqlite3
from contextlib import contextmanager

from . import config

SCHEMA_VERSION = 2

SCHEMA = """
CREATE TABLE IF NOT EXISTS projects (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    name        TEXT NOT NULL,
    created_at  TEXT NOT NULL DEFAULT (datetime('now'))
);
CREATE TABLE IF NOT EXISTS classes (
    id                  INTEGER PRIMARY KEY AUTOINCREMENT,
    project_id          INTEGER NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
    name                TEXT NOT NULL,
    color               TEXT NOT NULL,
    position            INTEGER NOT NULL,
    source_category_id  INTEGER,
    UNIQUE(project_id, name)
);
CREATE TABLE IF NOT EXISTS images (
    id               INTEGER PRIMARY KEY AUTOINCREMENT,
    project_id       INTEGER NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
    filename         TEXT NOT NULL,
    stored_name      TEXT NOT NULL,
    width            INTEGER NOT NULL,
    height           INTEGER NOT NULL,
    status           TEXT NOT NULL DEFAULT 'new' CHECK (status IN ('new', 'in_progress', 'done')),
    empty_confirmed  INTEGER NOT NULL DEFAULT 0,   -- reviewed: none of the classes present
    reviewed_at      TEXT,
    split            TEXT CHECK (split IN ('train', 'val', 'test')),
    source_dataset   TEXT,
    source_image_id  INTEGER,
    source_filename  TEXT,
    official_split   TEXT,
    video_id         TEXT,
    created_at       TEXT NOT NULL DEFAULT (datetime('now')),
    UNIQUE(project_id, filename)
);
CREATE TABLE IF NOT EXISTS image_tags (
    image_id    INTEGER NOT NULL REFERENCES images(id) ON DELETE CASCADE,
    class_id    INTEGER NOT NULL REFERENCES classes(id) ON DELETE CASCADE,
    created_at  TEXT NOT NULL DEFAULT (datetime('now')),
    PRIMARY KEY (image_id, class_id)
);
CREATE TABLE IF NOT EXISTS annotations (
    id             INTEGER PRIMARY KEY AUTOINCREMENT,
    uid            TEXT NOT NULL UNIQUE,
    image_id       INTEGER NOT NULL REFERENCES images(id) ON DELETE CASCADE,
    class_id       INTEGER NOT NULL REFERENCES classes(id) ON DELETE CASCADE,
    kind           TEXT NOT NULL CHECK (kind IN ('bbox', 'polygon', 'mask')),
    x REAL NOT NULL, y REAL NOT NULL, w REAL NOT NULL, h REAL NOT NULL,
    polygon        TEXT,          -- JSON [[x,y],...] for kind = polygon
    rle            TEXT,          -- JSON {"size":[H,W],"counts":str} for kind = mask
    area           REAL NOT NULL,
    origin         TEXT NOT NULL DEFAULT 'manual' CHECK (origin IN ('manual', 'sam')),
    suggestion_id  INTEGER REFERENCES suggestions(id),
    edited         INTEGER NOT NULL DEFAULT 0,   -- changed by the user after a model suggestion
    derived_from   TEXT,          -- e.g. JSON {"op":"mask_to_polygon","iou":0.97}
    created_at     TEXT NOT NULL DEFAULT (datetime('now')),
    updated_at     TEXT NOT NULL DEFAULT (datetime('now'))
);
CREATE TABLE IF NOT EXISTS project_covers (
    -- images the user chose for the project card (added in 0.5 as a new table)
    project_id  INTEGER NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
    image_id    INTEGER NOT NULL REFERENCES images(id) ON DELETE CASCADE,
    position    INTEGER NOT NULL,
    PRIMARY KEY (project_id, image_id)
);

CREATE TABLE IF NOT EXISTS detections (
    -- boxes proposed by the open-vocabulary detector for the project's labels;
    -- added in 0.4 as a new table, so existing databases keep all their data
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    uid             TEXT NOT NULL UNIQUE,
    run_uid         TEXT NOT NULL,                 -- one "Find objects" request
    image_id        INTEGER NOT NULL REFERENCES images(id) ON DELETE CASCADE,
    trial_id        INTEGER REFERENCES trials(id),
    class_id        INTEGER REFERENCES classes(id) ON DELETE SET NULL,
    query           TEXT NOT NULL,                 -- text the model read for the label
    model_name      TEXT NOT NULL,
    model_version   TEXT NOT NULL,
    settings        TEXT NOT NULL,
    x REAL NOT NULL, y REAL NOT NULL, w REAL NOT NULL, h REAL NOT NULL,
    score           REAL NOT NULL,
    infer_ms        REAL NOT NULL,
    status          TEXT NOT NULL DEFAULT 'pending'
                    CHECK (status IN ('pending', 'outlined', 'accepted', 'rejected')),
    suggestion_uid  TEXT,                          -- latest SAM suggestion made from this box
    annotation_uid  TEXT,
    created_at      TEXT NOT NULL DEFAULT (datetime('now')),
    decided_at      TEXT
);
CREATE INDEX IF NOT EXISTS idx_detections_image ON detections(image_id);

CREATE TABLE IF NOT EXISTS suggestions (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    uid             TEXT NOT NULL UNIQUE,
    image_id        INTEGER NOT NULL REFERENCES images(id) ON DELETE CASCADE,
    trial_id        INTEGER REFERENCES trials(id),
    parent_id       INTEGER REFERENCES suggestions(id),
    model_name      TEXT NOT NULL,
    checkpoint      TEXT NOT NULL,
    settings        TEXT NOT NULL,
    prompt          TEXT NOT NULL,
    rle             TEXT NOT NULL,
    x REAL, y REAL, w REAL, h REAL,
    area            REAL NOT NULL,
    score           REAL,
    embed_ms        REAL NOT NULL,
    infer_ms        REAL NOT NULL,
    cached          INTEGER NOT NULL,
    status          TEXT NOT NULL DEFAULT 'pending'
                    CHECK (status IN ('pending', 'accepted', 'rejected', 'superseded')),
    annotation_uid  TEXT,
    created_at      TEXT NOT NULL DEFAULT (datetime('now')),
    decided_at      TEXT
);
CREATE TABLE IF NOT EXISTS trials (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    uid          TEXT NOT NULL UNIQUE,
    project_id   INTEGER NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
    participant  TEXT NOT NULL,
    mode         TEXT NOT NULL CHECK (mode IN ('manual', 'assisted')),
    started_at   TEXT NOT NULL DEFAULT (datetime('now')),
    ended_at     TEXT,
    note         TEXT
);
CREATE TABLE IF NOT EXISTS events (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    uid             TEXT NOT NULL UNIQUE,
    trial_id        INTEGER REFERENCES trials(id),
    participant     TEXT,
    session_id      TEXT,
    mode            TEXT,
    image_id        INTEGER REFERENCES images(id) ON DELETE CASCADE,
    annotation_uid  TEXT,
    suggestion_uid  TEXT,
    ts              REAL NOT NULL,
    kind            TEXT NOT NULL,
    payload         TEXT,
    received_at     TEXT NOT NULL DEFAULT (datetime('now'))
);
CREATE INDEX IF NOT EXISTS idx_images_project ON images(project_id);
CREATE INDEX IF NOT EXISTS idx_ann_image ON annotations(image_id);
CREATE INDEX IF NOT EXISTS idx_sugg_image ON suggestions(image_id);
CREATE INDEX IF NOT EXISTS idx_events_trial ON events(trial_id);
CREATE INDEX IF NOT EXISTS idx_events_image ON events(image_id);
"""

PALETTE = [
    "#ff4d4f", "#ffa940", "#fadb14", "#73d13d", "#36cfc9", "#40a9ff",
    "#9254de", "#f759ab", "#ff7a45", "#bae637", "#13c2c2", "#597ef7",
    "#eb2f96", "#d4b106", "#52c41a", "#08979c", "#2f54eb", "#c41d7f",
    "#fa8c16", "#a0d911", "#1890ff", "#722ed1",
]


def connect() -> sqlite3.Connection:
    conn = sqlite3.connect(config.DB_PATH, timeout=30)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


@contextmanager
def session():
    conn = connect()
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db() -> None:
    config.ensure_dirs()
    with session() as conn:
        version = conn.execute("PRAGMA user_version").fetchone()[0]
        has_tables = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='projects'").fetchone()
        if has_tables and version < SCHEMA_VERSION:
            raise RuntimeError(
                f"{config.DB_PATH} was created by an older pre-release version (schema {version}). "
                "It only holds test data: delete it, or point DATA_DIR to a new folder.")
        conn.executescript("PRAGMA journal_mode=WAL;" + SCHEMA)
        conn.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")


def annotation_to_dict(row: sqlite3.Row) -> dict:
    d = dict(row)
    d["polygon"] = json.loads(d["polygon"]) if d["polygon"] else None
    d["rle"] = json.loads(d["rle"]) if d["rle"] else None
    d["derived_from"] = json.loads(d["derived_from"]) if d["derived_from"] else None
    d["edited"] = bool(d["edited"])
    return d
