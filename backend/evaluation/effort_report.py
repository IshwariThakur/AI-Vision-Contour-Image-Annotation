"""Annotation effort per study trial, from the interaction log.

Definitions (also written into the report)
- Task: one image within one trial, finished when the user pressed Done
  (`task_complete`). Images never marked Done are listed as incomplete and
  excluded from the averages.
- Visit: from opening the image (`task_start`) to leaving it (`task_leave`)
  or pressing Done. Time spent on other images between visits is not counted;
  visits after the final Done are not counted.
- Total time: sum of the visit durations (wall clock). Always reported.
- Model waiting: from each `sam_request` to its `sam_response` / `sam_error`,
  and from each `detect_request` (object finder) to its `detect_response` /
  `detect_error`
  (one request at a time; the UI blocks a second one). Waiting for the model
  is part of the task: it is never counted as hidden or idle time, so a slow
  model makes the assisted mode slower, not faster.
- Paused time: between `pause` and `resume` (explicit Pause button). A pause
  is a deliberate break and is excluded even if a model request is running.
- Hidden time: between `visibility_hidden` and `visibility_visible` (tab or
  window not visible), minus pauses and model waiting.
- Idle time: in a gap between two consecutive events, the part not covered by
  pause, hidden or model waiting counts at most --idle seconds as work.
- Active time: total - paused - hidden - idle excess (model waiting included).
- model_wait_s: model waiting inside the counted time (server-side event
  times); model_wait_client_s: sum of the browser-measured round trips.
- Clicks: `pointer_down` events on the canvas (includes correction handles).

    python -m evaluation.effort_report --project-id 3 --out reports/effort
"""
import argparse
import csv
import json
import sqlite3
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app import config  # noqa: E402


def _merge(iv: list[tuple[float, float]]) -> list[tuple[float, float]]:
    out = []
    for a, b in sorted(x for x in iv if x[1] > x[0]):
        if out and a <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], b))
        else:
            out.append((a, b))
    return out


def _length(iv) -> float:
    return sum(b - a for a, b in iv)


def _subtract(iv, cut) -> list[tuple[float, float]]:
    out = []
    for a, b in iv:
        pieces = [(a, b)]
        for c, d in cut:
            pieces = [p for x, y in pieces for p in ((x, min(y, c)), (max(x, d), y)) if p[1] > p[0]]
        out.extend(pieces)
    return _merge(out)


def _intervals(visit: list[dict], start_kind: str, end_kinds: tuple[str, ...], t1: float):
    """Open at `start_kind`, close at the first following end kind (or at t1)."""
    iv, since = [], None
    for e in visit:
        if e["kind"] == start_kind and since is None:
            since = e["ts"]
        elif e["kind"] in end_kinds and since is not None:
            iv.append((since, e["ts"]))
            since = None
    if since is not None:
        iv.append((since, t1))
    return _merge(iv)


def _visit_times(visit: list[dict], idle: float) -> dict:
    """Paused, hidden, idle and model-waiting time inside one visit (events sorted by ts)."""
    t0, t1 = visit[0]["ts"], visit[-1]["ts"]
    paused = _intervals(visit, "pause", ("resume",), t1)
    waiting = _merge(_intervals(visit, "sam_request", ("sam_response", "sam_error"), t1)
                     + _intervals(visit, "detect_request", ("detect_response", "detect_error"), t1))
    hidden = _subtract(_intervals(visit, "visibility_hidden", ("visibility_visible",), t1), paused + waiting)
    covered = _merge(paused + hidden + waiting)
    idle_excess = 0.0
    for a, b in zip([e["ts"] for e in visit], [e["ts"] for e in visit][1:]):
        free = _length(_subtract([(a, b)], covered))
        if free > idle:
            idle_excess += free - idle
    return {"total": t1 - t0, "paused": _length(paused), "hidden": _length(hidden), "idle_excess": idle_excess,
            "waiting": _length(_subtract(waiting, paused))}


def task_metrics(events: list[dict], idle: float) -> dict:
    """events of one (trial, image), sorted by ts.

    The image can be opened several times (e.g. the user goes to the next image
    and comes back). Only time INSIDE visits counts: a visit runs from
    `task_start` to the next `task_leave` or `task_complete`. Visits after the
    last `task_complete` (looking at a finished image again) are not counted."""
    visits, cur = [], None
    for e in events:
        if e["kind"] == "task_start":
            if cur:
                visits.append(cur)  # previous visit ended without a leave event (e.g. tab closed)
            cur = [e]
        elif cur is not None:
            cur.append(e)
            if e["kind"] in ("task_leave", "task_complete"):
                visits.append(cur)
                cur = None
    if cur:
        visits.append(cur)
    if not visits:
        return {"complete": False, "reason": "no task_start"}
    done_idx = max((i for i, v in enumerate(visits) if v[-1]["kind"] == "task_complete"), default=None)
    if done_idx is None:
        return {"complete": False, "reason": "no task_complete", "start": visits[0][0]["ts"], "visits": len(visits)}
    counted = visits[: done_idx + 1]
    t = Counter()
    for v in counted:
        t.update(_visit_times(v, idle))
    inside = [e for v in counted for e in v]

    kinds = Counter(e["kind"] for e in inside)
    waiting_client = sum((e["payload"] or {}).get("client_ms", 0) for e in inside
                         if e["kind"] in ("sam_response", "sam_error", "detect_response", "detect_error")) / 1000
    created = Counter((e["payload"] or {}).get("origin", "manual") for e in inside if e["kind"] == "ann_create")
    final_objects = (counted[-1][-1]["payload"] or {}).get("n_annotations")
    active = max(0.0, t["total"] - t["paused"] - t["hidden"] - t["idle_excess"])
    return {
        "complete": True, "start": counted[0][0]["ts"], "end": counted[-1][-1]["ts"], "visits": len(counted),
        "total_s": round(t["total"], 2), "active_s": round(active, 2), "paused_s": round(t["paused"], 2),
        "hidden_s": round(t["hidden"], 2), "idle_excess_s": round(t["idle_excess"], 2),
        "model_wait_s": round(t["waiting"], 2), "model_wait_client_s": round(waiting_client, 2),
        "objects": final_objects, "clicks": kinds["pointer_down"],
        "created_manual": created["manual"], "created_sam": created["sam"],
        "edits": kinds["ann_edit"], "deletes": kinds["ann_delete"], "undos": kinds["undo"],
        "model_requests": kinds["sam_request"], "accepted": kinds["suggestion_accept"],
        "rejected": kinds["suggestion_reject"], "model_errors": kinds["sam_error"] + kinds["detect_error"],
        "detect_requests": kinds["detect_request"],
        "boxes_found": sum((e["payload"] or {}).get("n_boxes", 0) for e in inside if e["kind"] == "detect_response"),
        "boxes_accepted": sum(1 for e in inside if e["kind"] == "suggestion_accept"
                              and (e["payload"] or {}).get("detection_uid")),
        "boxes_rejected": kinds["detection_reject"],
        "save_failures": kinds["save_failed"],
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--project-id", type=int, required=True)
    ap.add_argument("--db", type=Path, default=config.DB_PATH)
    ap.add_argument("--idle", type=float, default=60.0, help="seconds; longer gaps only count this much")
    ap.add_argument("--out", type=Path, default=Path("reports/effort"))
    args = ap.parse_args()

    conn = sqlite3.connect(args.db)
    conn.row_factory = sqlite3.Row
    trials = {r["id"]: dict(r) for r in conn.execute("SELECT * FROM trials WHERE project_id = ?", (args.project_id,))}
    if not trials:
        raise SystemExit("no trials for this project")
    marks = ",".join("?" * len(trials))
    evs = defaultdict(list)
    for r in conn.execute(f"SELECT * FROM events WHERE trial_id IN ({marks}) ORDER BY ts, id", list(trials)):
        e = dict(r)
        e["payload"] = json.loads(e["payload"]) if e["payload"] else None
        evs[(e["trial_id"], e["image_id"])].append(e)

    rows, incomplete = [], []
    for (tid, iid), es in evs.items():
        if iid is None:
            continue
        m = task_metrics(es, args.idle)
        t = trials[tid]
        base = {"trial": t["uid"], "participant": t["participant"], "mode": t["mode"], "image_id": iid}
        (rows if m["complete"] else incomplete).append(base | m)

    by_mode = defaultdict(list)
    for r in rows:
        by_mode[r["mode"]].append(r)
    summary = {"idle_threshold_s": args.idle, "tasks_complete": len(rows), "tasks_incomplete": len(incomplete),
               "incomplete": incomplete, "by_mode": {}}
    for mode, rs in sorted(by_mode.items()):
        objs = sum(r["objects"] or 0 for r in rs)
        s = {k: round(float(sum(r[k] for r in rs)), 2) for k in
             ("total_s", "active_s", "paused_s", "hidden_s", "idle_excess_s", "model_wait_s",
              "model_wait_client_s")}
        s |= {k: int(sum(r[k] for r in rs)) for k in
              ("clicks", "created_manual", "created_sam", "edits", "deletes", "model_requests", "accepted", "rejected",
               "detect_requests", "boxes_found", "boxes_accepted", "boxes_rejected")}
        s["tasks"] = len(rs)
        s["participants"] = sorted({r["participant"] for r in rs})
        s["objects"] = objs
        if objs:
            s["total_s_per_object"] = round(s["total_s"] / objs, 2)
            s["active_s_per_object"] = round(s["active_s"] / objs, 2)
            s["clicks_per_object"] = round(s["clicks"] / objs, 2)
        s["median_total_s_per_image"] = round(float(np.median([r["total_s"] for r in rs])), 2)
        s["median_active_s_per_image"] = round(float(np.median([r["active_s"] for r in rs])), 2)
        s["model_wait_share_of_active"] = round(s["model_wait_s"] / s["active_s"], 4) if s["active_s"] else None
        summary["by_mode"][mode] = s

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=1))
    with open(args.out / "per_task.csv", "w", newline="") as f:
        if rows:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    md = ["# Annotation effort", "", (__doc__ or "").split("Definitions (also written into the report)")[1]
          .split("    python")[0].strip(), "",
          "| mode | tasks | objects | total s | active s | paused s | total s / object | active s / object | "
          "clicks / object | model wait s | accepted / rejected |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for mode, s in summary["by_mode"].items():
        md.append(f"| {mode} | {s['tasks']} | {s['objects']} | {s['total_s']} | {s['active_s']} | {s['paused_s']} | "
                  f"{s.get('total_s_per_object', '-')} | {s.get('active_s_per_object', '-')} | "
                  f"{s.get('clicks_per_object', '-')} | {s['model_wait_s']} | {s['accepted']} / {s['rejected']} |")
    md.append(f"\nIncomplete tasks (excluded): {len(incomplete)}")
    (args.out / "summary.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
