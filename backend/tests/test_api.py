import io
import json
import os
import uuid
import zipfile
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app import masks as M


@pytest.fixture()
def client(tmp_path, monkeypatch):
    from app import config
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    monkeypatch.setattr(config, "IMAGES_DIR", tmp_path / "images")
    monkeypatch.setattr(config, "CACHE_DIR", tmp_path / "cache")
    monkeypatch.setattr(config, "DB_PATH", tmp_path / "test.db")
    from app.main import app
    with TestClient(app) as c:
        yield c


def uid():
    return "a" + uuid.uuid4().hex[:12]


def png_bytes(w=200, h=100, color=(40, 110, 130)):
    rng = np.random.default_rng(0)
    arr = np.clip(np.array(color) + rng.normal(0, 25, (h, w, 3)), 0, 255).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, "PNG")
    return buf.getvalue()


def setup_project(client, n_images=1):
    p = client.post("/api/projects", json={"name": "Deep sea", "classes": ["trash_bottle", "trash_net", "rov"]}).json()
    ids = []
    for i in range(n_images):
        r = client.post(f"/api/projects/{p['id']}/images",
                        files=[("files", (f"img{i}.png", png_bytes(), "image/png"))]).json()
        ids.append(r["added"][0]["id"])
    return p, ids


def ring_mask(h=100, w=200):
    m = np.zeros((h, w), np.uint8)
    cv2.circle(m, (140, 50), 30, 1, -1)
    cv2.circle(m, (140, 50), 12, 0, -1)
    return m.astype(bool)


def box(cid, x=10, y=20, w=40, h=30, **kw):
    return {"uid": uid(), "class_id": cid, "kind": "bbox", "x": x, "y": y, "w": w, "h": h, **kw}


def put(client, iid, anns):
    return client.put(f"/api/images/{iid}/annotations", json={"annotations": anns})


# ------------------------------------------------------------------ validation

@pytest.mark.parametrize("ann,msg", [
    (lambda c: box(c, x=180, w=40), "outside"),                                   # box beyond right edge
    (lambda c: box(c, w=0), "positive"),
    (lambda c: box(c, w=-5), "positive"),
    (lambda c: {"uid": uid(), "class_id": c, "kind": "polygon", "polygon": [[-5, 0], [10, 0], [10, 10]]}, "outside"),
    (lambda c: {"uid": uid(), "class_id": c, "kind": "polygon", "polygon": [[5, 5], [5, 5], [5, 5]]}, "distinct"),
    (lambda c: {"uid": uid(), "class_id": c, "kind": "polygon", "polygon": [[0, 0], [10, 0], [20, 0]]}, "area"),
    (lambda c: {"uid": uid(), "class_id": c, "kind": "mask", "rle": M.encode(np.ones((50, 50), bool))}, "size"),
    (lambda c: {"uid": uid(), "class_id": c, "kind": "mask", "rle": M.encode(np.zeros((100, 200), bool))}, "empty"),
    (lambda c: box(c + 999), "not part of this project"),
])
def test_invalid_geometry_rejected(client, ann, msg):
    p, (iid,) = setup_project(client)
    r = put(client, iid, [ann(p["classes"][0]["id"])])
    assert r.status_code == 422 and msg in r.text, r.text


def test_non_finite_rejected(client):
    p, (iid,) = setup_project(client)
    body = '{"annotations": [{"uid": "abcdef12", "class_id": %d, "kind": "bbox", "x": NaN, "y": 1, "w": 5, "h": 5}]}' % p["classes"][0]["id"]
    r = client.put(f"/api/images/{iid}/annotations", content=body, headers={"Content-Type": "application/json"})
    assert r.status_code == 422


def test_save_is_all_or_nothing(client):
    p, (iid,) = setup_project(client)
    c = p["classes"][0]["id"]
    assert put(client, iid, [box(c)]).status_code == 200
    assert put(client, iid, [box(c), box(c, w=0)]).status_code == 422
    assert len(client.get(f"/api/images/{iid}/annotations").json()) == 1


# ------------------------------------------------------------------ masks and sync

def test_mask_storage_keeps_holes_and_derives_box(client):
    p, (iid,) = setup_project(client)
    net = p["classes"][1]["id"]
    m = ring_mask()
    a = {"uid": uid(), "class_id": net, "kind": "mask", "rle": M.encode(m), "x": 0, "y": 0, "w": 1, "h": 1}
    saved = put(client, iid, [a]).json()[0]
    assert (saved["x"], saved["y"], saved["w"], saved["h"]) == (110, 20, 61, 61)   # from the mask, not the client
    assert saved["area"] == m.sum()
    assert (M.decode(saved["rle"]) == m).all()
    assert any(c["hole"] for c in saved["contours"])

    # stable uid: editing keeps the same object
    a2 = box(p["classes"][0]["id"])
    first = put(client, iid, [a, a2]).json()
    a2_moved = dict(a2, x=12)
    second = put(client, iid, [a, a2_moved]).json()
    assert {x["uid"] for x in first} == {x["uid"] for x in second}
    assert next(x for x in second if x["uid"] == a2["uid"])["x"] == 12


def test_mask_to_polygon_reports_loss(client):
    r = client.post("/api/geometry/mask-to-polygon", json={"rle": M.encode(ring_mask())}).json()
    assert r["lossy"] and r["n_holes"] == 1 and r["iou"] < 0.9 and "hole" in r["message"]


# ------------------------------------------------------------------ review state

def test_done_requires_confirmation_when_empty(client):
    p, (iid,) = setup_project(client)
    assert client.put(f"/api/images/{iid}/status", json={"status": "done"}).status_code == 409
    r = client.put(f"/api/images/{iid}/status", json={"status": "done", "empty_confirmed": True}).json()
    assert r["empty_confirmed"] is True
    put(client, iid, [box(p["classes"][0]["id"])])
    im = client.get(f"/api/images/{iid}").json()
    assert im["empty_confirmed"] is False and im["status"] == "in_progress"


def test_editing_a_done_image_reopens_it(client):
    p, (iid,) = setup_project(client)
    a = box(p["classes"][0]["id"])
    put(client, iid, [a])
    client.put(f"/api/images/{iid}/status", json={"status": "done"})
    put(client, iid, [a])                                      # same labels saved again: stays done
    assert client.get(f"/api/images/{iid}").json()["status"] == "done"
    put(client, iid, [])                                       # labels deleted after Done
    im = client.get(f"/api/images/{iid}").json()
    assert im["status"] == "in_progress" and im["empty_confirmed"] is False
    assert _zip(client, p["id"], "coco").status_code == 400    # nothing reviewed -> nothing exported as empty
    assert client.put(f"/api/images/{iid}/status", json={"status": "done"}).status_code == 409  # must confirm empty
    client.put(f"/api/images/{iid}/status", json={"status": "done", "empty_confirmed": True})
    put(client, iid, [dict(a, uid=uid(), w=20)])               # changed shape after Done
    assert client.get(f"/api/images/{iid}").json()["status"] == "in_progress"
    client.put(f"/api/images/{iid}/status", json={"status": "done"})
    r = client.put(f"/api/images/{iid}/tags", json={"class_ids": [p["classes"][1]["id"]]}).json()
    assert r["status"] == "in_progress"                        # whole-image tags changed too


# ------------------------------------------------------------------ exports

def _zip(client, pid, fmt, **params):
    q = "&".join(f"{k}={v}" for k, v in params.items())
    r = client.get(f"/api/projects/{pid}/export?format={fmt}&{q}")
    return r if r.status_code != 200 else zipfile.ZipFile(io.BytesIO(r.content))


def _labelled_project(client):
    p, (i0, i1) = setup_project(client, 2)
    bottle, net = p["classes"][0]["id"], p["classes"][1]["id"]
    put(client, i0, [box(bottle, x=10, y=20, w=40, h=30),
                     {"uid": uid(), "class_id": net, "kind": "mask", "rle": M.encode(ring_mask())}])
    put(client, i1, [{"uid": uid(), "class_id": bottle, "kind": "polygon",
                      "polygon": [[100, 10], [180, 10], [140, 90]]}])
    for i in (i0, i1):
        client.put(f"/api/images/{i}/status", json={"status": "done"})
    return p, i0, i1


def test_yolo_seg_never_turns_boxes_into_masks(client):
    p, i0, i1 = _labelled_project(client)
    r = _zip(client, p["id"], "yolo-seg")
    assert r.status_code == 409 and r.json()["box_only_objects"] == 1
    zf = _zip(client, p["id"], "yolo-seg", box_only="skip")
    lines = zf.read("labels/unsplit/img0.txt").decode().splitlines()
    assert len(lines) == 1 and lines[0].startswith("1 ")      # only the net mask, as a polygon
    rep = json.loads(zf.read("export_report.json"))
    assert rep["mask_to_polygon"]["lossy"] == 1 and rep["box_only_skipped"]
    assert "data.yaml" not in zf.namelist()                   # unsplit: no fake training config


@pytest.mark.parametrize("pixels", [[(5, 5)], [(5, 5), (5, 6)]])
def test_tiny_mask_gives_a_decision_not_a_crash(client, pixels):
    p, (iid,) = setup_project(client)
    tiny = np.zeros((100, 200), bool)
    for y, x in pixels:
        tiny[y, x] = True
    strip = np.zeros((100, 200), bool)
    strip[50, 20:80] = True                                    # 1 px high: used to collapse when simplified
    net = p["classes"][1]["id"]
    put(client, iid, [{"uid": "tinymask01", "class_id": net, "kind": "mask", "rle": M.encode(tiny)},
                      {"uid": uid(), "class_id": net, "kind": "mask", "rle": M.encode(strip)}])
    client.put(f"/api/images/{iid}/status", json={"status": "done"})
    r = _zip(client, p["id"], "yolo-seg")
    assert r.status_code == 409
    body = r.json()
    assert body["decision"] == "unconvertible" and body["count"] == 1
    assert body["objects"][0]["uid"] == "tinymask01" and body["objects"][0]["image_id"] == iid
    zf = _zip(client, p["id"], "yolo-seg", unconvertible="skip")
    lines = zf.read("labels/unsplit/img0.txt").decode().splitlines()
    assert len(lines) == 1 and len(lines[0].split()) >= 7      # the strip, as a real polygon
    rep = json.loads(zf.read("export_report.json"))
    assert [o["uid"] for o in rep["unconvertible_skipped"]] == ["tinymask01"]
    coco = json.loads(_zip(client, p["id"], "coco").read("annotations/unsplit.json"))
    assert len(coco["annotations"]) == 2                       # COCO keeps the tiny mask as RLE
    assert M.decode(next(a for a in coco["annotations"] if a["uid"] == "tinymask01")["segmentation"]).sum() == len(pixels)
    r = client.post("/api/geometry/mask-to-polygon", json={"rle": M.encode(tiny)})
    assert r.status_code == 422 and "too small" in r.json()["detail"]


def test_yolo_detect_clips_corners_and_splits(client):
    p, i0, i1 = _labelled_project(client)
    client.put(f"/api/images/{i0}/split", json={"split": "train"})
    client.put(f"/api/images/{i1}/split", json={"split": "val"})
    zf = _zip(client, p["id"], "yolo-detect")
    assert "images/train/img0.png" in zf.namelist() and "images/val/img1.png" in zf.namelist()
    y = zf.read("data.yaml").decode()
    assert "train: images/train" in y and "val: images/val" in y
    first = zf.read("labels/train/img0.txt").decode().split()
    assert first[:5] == ["0", "0.150000", "0.350000", "0.200000", "0.300000"]


def test_yolo_box_clipping_function():
    from app.export import yolo_box
    # box sticking out on the right: corners clipped first, then centre/size recomputed
    cx, cy, w, h = yolo_box({"x": 150, "y": 0, "w": 100, "h": 50}, 200, 100)
    assert (cx, cy, w, h) == (175 / 200, 0.25, 0.25, 0.5)


def test_semantic_and_instance_maps(client):
    p, i0, i1 = _labelled_project(client)
    zf = _zip(client, p["id"], "semantic", box_only="skip")
    sem = cv2.imdecode(np.frombuffer(zf.read("semantic/unsplit/img0.png"), np.uint8), cv2.IMREAD_UNCHANGED)
    m = ring_mask()
    assert (sem[m] == 2).all()                         # net = class index 1 -> value 2
    assert sem[50, 140] == 0                           # the hole stays background
    assert (sem[20:50, 10:50] == 255).all()            # box-only region is "ignore", not bottle pixels
    zf = _zip(client, p["id"], "instance", box_only="skip")
    inst = cv2.imdecode(np.frombuffer(zf.read("instance/unsplit/img0.png"), np.uint8), cv2.IMREAD_UNCHANGED)
    assert inst.dtype == np.uint16 and set(np.unique(inst)) == {0, 1}
    assert json.loads(zf.read("instance/unsplit/img0.json"))["instances"][0]["class"] == "trash_net"


def test_coco_keeps_rle_and_classification(client):
    p, i0, i1 = _labelled_project(client)
    client.put(f"/api/images/{i0}/tags", json={"class_ids": [p["classes"][2]["id"]]})
    client.put(f"/api/images/{i0}/status", json={"status": "done"})   # tags changed: review again
    zf = _zip(client, p["id"], "coco")
    coco = json.loads(zf.read("annotations/unsplit.json"))
    kinds = {a["annotation_kind"]: a for a in coco["annotations"]}
    assert isinstance(kinds["mask"]["segmentation"], dict) and kinds["bbox"]["segmentation"] == []
    zf = _zip(client, p["id"], "classification")
    rows = zf.read("labels.csv").decode().splitlines()
    assert "rov" in rows[1] and "trash_bottle;trash_net" in rows[1]


# ------------------------------------------------------------------ trials, events, enhancement

def test_trials_and_idempotent_events(client):
    p, (iid,) = setup_project(client)
    t = client.post("/api/trials", json={"uid": "trial0001", "project_id": p["id"], "participant": "P01",
                                         "mode": "manual"}).json()
    assert t["mode"] == "manual"
    ev = {"events": [{"uid": "ev000001", "trial_uid": "trial0001", "image_id": iid, "ts": 1.0, "kind": "task_start"},
                     {"uid": "ev000002", "trial_uid": "trial0001", "image_id": iid, "ts": 2.0, "kind": "task_complete"}]}
    assert client.post("/api/events", json=ev).json()["stored"] == 2
    assert client.post("/api/events", json=ev).json()["stored"] == 0     # retry does not duplicate
    assert client.post("/api/trials/trial0001/end").json()["ended_at"]


def test_enhanced_view(client):
    p, (iid,) = setup_project(client)
    r = client.get(f"/api/images/{iid}/file?enhanced=true")
    out = np.array(Image.open(io.BytesIO(r.content)).convert("RGB"))
    assert out.shape == (100, 200, 3)
    ch = out.reshape(-1, 3).mean(axis=0)
    assert ch.max() - ch.min() < 25


# ------------------------------------------------------------------ SAM endpoint (fake model)

def test_sam_suggestion_flow(client, monkeypatch):
    from app import sam_service
    calls = {}

    def fake_predict(key, get_rgb, points, labels, box, parent_uid):
        calls["parent"] = parent_uid
        m = np.zeros((100, 200), bool)
        m[20:60, 30:90] = True
        return {"mask": m, "score": 0.93, "logits": np.zeros((256, 256), np.float32), "embed_ms": 5.0,
                "infer_ms": 1.0, "cached": False, "settings": {"multimask_output": True}}

    monkeypatch.setattr(sam_service.sam, "predict", fake_predict)
    monkeypatch.setattr(sam_service.sam, "prepare", lambda key, get_rgb: {"embed_ms": 7.0, "cached": False})
    p, (iid,) = setup_project(client)
    assert client.post(f"/api/images/{iid}/sam/prepare?variant=raw").json()["embed_ms"] == 7.0
    assert client.post(f"/api/images/{iid}/sam/prepare?variant=bad").status_code == 422
    r = client.post(f"/api/images/{iid}/sam", json={"points": [[50, 40]], "labels": [1]})
    s = r.json()
    assert r.status_code == 200 and s["bbox"] == [30, 20, 60, 40] and s["area"] == 2400
    r2 = client.post(f"/api/images/{iid}/sam", json={"points": [[50, 40], [80, 30]], "labels": [1, 0],
                                                     "parent_uid": s["uid"]}).json()
    assert calls["parent"] == s["uid"]
    assert client.post(f"/api/suggestions/{s['uid']}/decision", json={"decision": "rejected"}).status_code == 409  # superseded
    a = {"uid": uid(), "class_id": p["classes"][0]["id"], "kind": "mask", "rle": r2["rle"], "origin": "sam",
         "suggestion_uid": r2["uid"]}
    assert put(client, iid, [a]).status_code == 200
    assert client.post(f"/api/suggestions/{r2['uid']}/decision",
                       json={"decision": "accepted", "annotation_uid": a["uid"]}).json()["status"] == "accepted"
    # a SAM object must point at its suggestion
    bad = dict(a, uid=uid(), suggestion_uid=None)
    assert put(client, iid, [a, bad]).status_code == 422
    assert client.post(f"/api/images/{iid}/sam", json={"points": [[500, 40]], "labels": [1]}).status_code == 422


@pytest.mark.skipif(not os.environ.get("SAM_TEST_CHECKPOINT"), reason="set SAM_TEST_CHECKPOINT to run the real model")
def test_real_sam(client, monkeypatch):
    from app import sam_service
    svc = sam_service.SamService(Path(os.environ["SAM_TEST_CHECKPOINT"]), "vit_b", "auto", 4)
    monkeypatch.setattr(sam_service, "sam", svc)
    import app.main as main
    monkeypatch.setattr(main, "sam", svc)
    p, (iid,) = setup_project(client)
    # draw a clear object into the stored image
    from app import config
    stored = next((config.IMAGES_DIR).iterdir())
    img = cv2.imread(str(stored))
    cv2.rectangle(img, (40, 30), (110, 80), (230, 230, 230), -1)
    cv2.imwrite(str(stored), img)
    r = client.post(f"/api/images/{iid}/sam", json={"points": [[75, 55]], "labels": [1]}).json()
    gt = np.zeros((100, 200), bool)
    gt[30:81, 40:111] = True
    assert M.iou(M.decode(r["rle"]), gt) > 0.8, r["bbox"]
    r2 = client.post(f"/api/images/{iid}/sam", json={"box": [38, 28, 113, 83]}).json()
    assert r2["cached"] is True
    assert client.post(f"/api/images/{iid}/sam/prepare").json()["cached"] is True
