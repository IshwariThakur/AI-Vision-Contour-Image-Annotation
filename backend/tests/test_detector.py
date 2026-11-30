"""Open-vocabulary detector: our label mapping (exact, with hand-made scores) and
the API workflow. The API test uses a tiny Grounding DINO with RANDOM weights,
built by tests/make_tiny_grounding_dino.py: same classes, processor and folder
layout as the real model, so every code path runs; its boxes are meaningless."""
import importlib.util
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from app import detector as D
from tests.test_api import client, put, setup_project, uid  # noqa: F401  (fixture)

HAS_TRANSFORMERS = importlib.util.find_spec("transformers") is not None


# ---------------------------------------------------------------- mapping logic (no model)

def test_query_text():
    assert D.query_text("trash_bag") == "trash bag" and D.query_text("  Cutting   Board ") == "cutting board"


def test_label_tokens_from_character_spans():
    # "[CLS] cup . trash bin . [SEP]" with offsets as a BERT tokenizer gives them
    offsets = [(0, 0), (0, 3), (4, 5), (6, 11), (12, 15), (16, 17), (0, 0)]
    spans = [(0, 3), (6, 15)]                      # "cup", "trash bin"
    assert D.label_token_ids(offsets, spans) == [[1], [3, 4]]


def test_each_box_gets_the_best_label_and_duplicates_are_removed():
    # tokens: 0 [CLS], 1 cup, 2 '.', 3 trash, 4 bin, 5 '.', 6 [SEP]
    probs = np.zeros((5, 7))
    probs[0, 1] = 0.80                              # query 0: cup
    probs[1, 4] = 0.70                              # query 1: trash bin (via 'bin')
    probs[2, 1] = 0.60                              # query 2: cup again, same place as query 0 -> duplicate
    probs[3, 3] = 0.20                              # query 3: below threshold
    probs[4, 2] = 0.99                              # query 4: only the '.' token -> belongs to no label
    boxes = np.array([[10, 10, 50, 50], [60, 10, 100, 40], [11, 11, 50, 52], [0, 0, 5, 5], [0, 0, 90, 90]], float)
    dets = D.assign_and_filter(probs, boxes, [[1], [3, 4]], ["CUP", "BIN"], 0.3, 120, 80)
    assert [(d["label"], round(d["score"], 2)) for d in dets] == [("CUP", 0.8), ("BIN", 0.7)]


def test_boxes_are_clipped_and_tiny_boxes_dropped():
    probs = np.array([[0, 0.9, 0], [0, 0.8, 0]])
    boxes = np.array([[-20, -5, 300, 90], [10, 10, 11, 40]], float)     # second is 1 px wide
    dets = D.assign_and_filter(probs, boxes, [[1]], [7], 0.3, 200, 80)
    assert len(dets) == 1 and dets[0]["box"] == (0.0, 0.0, 200.0, 80.0)


def test_different_labels_on_the_same_object_are_both_kept_unless_identical():
    probs = np.array([[0, 0.9, 0, 0], [0, 0, 0, 0.8], [0, 0, 0, 0.7]])
    boxes = np.array([[10, 10, 50, 50], [12, 12, 52, 52], [10, 10, 50, 50]], float)
    dets = D.assign_and_filter(probs, boxes, [[1], [3]], ["mug", "cup"], 0.3, 100, 100)
    # IoU(box0, box1) ~0.82 < 0.9: kept for the person to decide; box2 is identical to box0 -> dropped
    assert [d["label"] for d in dets] == ["mug", "cup"]


@pytest.mark.skipif(not HAS_TRANSFORMERS, reason="transformers not installed")
def test_long_label_lists_are_split_to_fit_the_text_limit():
    from transformers import BertTokenizerFast
    tok = BertTokenizerFast(str(_tiny_dir_vocab()), do_lower_case=True)
    labels = ["cup"] * 300
    prompts = D.build_prompts(labels, tok)
    assert len(prompts) == 3 and sum(len(s) for _, s in prompts) == 300     # 2 tokens per "cup ."
    for prompt, spans in prompts:
        assert len(tok(prompt)["input_ids"]) <= 256
        assert all(prompt[a:b] == "cup" for a, b in spans)


# ---------------------------------------------------------------- API with the tiny random model

def _tiny_dir_vocab():
    return _tiny_model() / "vocab.txt"


_TINY = Path(__file__).resolve().parent / ".tiny-grounding-dino"


def _tiny_model() -> Path:
    if not (_TINY / "config.json").exists():
        subprocess.check_call([sys.executable, str(Path(__file__).parent / "make_tiny_grounding_dino.py"), str(_TINY)])
    return _TINY


@pytest.fixture()
def tiny_detector(monkeypatch):
    svc = D.GroundingDinoService(_tiny_model(), "cpu")
    import app.main as main
    monkeypatch.setattr(main, "detector", svc)
    return svc


@pytest.mark.skipif(not HAS_TRANSFORMERS, reason="transformers not installed")
def test_detect_workflow(client, tiny_detector, monkeypatch):
    p, (iid,) = setup_project(client)                     # labels of setup_project
    names = {c["id"]: c["name"] for c in p["classes"]}
    r = client.post(f"/api/images/{iid}/detect", json={"threshold": 0.05})
    assert r.status_code == 200, r.text
    out = r.json()
    assert out["detections"], "the random model gives scores around 0.5, so low threshold must find boxes"
    assert {q["class_id"] for q in out["queries"]} == set(names)
    for d in out["detections"]:
        x, y, w, h = d["box"]
        assert d["class_id"] in names and d["status"] == "pending"
        assert 0 <= x and 0 <= y and w >= 2 and h >= 2 and x + w <= 200 + 1e-6 and y + h <= 100 + 1e-6
    assert client.get(f"/api/images/{iid}/detections").json() == out["detections"]

    # only some labels; a label of another project is refused
    one = p["classes"][0]["id"]
    r = client.post(f"/api/images/{iid}/detect", json={"class_ids": [one], "threshold": 0.05}).json()
    assert {d["class_id"] for d in r["detections"]} <= {one}
    other = client.post("/api/projects", json={"name": "other", "classes": ["zzz"]}).json()
    assert client.post(f"/api/images/{iid}/detect", json={"class_ids": [other["classes"][0]["id"]]}).status_code == 422
    # the previous run's pending boxes were replaced
    open_now = client.get(f"/api/images/{iid}/detections").json()
    assert {d["run_uid"] for d in open_now} <= {r["run_uid"]}

    # outline a box with (fake) SAM, refine, accept -> the detection is accepted with the annotation
    from app import sam_service

    def fake_predict(key, get_rgb, points, labels, box, parent_uid):
        m = np.zeros((100, 200), bool)
        m[20:60, 30:90] = True
        return {"mask": m, "score": 0.9, "logits": np.zeros((256, 256), np.float32), "embed_ms": 1.0,
                "infer_ms": 1.0, "cached": True, "settings": {}}
    monkeypatch.setattr(sam_service.sam, "predict", fake_predict)
    d = r["detections"][0] if r["detections"] else client.post(
        f"/api/images/{iid}/detect", json={"threshold": 0.05}).json()["detections"][0]
    x, y, w, h = d["box"]
    s1 = client.post(f"/api/images/{iid}/sam", json={"box": [x, y, x + w, y + h], "detection_uid": d["uid"]}).json()
    s2 = client.post(f"/api/images/{iid}/sam", json={"box": [x, y, x + w, y + h], "points": [[50, 40]], "labels": [1],
                                                    "parent_uid": s1["uid"], "detection_uid": d["uid"]}).json()
    a = {"uid": uid(), "class_id": d["class_id"], "kind": "mask", "rle": s2["rle"], "origin": "sam",
         "suggestion_uid": s2["uid"]}
    assert put(client, iid, [a]).status_code == 200
    client.post(f"/api/suggestions/{s2['uid']}/decision", json={"decision": "accepted", "annotation_uid": a["uid"]})
    rows = {x["uid"]: x for x in client.get(f"/api/images/{iid}/detections?status=all").json()}
    assert rows[d["uid"]]["status"] == "accepted" and rows[d["uid"]]["annotation_uid"] == a["uid"]
    assert rows[d["uid"]]["suggestion_uid"] == s2["uid"]
    # a decided box cannot be outlined again; another one can be rejected
    assert client.post(f"/api/images/{iid}/sam", json={"box": [x, y, x + w, y + h],
                                                       "detection_uid": d["uid"]}).status_code == 409
    rest = [x for x in client.get(f"/api/images/{iid}/detections").json() if x["uid"] != d["uid"]]
    if rest:
        assert client.post(f"/api/detections/{rest[0]['uid']}/decision", json={"decision": "rejected"}).json()[
            "status"] == "rejected"
        assert client.post(f"/api/detections/{rest[0]['uid']}/decision",
                           json={"decision": "rejected"}).status_code == 409


@pytest.mark.skipif(not HAS_TRANSFORMERS, reason="transformers not installed")
def test_manual_trials_cannot_use_any_model(client, tiny_detector):
    p, (iid,) = setup_project(client)
    client.post("/api/trials", json={"uid": "trialman01", "project_id": p["id"], "participant": "P01", "mode": "manual"})
    r = client.post(f"/api/images/{iid}/detect", json={"trial_uid": "trialman01"})
    assert r.status_code == 403
    r = client.post(f"/api/images/{iid}/sam", json={"points": [[5, 5]], "labels": [1], "trial_uid": "trialman01"})
    assert r.status_code == 403
    client.post("/api/trials", json={"uid": "trialass01", "project_id": p["id"], "participant": "P01",
                                     "mode": "assisted"})
    r = client.post(f"/api/images/{iid}/detect", json={"trial_uid": "trialass01", "threshold": 0.05})
    assert r.status_code == 200


def test_missing_detector_is_a_clear_503(client, monkeypatch, tmp_path):
    import app.main as main
    monkeypatch.setattr(main, "detector", D.GroundingDinoService(tmp_path / "nothing", "cpu"))
    p, (iid,) = setup_project(client)
    r = client.post(f"/api/images/{iid}/detect", json={})
    assert r.status_code == 503 and "download_grounding_dino" in r.json()["detail"]
    assert client.get("/api/detector").json()["present"] is False
