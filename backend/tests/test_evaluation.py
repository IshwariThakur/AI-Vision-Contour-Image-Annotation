import numpy as np

from evaluation.annotation_quality import box_iou, greedy_match, prf
from evaluation.effort_report import task_metrics
from evaluation.prompted_sam import interior_point


def ev(ts, kind, **payload):
    return {"ts": ts, "kind": kind, "payload": payload or None}


def test_effort_excludes_pause_hidden_and_idle():
    events = [
        ev(0, "task_start"),
        ev(2, "pointer_down"), ev(3, "sam_request"), ev(4, "sam_response", client_ms=800),
        ev(5, "suggestion_accept"), ev(6, "ann_create", origin="sam"),
        ev(10, "pause"), ev(610, "resume"),                       # 600 s lunch: excluded
        ev(612, "visibility_hidden"), ev(712, "visibility_visible"),  # 100 s other tab: excluded
        ev(800, "pointer_down"),                                  # 88 s gap, idle 60 -> 28 s excess
        ev(801, "ann_create", origin="manual"),
        ev(805, "task_complete", n_annotations=2),
    ]
    m = task_metrics(events, idle=60)
    assert m["total_s"] == 805
    assert m["paused_s"] == 600 and m["hidden_s"] == 100 and m["idle_excess_s"] == 28
    assert m["active_s"] == 805 - 600 - 100 - 28
    assert m["model_wait_s"] == 1 and m["model_wait_client_s"] == 0.8
    assert m["created_sam"] == 1 and m["created_manual"] == 1
    assert m["objects"] == 2 and m["clicks"] == 2


def test_time_between_visits_is_not_counted():
    events = [
        ev(0, "task_start"), ev(5, "pointer_down"), ev(10, "task_leave"),   # 10 s, then another image
        ev(500, "task_start"), ev(503, "pointer_down"), ev(510, "task_complete", n_annotations=1),  # 10 s
        ev(900, "task_start"), ev(905, "task_leave"),                         # looked again after Done
    ]
    m = task_metrics(events, idle=60)
    assert m["visits"] == 2 and m["total_s"] == 20 and m["active_s"] == 20 and m["clicks"] == 2


def test_model_waiting_counts_as_task_time():
    # 20 s of work, then 90 s waiting for a slow model, no break: 110 s, not 80
    events = [ev(0, "task_start"), ev(5, "pointer_down"), ev(10, "pointer_down"), ev(20, "sam_request"),
              ev(110, "sam_response", client_ms=90000), ev(110, "suggestion_accept"),
              ev(110, "task_complete", n_annotations=1)]
    m = task_metrics(events, idle=60)
    assert m["total_s"] == 110 and m["active_s"] == 110 and m["idle_excess_s"] == 0
    assert m["model_wait_s"] == 90


def test_switching_tab_while_waiting_is_still_waiting():
    events = [ev(0, "task_start"), ev(20, "sam_request"), ev(30, "visibility_hidden"),
              ev(100, "visibility_visible"), ev(110, "sam_response", client_ms=90000),
              ev(110, "task_complete", n_annotations=1)]
    m = task_metrics(events, idle=60)
    assert m["hidden_s"] == 0 and m["active_s"] == 110 and m["model_wait_s"] == 90


def test_explicit_pause_during_waiting_is_a_break():
    events = [ev(0, "task_start"), ev(20, "sam_request"), ev(30, "pause"), ev(100, "resume"),
              ev(110, "sam_response", client_ms=90000), ev(110, "task_complete", n_annotations=1)]
    m = task_metrics(events, idle=60)
    assert m["paused_s"] == 70 and m["active_s"] == 40 and m["model_wait_s"] == 20


def test_f1_is_zero_without_matches_and_undefined_only_without_objects():
    assert prf(0, 1, 1)["f1"] == 0 and prf(0, 1, 1)["precision"] == 0 and prf(0, 1, 1)["recall"] == 0
    assert prf(0, 0, 3)["f1"] == 0 and prf(0, 0, 3)["precision"] is None
    assert prf(0, 2, 0)["f1"] == 0 and prf(0, 2, 0)["recall"] is None
    assert prf(0, 0, 0)["f1"] is None
    assert abs(prf(2, 1, 1)["f1"] - 2 / 3) < 1e-9


def test_object_finder_waiting_counts_and_box_decisions():
    events = [ev(0, "task_start"), ev(2, "detect_request"), ev(80, "detect_response", client_ms=78000, n_boxes=3),
              ev(81, "sam_request"), ev(83, "sam_response", client_ms=2000),
              ev(84, "suggestion_accept", detection_uid="d1"), ev(85, "detection_reject"),
              ev(86, "task_complete", n_annotations=1)]
    m = task_metrics(events, idle=60)
    assert m["active_s"] == 86 and m["idle_excess_s"] == 0          # 78 s finder wait is not idle time
    assert m["model_wait_s"] == 80 and m["model_wait_client_s"] == 80
    assert (m["detect_requests"], m["boxes_found"], m["boxes_accepted"], m["boxes_rejected"]) == (1, 3, 1, 1)


def test_incomplete_task():
    assert task_metrics([ev(0, "task_start"), ev(5, "pointer_down")], 60)["complete"] is False


def test_matching_and_interior_point():
    assert box_iou([0, 0, 10, 10], [5, 0, 10, 10]) == 50 / 150
    matches = greedy_match([1, 2], [1, 3], lambda p, r: 1.0 if p == r else 0.0, 0.5)
    assert matches == [(0, 0, 1.0)]
    m = np.zeros((20, 20), bool)
    m[5:15, 2:8] = True
    x, y = interior_point(m)
    assert 4 <= x <= 6 and 9 <= y <= 11


def test_detector_benchmark_matching_and_ap():
    from evaluation.detector_benchmark import average_precision, match
    refs = [{"cat": "cup", "box": (0, 0, 10, 10), "crowd": False},
            {"cat": "cup", "box": (20, 0, 30, 10), "crowd": False},
            {"cat": "person", "box": (50, 50, 90, 90), "crowd": True}]
    dets = [{"label": "cup", "box": (0, 0, 10, 11), "score": 0.9},       # correct
            {"label": "cup", "box": (0, 0, 10, 10), "score": 0.8},       # duplicate of a matched ref -> wrong
            {"label": "spoon", "box": (20, 0, 30, 10), "score": 0.7},    # wrong category -> wrong
            {"label": "person", "box": (50, 50, 90, 90), "score": 0.6}]  # on a crowd region -> ignored
    m = {(d["label"], d["score"]): d for d in match(dets, refs)}
    assert m[("cup", 0.9)]["correct"] and not m[("cup", 0.8)]["correct"]
    assert not m[("spoon", 0.7)]["correct"] and m[("person", 0.6)]["ignore"]
    assert average_precision([0.9, 0.8], [True, False], 2) == 0.5          # 1 of 2 found, at precision 1
    assert average_precision([0.9, 0.8], [True, True], 2) == 1.0
    assert average_precision([], [], 3) == 0.0 and average_precision([0.5], [False], 0) is None


def test_study_diagnosis_groups():
    import numpy as np
    from evaluation.study_diagnosis import classify

    def sq(x, y, s, cat):
        m = np.zeros((100, 100), bool)
        m[y:y + s, x:x + s] = True
        return {"cat": cat, "mask": m, "box": [x, y, s, s]}
    refs = [sq(0, 0, 20, "a"), sq(50, 50, 20, "b"), sq(0, 60, 20, "c"), sq(80, 0, 10, "d")]
    finals = [sq(0, 0, 20, "a"),        # match
              sq(50, 50, 20, "x"),      # right object, other label
              sq(0, 60, 40, "c"),       # same label, loose (IoU 0.5 > touch, < thr?) -> 400/800 = 0.5 -> match at thr 0.6
              sq(40, 5, 10, "e")]       # nothing there
    fg, rg, _, _ = classify(finals, refs, thr=0.6, touch=0.1)
    assert fg == ["match", "other_label", "loose_outline", "not_in_reference"]
    assert rg == ["match", "other_label", "loose_outline", "missed"]
