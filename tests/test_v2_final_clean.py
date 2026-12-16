"""The two last clean-ups of a submission."""

import pytest

from solar.v2.build import KEYS, STEPS, check_config, plan
from solar.v2.final_clean import dedupe_exact, drop_normals_on_anomalies, iou

SQ = [[0, 0], [10, 0], [10, 10], [0, 10]]


def box(label, pts, reason=None):
    o = {"label": label, "points": [list(p) for p in pts]}
    if reason:
        o["reason"] = reason
    return o


def test_dedupe_exact_keeps_first_copy_only():
    pred = {
        "a": [box("solar_panel", SQ), box("solar_panel", SQ[1:] + SQ[:1]), box("hotspot", SQ, "x")]
    }
    stats = dedupe_exact(pred)
    assert stats == {"dropped": 1, "images": 1}
    assert [o["label"] for o in pred["a"]] == ["solar_panel", "hotspot"]


def test_dedupe_exact_leaves_near_copies():
    moved = [[0, 0], [10, 0], [10, 10.5], [0, 10]]
    pred = {"a": [box("solar_panel", SQ), box("solar_panel", moved)]}
    assert dedupe_exact(pred) == {"dropped": 0, "images": 0}
    assert len(pred["a"]) == 2


def test_iou():
    assert iou(SQ, SQ) == pytest.approx(1.0)
    half = [[5, 0], [15, 0], [15, 10], [5, 10]]
    assert iou(SQ, half) == pytest.approx(50 / 150)


def test_page40_drops_normal_on_anomaly():
    shifted = [[2, 0], [12, 0], [12, 10], [2, 10]]  # IoU 80 / 120
    far = [[50, 50], [60, 50], [60, 60], [50, 60]]
    pred = {
        "test/IR/image/x.jpg": [
            box("solar_panel", shifted),
            box("solar_panel", far),
            box("hotspot", SQ, "r"),
        ],
        "test/EO/image/x.jpg": [
            box("solar_panel", SQ),
            box("crack", [[6, 0], [16, 0], [16, 10], [6, 10]], "c"),
        ],
    }
    stats = drop_normals_on_anomalies(pred, 0.5)
    assert stats == {"dropped": 1, "images": 1}
    assert [o["label"] for o in pred["test/IR/image/x.jpg"]] == ["solar_panel", "hotspot"]
    assert pred["test/IR/image/x.jpg"][0]["points"] == far
    assert len(pred["test/EO/image/x.jpg"]) == 2  # IoU 40 / 160 stays


def test_steps_are_off_by_default_and_ordered():
    assert STEPS.index("exact_dedupe") < STEPS.index("page40_drop") < STEPS.index("reasons")
    assert STEPS.index("ir_colour_sides") < STEPS.index("exact_dedupe")
    assert KEYS["page40_drop"] == {"iou"}
    cfg = {"predictions": {"EO": "e", "IR": "i"}, "thresholds": "t", "reasons": {"ranked": "r"}}
    assert "exact_dedupe" not in plan(cfg) and "page40_drop" not in plan(cfg)
    on = {**cfg, "exact_dedupe": True, "page40_drop": {"iou": 0.5}}
    assert plan(on)[-3:] == ["exact_dedupe", "page40_drop", "reasons"]
    with pytest.raises(ValueError):
        check_config({**cfg, "page40_drop": {}})
