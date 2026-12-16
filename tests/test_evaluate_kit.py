"""`solar.evaluate.KIT` against the worked examples of the evaluation kit README (author-kit_1012,
sections 3.1, 5 and 7.5)."""

import pytest

from solar.evaluate import KIT, PLATFORM, evaluate, to_polygon
from solar.text_metric import exact_scorer


def sq(x0, y0, x1, y1):
    return [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]


def obj(label, pts, reason=None, **kw):
    return {"label": label, "points": pts, "reason": reason, **kw}


# section 5 worked example: one image, crack, GT A and B, predictions P1, P2, P3 in this order
GT5 = {"x": [obj("crack", sq(0, 0, 10, 10), "甲"), obj("crack", sq(20, 0, 30, 10), "乙")]}
P5 = [
    obj("crack", sq(0, 0, 10, 8), "甲"),
    obj("crack", sq(0, 0, 10, 5)),
    obj("crack", sq(5, 0, 30, 10)),
]


def test_section5_example():
    res = evaluate(GT5, {"x": P5}, KIT)
    c = res["per_class"]["crack"]
    assert c["recall"] == pytest.approx(0.52)
    assert c["precision"] == pytest.approx(1.12 / 3)
    assert c["f1"] == pytest.approx(0.4346, abs=5e-5)
    assert res["loc"] == pytest.approx(c["f1"])  # the only class with ground truth or predictions


def test_section5_invalid_polygon_counts_in_the_denominator():
    res = evaluate(GT5, {"x": [*P5, obj("crack", [[0, 0], [5, 5], [10, 10]])]}, KIT)
    c = res["per_class"]["crack"]
    assert c["precision"] == pytest.approx(0.28)
    assert c["f1"] == pytest.approx(0.364, abs=5e-4)


def test_duplicates_keep_the_best_then_the_earlier():
    gt = {"x": [obj("hotspot", sq(0, 0, 10, 10), "甲")]}
    same = [obj("hotspot", sq(0, 0, 10, 10)), obj("hotspot", sq(0, 0, 10, 10))]
    c = evaluate(gt, {"x": same}, KIT)["per_class"]["hotspot"]
    assert c["sum_p"] == pytest.approx(1.0) and c["n_pred"] == 2 and c["precision"] == 0.5
    assert c["recall"] == pytest.approx(1.0)


def test_figure_eight_is_repaired_by_buffer0():
    eight = [[0, 0], [10, 10], [10, 0], [0, 10]]
    assert to_polygon(eight, repair="buffer0").area == pytest.approx(25)
    assert to_polygon(eight).area == pytest.approx(50)  # make_valid keeps both loops


def test_perfect_answer_scores_one():
    gt = {
        "test/IR/image/a.jpg": [
            obj("solar_panel", sq(0, 0, 10, 10)),
            obj("hotspot", sq(20, 0, 30, 10), "內部隱裂"),
        ],
        "test/EO/image/a.jpg": [obj("crack", sq(0, 0, 10, 10), "面板破裂")],
    }
    res = evaluate(gt, gt, KIT, exact_scorer)
    assert res["loc"] == pytest.approx(1.0)
    assert res["text"] == pytest.approx(1.0) and res["text_raw"] == pytest.approx(1.0)


# section 7.5 worked example: GROUP_A has 4 ground truths, GROUP_B 2; the scores are given
def _text_case(s_b1, s_b2, b_iou_third=False):
    scores = {"a1": 0.80, "a2": 0.60, "b1": s_b1, "b2": s_b2}
    gts, preds = [], []
    layout = [("A", "a1"), ("A", "a2"), ("A", "a3"), ("A", "a4"), ("B", "b1"), ("B", "b2")]
    for n, (cat, name) in enumerate(layout):
        box = sq(20 * n, 0, 20 * n + 10, 10)
        gts.append(obj("hotspot", box, name, cat=cat))
        if name == "a3":
            preds.append(obj("hotspot", box, "　"))  # full-width space only: blank, s = 0
        elif name == "a4" or (b_iou_third and cat == "B"):
            preds.append(obj("hotspot", sq(20 * n + 5, 0, 20 * n + 15, 10), name))  # IoU 1/3
        else:
            preds.append(obj("hotspot", box, name))
    preds.append(obj("hotspot", sq(500, 0, 510, 10), "a1"))  # on no ground truth

    def scorer(cands, refs):
        return [scores[c] for c in cands]

    return evaluate({"x": gts}, {"x": preds}, KIT, scorer, category=lambda o: o["cat"])


def test_section75_case1():
    res = _text_case(0.70, 0.50)
    assert res["text_categories"]["A"] == pytest.approx(1.4 / 3)
    assert res["text_raw"] == pytest.approx(0.525, abs=1e-6)
    assert res["text"] == pytest.approx(0.5625, abs=1e-5)


def test_section75_case2_a_category_with_no_match():
    res = _text_case(0.70, 0.50, b_iou_third=True)
    assert res["text_categories"]["B"] is None and res["text"] == 0.0


def test_section75_case3_a_mean_at_or_below_zero():
    res = _text_case(0.10, -0.20)  # negative scores are kept, not clipped
    assert res["text_categories"]["B"] == pytest.approx(-0.05) and res["text"] == 0.0


def test_section75_case4_raw_at_or_below_030():
    res = _text_case(0.20, 0.20)
    assert res["text_raw"] == pytest.approx(0.28, abs=1e-6) and res["text"] == 0.0


def test_platform_is_unchanged_by_the_kit_options():
    assert PLATFORM.credit == "tiou_paper" and PLATFORM.repair == "make_valid"
