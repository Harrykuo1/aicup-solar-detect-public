import numpy as np
import pytest

from solar.evaluate import EvalConfig, evaluate, to_polygon
from solar.text_metric import char_f1_scorer, exact_scorer


def sq(x0, y0, x1, y1):
    return [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]


def obj(label, pts, reason=None):
    return {"label": label, "points": pts, "reason": reason}


GT = {
    "a": [
        obj("solar_panel", sq(0, 0, 10, 10)),
        obj("solar_panel", sq(20, 0, 30, 10)),
        obj("crack", sq(40, 0, 50, 10), "面板破裂"),
    ],
    "b": [obj("hotspot", sq(0, 0, 10, 10), "內部隱裂"), obj("solar_panel", sq(20, 0, 30, 10))],
}


@pytest.mark.parametrize("credit", ["binary", "iou", "tiou_simple", "tiou_paper"])
@pytest.mark.parametrize("aggregate", ["pooled", "macro"])
@pytest.mark.parametrize("text", ["matched_mean", "f1"])
def test_perfect_prediction_scores_one(credit, aggregate, text):
    cfg = EvalConfig(credit=credit, aggregate=aggregate, text=text)
    res = evaluate(GT, GT, cfg, exact_scorer)
    assert res["loc"] == pytest.approx(1.0)
    assert res["text"] == pytest.approx(1.0)
    assert res["score"] == pytest.approx(1.0)


def test_empty_prediction_scores_zero():
    res = evaluate(GT, {}, EvalConfig(), exact_scorer)
    assert res["loc"] == 0.0 and res["text"] == 0.0 and res["score"] == 0.0


def test_unknown_key_is_an_error():
    with pytest.raises(KeyError):
        evaluate(GT, {"zzz": []})


def test_hand_computed_tiou_for_a_wide_box():
    gt = {"a": [obj("solar_panel", sq(0, 0, 10, 10))]}
    pred = {"a": [obj("solar_panel", sq(0, 0, 11, 10))]}  # 10% too wide, covers the panel
    iou = 100 / 110
    res = evaluate(gt, pred, EvalConfig(credit="tiou_simple"))
    pc = res["per_class"]["solar_panel"]
    assert pc["recall"] == pytest.approx(iou * 1.0)
    assert pc["precision"] == pytest.approx(iou * 100 / 110)
    # the paper reading only charges spill onto other objects: background spill is free
    res = evaluate(gt, pred, EvalConfig(credit="tiou_paper"))
    assert res["per_class"]["solar_panel"]["precision"] == pytest.approx(iou)


def test_tiou_paper_charges_spill_onto_a_neighbour():
    gt = {"a": [obj("solar_panel", sq(0, 0, 10, 10)), obj("solar_panel", sq(10, 0, 20, 10))]}
    pred = {"a": [obj("solar_panel", sq(0, 0, 11, 10))]}  # 1 unit wide onto the neighbour
    iou = 100 / 110
    res = evaluate(gt, pred, EvalConfig(credit="tiou_paper"))
    assert res["per_class"]["solar_panel"]["precision"] == pytest.approx(iou * (1 - 10 / 110))


def test_low_overlap_is_not_matched():
    gt = {"a": [obj("solar_panel", sq(0, 0, 10, 10))]}
    pred = {"a": [obj("solar_panel", sq(5, 0, 15, 10))]}  # IoU 1/3
    assert evaluate(gt, pred, EvalConfig(credit="binary"))["loc"] == 0.0


def test_pooled_and_macro_differ_when_a_crack_is_called_normal():
    pred = {
        "a": [
            obj("solar_panel", sq(0, 0, 10, 10)),
            obj("solar_panel", sq(20, 0, 30, 10)),
            obj("solar_panel", sq(40, 0, 50, 10)),
        ]
    }
    gt = {"a": GT["a"]}
    pooled = evaluate(gt, pred, EvalConfig(credit="binary", aggregate="pooled"))
    macro = evaluate(gt, pred, EvalConfig(credit="binary", aggregate="macro"))
    assert pooled["loc"] == pytest.approx(2 / 3)
    # solar_panel: P 2/3, R 1 -> F1 0.8; crack: F1 0; hotspot absent from both sides
    assert macro["loc"] == pytest.approx(0.4)


def test_text_modes_treat_a_missed_anomaly_differently():
    pred = {"a": GT["a"], "b": [GT["b"][1]]}  # the hotspot is missed
    mean = evaluate(GT, pred, EvalConfig(text="matched_mean"), exact_scorer)
    f1 = evaluate(GT, pred, EvalConfig(text="f1"), exact_scorer)
    assert mean["text"] == pytest.approx(1.0)
    assert f1["text"] == pytest.approx(2 * 1.0 * 0.5 / 1.5)


def test_blank_reason_scores_zero():
    pred = {"a": [obj("crack", sq(40, 0, 50, 10), "  ")]}
    res = evaluate({"a": GT["a"]}, pred, EvalConfig(), exact_scorer)
    assert res["text"] == 0.0


def test_two_points_mean_a_rectangle_and_bad_polygons_do_not_crash():
    assert to_polygon([[0, 0], [10, 5]]).area == pytest.approx(50)
    assert to_polygon([[0, 0], [10, 10], [10, 0], [0, 10]]).area == pytest.approx(50)  # bow tie
    assert to_polygon([[0, 0], [1, 1], [2, 2]]) is None  # zero area
    gt = {"a": [obj("solar_panel", sq(0, 0, 10, 10))]}
    pred = {"a": [obj("solar_panel", [[0, 0], [1, 1], [2, 2]])]}
    res = evaluate(gt, pred)
    assert res["per_class"]["solar_panel"]["n_pred"] == 1  # still counts against precision
    assert res["loc"] == 0.0


def test_greedy_and_hungarian_agree_on_clear_cases():
    pred = {k: [dict(o) for o in v] for k, v in GT.items()}
    for m in ("greedy", "hungarian"):
        assert evaluate(GT, pred, EvalConfig(matching=m))["loc"] == pytest.approx(1.0)


def test_char_f1_scorer():
    assert char_f1_scorer(["面板破裂"], ["面板破裂"]) == [1.0]
    assert char_f1_scorer(["abc"], ["xyz"]) == [0.0]
    assert 0 < char_f1_scorer(["面板破裂"], ["模組破裂"])[0] < 1


def test_reference_config_scores_perfect_answers_one():
    from solar.evaluate import REFERENCE

    gt = {"a": [obj("solar_panel", sq(0, 0, 10, 10)), obj("solar_panel", sq(9, 0, 20, 10))]}
    assert evaluate(gt, gt, REFERENCE)["loc"] == pytest.approx(1.0)  # overlapping truth
    assert evaluate(gt, gt, EvalConfig(credit="tiou_paper"))["loc"] < 1.0


def test_hungarian_count_prefers_more_pairs():
    from solar.evaluate import _match

    iou = np.array([[0.99, 0.5, 0.0], [0.0, 0.99, 0.5], [0.5, 0.0, 0.0]])
    assert len(_match(iou, EvalConfig(matching="hungarian"))) == 2
    assert len(_match(iou, EvalConfig(matching="hungarian_count"))) == 3


def test_index_matching_takes_the_first_prediction_in_order():
    from solar.evaluate import _match

    iou = np.array([[0.6, 0.9]])
    assert _match(iou, EvalConfig(matching="index")) == [(0, 0)]
    assert _match(iou, EvalConfig(matching="greedy")) == [(0, 1)]
    assert _match(np.array([[0.5]]), EvalConfig(match_strict=True)) == []


def test_macro_modality_and_image_mean():
    gt = {
        "x/EO/image/1.jpg": [
            obj("solar_panel", sq(0, 0, 10, 10)),
            obj("crack", sq(20, 0, 30, 10), "r"),
        ],
        "x/IR/image/1.jpg": [obj("solar_panel", sq(0, 0, 10, 10))],
    }
    pred = {"x/EO/image/1.jpg": [obj("solar_panel", sq(0, 0, 10, 10))], "x/IR/image/1.jpg": []}
    cfg = {"credit": "binary"}
    # cells: EO panel 1.0, EO crack 0, IR panel 0 -> 1/3
    assert evaluate(gt, pred, EvalConfig(aggregate="macro_modality", **cfg))[
        "loc"
    ] == pytest.approx(1 / 3)
    # images: EO pooled P 1 R 0.5 -> 2/3; IR 0 -> mean 1/3
    assert evaluate(gt, pred, EvalConfig(aggregate="image_mean", **cfg))["loc"] == pytest.approx(
        1 / 3
    )


def test_ref_agg_mean_and_truncate():
    gt = {"a": [obj("crack", sq(0, 0, 10, 10), ["面板破裂", "完全不同"])]}
    pred = {"a": [obj("crack", sq(0.9, 0.9, 10.9, 10.9), "面板破裂")]}
    assert evaluate(gt, pred, EvalConfig(ref_agg="max"), exact_scorer)["text"] == pytest.approx(1.0)
    assert evaluate(gt, pred, EvalConfig(ref_agg="mean"), exact_scorer)["text"] == pytest.approx(
        0.5
    )
    r = evaluate(gt, pred, EvalConfig(credit="iou", truncate=True))
    assert r["per_class"]["crack"]["precision"] == pytest.approx(1.0)  # 0.9 -> 0


def test_to_polygon_keeps_polygons_nested_in_a_collection():
    import shapely

    from solar.evaluate import to_polygon

    # two squares joined by a spike: make_valid gives GeometryCollection(MultiPolygon, LineString)
    pts = [[0, 0], [10, 0], [10, 10], [0, 10], [0, 5], [-5, 5], [0, 5], [0, 0]]
    pts += [[20, 0], [30, 0], [30, 10], [20, 10], [20, 0], [0, 0]]
    repaired = shapely.make_valid(shapely.Polygon(pts))
    assert repaired.geom_type == "GeometryCollection"
    assert any(g.geom_type == "MultiPolygon" for g in repaired.geoms)
    g = to_polygon(pts)
    assert g is not None and abs(g.area - 200) < 1e-6
