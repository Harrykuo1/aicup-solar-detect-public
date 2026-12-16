import pytest
from shapely.geometry import Polygon

from solar.postprocess import reduce_to_quad, select, shape


def test_reduce_to_quad_keeps_a_trapezoid_from_a_noisy_outline():
    outline = [[0, 0], [5, 0.2], [10, 0], [12, 10], [6, 10.1], [-2, 10]]
    quad = reduce_to_quad(outline)
    assert len(quad) == 4
    assert Polygon(quad).area == pytest.approx(Polygon(outline).convex_hull.area, rel=0.03)


def test_shape_modes():
    pts = [[0, 0], [10, 0], [10, 5], [0, 5]]
    for mode in ("contour", "minrect", "quad"):
        assert Polygon(shape(pts, mode)).area == pytest.approx(50)


def test_select_thresholds_and_anomaly_wins_overlap():
    sq = [[0, 0], [10, 0], [10, 10], [0, 10]]
    raw = [
        {"label": "solar_panel", "conf": 0.9, "points": sq},
        {"label": "crack", "conf": 0.4, "points": [[0.5, 0], [10, 0], [10, 10], [0.5, 10]]},
        {"label": "solar_panel", "conf": 0.2, "points": [[20, 0], [30, 0], [30, 10], [20, 10]]},
    ]
    out = select(raw, {"solar_panel": 0.5, "crack": 0.3}, reasons={"crack": "破裂"})
    assert [o["label"] for o in out] == ["crack"]
    assert out[0]["reason"] == "破裂"
    out = select(raw, {"solar_panel": 0.5, "crack": 0.5})
    assert [o["label"] for o in out] == ["solar_panel"]
    assert "reason" not in out[0]


def test_transfer_labels_moves_anomalies_to_the_overlapping_panel():
    from solar.postprocess import transfer_labels

    pred = {
        "a": [
            {"label": "solar_panel", "points": [[0, 0], [10, 0], [10, 10], [0, 10]]},
            {"label": "crack", "points": [[20, 0], [30, 0], [30, 10], [20, 10]], "reason": "x"},
        ],
        "b": [],
    }
    source = {
        "a": [
            {"label": "crack", "points": [[1, 0], [11, 0], [11, 10], [1, 10]]},
            {"label": "solar_panel", "points": [[20, 0], [30, 0], [30, 10], [20, 10]]},
            {"label": "crack", "points": [[50, 50], [60, 50], [60, 60], [50, 60]]},
        ],
        "b": [{"label": "hotspot", "points": [[0, 0], [5, 0], [5, 5], [0, 5]]}],
    }
    counts = transfer_labels(pred, source, {"crack": "R"})
    assert [o["label"] for o in pred["a"]] == ["crack", "solar_panel"]
    assert pred["a"][0]["reason"] == "R"
    assert "reason" not in pred["a"][1]
    assert counts == {"transferred": 1, "unmatched": 2}


def test_transfer_labels_only_the_listed_labels():
    from solar.postprocess import transfer_labels

    box = [[0, 0], [10, 0], [10, 10], [0, 10]]
    pred = {"a": [{"label": "solar_panel", "points": box}]}
    source = {"a": [{"label": "hotspot", "points": box}]}
    counts = transfer_labels(pred, source, {}, labels=("crack",))
    assert pred["a"][0]["label"] == "solar_panel"
    assert counts == {"transferred": 0, "unmatched": 0}


def test_keep_labels_equals_transfer_from_the_same_objects():
    import copy

    from solar.postprocess import keep_labels, transfer_labels

    box = lambda x: [[x, 0], [x + 10, 0], [x + 10, 10], [x, 10]]
    pred = {
        "eo": [
            {"label": "crack", "points": box(0), "reason": "old"},
            {"label": "solar_panel", "points": box(20)},
        ],
        "ir": [{"label": "hotspot", "points": box(0), "reason": "h"}],
    }
    source = copy.deepcopy(pred)
    reasons = {"crack": "C", "hotspot": "H"}
    a, b = copy.deepcopy(pred), copy.deepcopy(pred)
    transfer_labels(a, source, reasons, labels=("crack",))
    counts = keep_labels(b, reasons, ("crack",))
    assert a == b
    assert [list(o) for o in a["eo"]] == [list(o) for o in b["eo"]]  # key order too
    assert b["eo"][0] == {"label": "crack", "points": box(0), "reason": "C"}
    assert b["ir"][0]["label"] == "solar_panel" and "reason" not in b["ir"][0]
    assert counts == {"kept": 1}


def test_sample_style_quads_clockwise_normals_first():
    from solar.postprocess import sample_style

    crack = {
        "label": "crack",
        "points": [[30, 0], [20, 0], [20, 10], [25, 12], [30, 10]],
        "reason": "r",
    }
    panel = {"label": "solar_panel", "points": [[10, 10], [0, 10], [0, 0], [10, 0]]}
    out = sample_style([crack, panel])
    assert [o["label"] for o in out] == ["solar_panel", "crack"]
    assert out[0]["points"] == [[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0]]
    assert len(out[1]["points"]) == 4 and out[1]["reason"] == "r"
    assert out[1]["points"][0] == [20.0, 0.0]


def test_dedupe_same_class_drops_the_smaller_duplicate():
    from solar.postprocess import dedupe_same_class

    big = {"label": "crack", "points": [[0, 0], [10, 0], [10, 10], [0, 10]], "reason": "a"}
    small = {"label": "crack", "points": [[0, 0], [8, 0], [8, 10], [0, 10]], "reason": "a"}
    other = {"label": "crack", "points": [[20, 0], [30, 0], [30, 10], [20, 10]], "reason": "a"}
    normal = {"label": "solar_panel", "points": [[0, 0], [9, 0], [9, 10], [0, 10]]}
    out = dedupe_same_class([small, normal, big, other])
    assert out == [normal, big, other]


def test_distinct_reasons_per_image_and_label():
    from solar.postprocess import distinct_reasons

    box = [[0, 0], [1, 0], [1, 1]]
    objs = [
        {"label": "solar_panel", "points": box},
        {"label": "hotspot", "points": box, "reason": "x"},
        {"label": "hotspot", "points": box, "reason": "x"},
        {"label": "crack", "points": box, "reason": "y"},
    ]
    out = distinct_reasons(objs, {"hotspot": ["h1", "h2"], "crack": ["c1"]})
    assert [o.get("reason") for o in out] == [None, "h1", "h2", "c1"]


def test_distinct_reasons_keeps_parent_sentences_and_fills_new_ones():
    from solar.postprocess import distinct_reasons

    sq = [[[i, 0], [i + 1, 0], [i + 1, 1], [i, 1]] for i in range(0, 40, 10)]
    ranked = {"hotspot": ["a", "b", "c", "d"], "crack": ["x"]}
    parent = [
        {"label": "hotspot", "points": sq[0], "reason": "c"},
        {"label": "hotspot", "points": sq[1], "reason": "a"},
    ]
    objs = [
        {"label": "solar_panel", "points": sq[3]},
        {"label": "hotspot", "points": sq[2]},  # new
        {"label": "hotspot", "points": sq[1]},  # kept: "a"
        {"label": "hotspot", "points": sq[0]},  # kept: "c"
    ]
    out = distinct_reasons(objs, ranked, parent)
    assert [o.get("reason") for o in out] == [None, "b", "a", "c"]
    plain = distinct_reasons(objs, ranked)
    assert [o.get("reason") for o in plain] == [None, "a", "b", "c"]
    with pytest.raises(ValueError):
        distinct_reasons(objs * 2, ranked)


def test_same_reason_repeats_the_best_sentence():
    from solar.postprocess import same_reason

    box = [[0, 0], [1, 0], [1, 1]]
    objs = [
        {"label": "solar_panel", "points": box},
        {"label": "hotspot", "points": box, "reason": "x"},
        {"label": "hotspot", "points": box},
        {"label": "crack", "points": box},
    ]
    out = same_reason(objs, {"hotspot": ["h1", "h2"], "crack": ["c1"]})
    assert [o.get("reason") for o in out] == [None, "h1", "h1", "c1"]
    assert objs[1]["reason"] == "x"  # the input is left alone


def test_fit_quad_edges_restores_the_cut_corners_of_a_rectangle():
    from solar.postprocess import clockwise_from_top_left, fit_quad_edges, reduce_to_quad

    # the pixel outline of a 30 x 20 rectangle with one corner rounded off by a staircase
    outline = [[0, 0], [30, 0], [30, 17], [29, 18], [28, 19], [27, 20], [0, 20]]
    quad = clockwise_from_top_left(reduce_to_quad(outline))
    assert quad[2] == pytest.approx([27, 20])  # the reduction cuts the corner by 3 px
    fitted = clockwise_from_top_left(fit_quad_edges(outline, quad))
    assert fitted[2] == pytest.approx([30, 20], abs=0.6)  # most of it comes back
    assert fitted[0] == pytest.approx([0, 0], abs=0.3)
    # nothing to fit on a triangle; a quad that would move too far is kept
    tri = [[0, 0], [10, 0], [5, 8]]
    assert fit_quad_edges(tri, tri) == tri
    assert fit_quad_edges(outline, quad, cap=0.01) == quad


def test_sample_style_fit_edges_only_touches_outlines():
    from solar.postprocess import sample_style

    four = {"label": "solar_panel", "points": [[0, 0], [10, 0], [10, 10], [0, 10]]}
    outline = {
        "label": "solar_panel",
        "points": [[20, 0], [50, 0], [50, 17], [49, 18], [48, 19], [47, 20], [20, 20]],
    }
    plain = sample_style([four, outline])
    fitted = sample_style([four, outline], fit_edges=True)
    assert fitted[0] == plain[0]
    assert fitted[1]["points"] != plain[1]["points"]
    assert all(len(o["points"]) == 4 for o in fitted)


def test_sample_style_fit_labels_limits_the_fit_to_those_labels():
    from solar.postprocess import sample_style

    outline = [[20, 0], [50, 0], [50, 17], [49, 18], [48, 19], [47, 20], [20, 20]]
    panel = {"label": "solar_panel", "points": outline}
    crack = {"label": "crack", "points": [[x + 100, y] for x, y in outline]}
    plain = sample_style([panel, crack])
    fitted = sample_style([panel, crack], fit_edges=True, fit_labels=("crack",))
    assert fitted[0] == plain[0]  # the panel keeps the reduced quad
    assert fitted[1]["points"] != plain[1]["points"]  # the crack is refined
    assert fitted[1]["points"] == sample_style([crack], fit_edges=True)[0]["points"]
    assert sample_style([panel, crack], fit_labels=("crack",)) == plain  # needs fit_edges


def test_add_labels_from_adds_on_top_of_the_labels_there():
    from solar.postprocess import add_labels_from

    sq = [[[i * 10, 0], [i * 10 + 8, 0], [i * 10 + 8, 8], [i * 10, 8]] for i in range(3)]
    pred = {
        "e": [
            {"label": "crack", "points": sq[0], "reason": "old"},
            {"label": "solar_panel", "points": sq[1]},
            {"label": "solar_panel", "points": sq[2]},
        ]
    }
    source = {
        "e": [
            {"label": "crack", "conf": 0.9, "points": sq[0]},  # already a crack
            {"label": "crack", "conf": 0.5, "points": sq[1]},  # added
            {"label": "crack", "conf": 0.2, "points": sq[2]},  # below the confidence
            {"label": "solar_panel", "conf": 0.9, "points": sq[2]},  # not a listed label
        ]
    }
    counts = add_labels_from(pred, source, {"crack": "c"}, min_conf=0.4)
    assert [o["label"] for o in pred["e"]] == ["crack", "crack", "solar_panel"]
    assert pred["e"][0]["reason"] == "old" and pred["e"][1]["reason"] == "c"
    assert counts == {"added": 1, "already": 1, "unmatched": 0}


def test_drop_crack_images_is_seeded_eo_only_and_leaves_other_objects():
    from solar.postprocess import drop_crack_images

    sq = [[0, 0], [1, 0], [1, 1], [0, 1]]

    def pred():
        out = {
            f"t/EO/i/{i}.jpg": [
                {"label": "crack", "points": sq},
                {"label": "solar_panel", "points": sq},
            ]
            for i in range(10)
        }
        out["t/EO/i/none.jpg"] = [{"label": "solar_panel", "points": sq}]
        out["t/IR/i/0.jpg"] = [{"label": "crack", "points": sq}]  # not EO: never touched
        return out

    a, b = pred(), pred()
    pick = drop_crack_images(a, 0.5, seed=0)
    assert pick == drop_crack_images(b, 0.5, seed=0) and len(pick) == 5  # seeded, half
    for k in pick:
        assert [o["label"] for o in a[k]] == ["solar_panel"]
    kept = [k for k in a if k.startswith("t/EO/i/") and k not in pick and k != "t/EO/i/none.jpg"]
    assert all(any(o["label"] == "crack" for o in a[k]) for k in kept)
    assert a["t/IR/i/0.jpg"][0]["label"] == "crack"


def test_drop_low_conf_normals_keeps_hotspots_and_unmatched_panels():
    from solar.postprocess import drop_low_conf_normals

    def sq(x):
        return [[x, 0], [x + 10, 0], [x + 10, 10], [x, 10]]

    pred = {
        "test/IR/image/a.jpg": [
            {"label": "hotspot", "points": sq(0), "reason": "r"},  # low confidence, but hot
            {"label": "solar_panel", "points": sq(20)},  # only a weak detection: goes
            {"label": "solar_panel", "points": sq(40)},  # a weak and a strong one: stays
            {"label": "solar_panel", "points": sq(60)},  # no detection overlaps: stays
        ],
        "test/EO/image/a.jpg": [{"label": "solar_panel", "points": sq(20)}],  # other modality
    }
    raw = {
        "test/IR/image/a.jpg": [
            {"label": "solar_panel", "conf": 0.6, "points": sq(0)},
            {"label": "solar_panel", "conf": 0.55, "points": sq(20)},
            {"label": "solar_panel", "conf": 0.6, "points": sq(40)},
            {"label": "solar_panel", "conf": 0.9, "points": sq(41)},
        ],
        "test/EO/image/a.jpg": [{"label": "solar_panel", "conf": 0.1, "points": sq(20)}],
    }
    counts = drop_low_conf_normals(pred, raw, 0.8)
    assert counts == {"dropped": 1, "images": 1}
    xs = [o["points"][0][0] for o in pred["test/IR/image/a.jpg"]]
    assert xs == [0, 40, 60] and len(pred["test/EO/image/a.jpg"]) == 1


def test_nms_normals_keeps_the_more_confident_of_overlapping_normals():
    from solar.postprocess import nms_normals

    def box(x0, x1):
        return [[x0, 0], [x1, 0], [x1, 10], [x0, 10]]

    pred = {
        "test/IR/image/a.jpg": [
            {"label": "solar_panel", "points": box(0, 10)},  # confident
            {"label": "solar_panel", "points": box(2, 12)},  # its duplicate, weak: goes
            {"label": "hotspot", "points": box(1, 11), "reason": "r"},  # hotspots never compared
            {"label": "solar_panel", "points": box(30, 40)},  # alone: stays
        ]
    }
    raw = {
        "test/IR/image/a.jpg": [
            {"label": "solar_panel", "conf": 0.9, "points": box(0, 10)},
            {"label": "solar_panel", "conf": 0.4, "points": box(2, 12)},
            {"label": "solar_panel", "conf": 0.7, "points": box(30, 40)},
        ]
    }
    assert nms_normals(pred, raw, 0.3) == {"dropped": 1, "images": 1}
    xs = [(o["label"], o["points"][0][0]) for o in pred["test/IR/image/a.jpg"]]
    assert xs == [("solar_panel", 0), ("hotspot", 1), ("solar_panel", 30)]


def test_split_large_normals_cuts_a_sole_merged_box_and_keeps_the_rest():
    from solar.postprocess import split_large_normals

    def box(x0, x1):
        return [[x0, 0], [x1, 0], [x1, 10], [x0, 10]]

    objs = [{"label": "solar_panel", "points": box(20 * i, 20 * i + 18)} for i in range(5)]
    merged = {"label": "solar_panel", "points": box(100, 154)}  # three panels in one box
    covered = {"label": "solar_panel", "points": box(0, 38)}  # large, but over two kept boxes
    crack = {"label": "crack", "points": box(160, 214), "reason": "r"}
    out, n = split_large_normals([*objs, merged, covered, crack])
    assert n == 1
    pieces = [o for o in out if o["label"] == "solar_panel" and o["points"][0][0] >= 100]
    assert len(pieces) == 3 and all(len(o["points"]) == 4 for o in pieces)
    assert sum(Polygon(o["points"]).area for o in pieces) == pytest.approx(540)
    assert covered in out and crack in out  # a covered large box and anomalies stay
