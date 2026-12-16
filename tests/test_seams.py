import numpy as np

from solar.seams import close_seams, push_to_black, trim_to_black


def _box(x0, x1, label="solar_panel"):
    o = {"label": label, "points": [[x0, 0.0], [x1, 0.0], [x1, 10.0], [x0, 10.0]]}
    if label == "hotspot":
        o["reason"] = "熱"
    return o


def test_close_seams_meets_at_the_midline_and_leaves_outer_edges():
    objs = [_box(0, 9), _box(10, 19, "hotspot")]  # a 1 px gap between x 9 and 10
    out, stats = close_seams(objs, np.ones((12, 24), bool))
    assert stats == {"edges": 2, "boxes": 2, "kept_invalid": 0}
    assert np.allclose(out[0]["points"], [[0, 0], [9.5, 0], [9.5, 10], [0, 10]])
    assert np.allclose(out[1]["points"], [[9.5, 0], [19, 0], [19, 10], [9.5, 10]])
    assert out[1]["label"] == "hotspot" and out[1]["reason"] == "熱"
    assert objs[0]["points"][1] == [9, 0.0]  # the input is not changed


def test_close_seams_keeps_black_seams_wide_gaps_and_overlaps():
    nonblack = np.ones((12, 24), bool)
    nonblack[:, 9] = False  # the gap's midline (x 9.5) is painted black: the answers' own seam
    out, stats = close_seams([_box(0, 8.5), _box(10.5, 19)], nonblack)
    assert stats["edges"] == 0 and out[0]["points"][1] == [8.5, 0.0]
    for a, b in ((_box(0, 9), _box(13, 19)), (_box(0, 10), _box(9, 19))):  # 4 px gap, overlap
        out, stats = close_seams([a, b], np.ones((12, 24), bool))
        assert stats["edges"] == 0 and out == [a, b]


def test_trim_pulls_a_side_on_a_black_line_back_and_leaves_the_rest():
    nonblack = np.ones((12, 24), bool)
    nonblack[:, 10] = False  # a 1 px black seam at x 10
    a, b = _box(0, 10), _box(11, 19, "hotspot")  # a's right side lies on the seam
    out, stats = trim_to_black([a, b], nonblack)
    assert stats == {"sides": 1, "boxes": 1, "kept_invalid": 0}
    assert np.allclose(out[0]["points"], [[0, 0], [9, 0], [9, 10], [0, 10]])
    assert out[1] == b and out[1]["reason"] == "熱"
    assert a["points"][1] == [10, 0.0]  # the input is not changed


def test_trim_moves_only_inward_and_at_most_its_limit():
    nonblack = np.ones((12, 24), bool)
    nonblack[:, 7:] = False  # black from x 7: the right side at 10 would move 3 px
    _, stats = trim_to_black([_box(0, 10)], nonblack)
    assert stats["sides"] == 0
    nonblack = np.ones((12, 24), bool)
    nonblack[:, 9] = False  # the line inside (x 9) is black too: not the last non-black line
    nonblack[:, 10] = False
    _, stats = trim_to_black([_box(0, 10)], nonblack)
    assert stats["sides"] == 0


def test_push_moves_a_side_on_the_last_non_black_line_out_onto_the_seam():
    nonblack = np.ones((12, 24), bool)
    nonblack[:, 10] = False  # a 1 px black seam at x 10
    a, b = _box(0, 9, "hotspot"), _box(11, 19)  # a ends on x 9, b starts on x 11
    out, stats = push_to_black([a, b], nonblack)
    assert stats == {"sides": 2, "boxes": 2, "kept_invalid": 0}
    assert np.allclose(out[0]["points"], [[0, 0], [10, 0], [10, 10], [0, 10]])
    assert np.allclose(out[1]["points"], [[10, 0], [19, 0], [19, 10], [10, 10]])
    assert out[0]["reason"] == "熱" and a["points"][1] == [9, 0.0]  # the input is not changed


def test_push_leaves_sides_already_on_black_or_with_no_black_outside():
    nonblack = np.ones((12, 24), bool)
    nonblack[:, 10] = False
    _, stats = push_to_black([_box(0, 10)], nonblack)  # already on the seam
    assert stats["sides"] == 0
    _, stats = push_to_black([_box(2, 8)], np.ones((12, 24), bool))  # nothing black around
    assert stats["sides"] == 0


def test_push_moves_only_the_sides_named():
    nonblack = np.ones((12, 24), bool)
    nonblack[:, 10] = False
    a, b = _box(0, 9), _box(11, 19)  # a's right side and b's left side face the seam
    out, stats = push_to_black([a, b], nonblack, sides=("right", "bottom"))
    assert stats["sides"] == 1
    assert np.allclose(out[0]["points"], [[0, 0], [10, 0], [10, 10], [0, 10]])
    assert out[1] == b


def test_push_targets_move_each_side_to_its_offset_inward_or_outward():
    nonblack = np.zeros((12, 24), bool)
    nonblack[:, 11:20] = True  # the panel's pixels: columns 11-19, black outside
    box = _box(11, 19)  # sides on the first / last non-black column
    tg = {"left": -0.31, "right": 0.47, "top": -0.26, "bottom": 0.7}
    out, stats = push_to_black([box], nonblack, targets=tg)
    p = np.array(out[0]["points"])
    assert np.isclose(p[:, 0].min(), 11.31) and np.isclose(p[:, 0].max(), 19.47)
    assert stats["sides"] == 2  # top and bottom are at the image border rows: not black outside
