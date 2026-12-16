import numpy as np
from PIL import Image

from solar.v2 import tracks as tr


def _sq(x0, y0, w=30, h=50):
    return [[x0, y0], [x0 + w, y0], [x0 + w, y0 + h], [x0, y0 + h]]


def test_ncc_finds_the_shift_between_two_crops_of_one_scene():
    rng = np.random.default_rng(0)
    scene = rng.standard_normal((80, 100)).astype(np.float32)
    ones = np.ones((48, 64), np.float32)
    frames = [
        (scene[0:48, 0:64], ones),
        (scene[6:54, 10:74], ones),  # frame_1(x) = frame_0(x + (6, 10))
        (rng.standard_normal((48, 64)).astype(np.float32), ones),  # another scene
    ]
    pairs = tr.frame_pairs(frames, workers=2)
    assert pairs[:, :2].tolist() == [[0, 1], [0, 2], [1, 2]]
    _, _, ncc, dy, dx = pairs[0]
    assert ncc > 0.99 and (dy, dx) == (6 * tr.DS, 10 * tr.DS)  # pixels: a point of 1 is at +u in 0
    assert pairs[1, 2] < 0.5 and pairs[2, 2] < 0.5


def test_small_overlaps_are_left_out():
    rng = np.random.default_rng(1)
    scene = rng.standard_normal((48, 200)).astype(np.float32)
    ones = np.ones((48, 64), np.float32)
    frames = [(scene[:, 0:64], ones), (scene[:, 56:120], ones)]  # 8 of 64 columns overlap
    _, _, ncc, _, dx = tr.frame_pairs(frames, workers=1)[0]
    assert ncc < 0.5 and dx != 56 * tr.DS


def _toy():
    """Four frames of three boxes in a row (30 px wide, so a third is 10 px)."""
    row = [_sq(0, 0), _sq(40, 0), _sq(80, 0)]
    keys = ["a", "b", "c", "d"]
    pairs = np.array(
        [
            [0, 1, 0.9, 0, 40],  # b's boxes sit 40 px right in a: b0 = a1, b1 = a2, b2 off a
            [0, 2, 0.4, 0, 0],  # aligned but under NCC_MIN
            [1, 2, 0.9, 0, 12],  # 12 px apart: more than a third of a box
            [0, 3, 0.7, 3, 0],  # 3 px apart: d = a
        ],
        float,
    )
    return keys, [row] * 4, pairs


def test_mutual_nearest_within_a_third_join_one_track():
    keys, polys, pairs = _toy()
    out = tr.link_tracks(keys, polys, pairs)
    want = [
        [("a", 0), ("d", 0)],
        [("a", 1), ("b", 0), ("d", 1)],
        [("a", 2), ("b", 1), ("d", 2)],
        [("b", 2)],
        [("c", 0)],
        [("c", 1)],
        [("c", 2)],
    ]
    assert out["members"] == want
    assert all(out["track"][m] == t for t, g in enumerate(want) for m in g)
    assert out["panel_px"] == [30.0, 50.0]
    s = out["stats"]
    assert (s["pairs_kept"], s["links"], s["tracks_multi"], s["boxes_in_multi"]) == (3, 5, 3, 8)
    assert s["tracks_two_in_one_frame"] == 0


def test_track_ids_do_not_depend_on_the_frame_order():
    keys, polys, pairs = _toy()
    order = [3, 1, 0, 2]
    new = {f: n for n, f in enumerate(order)}
    swapped = pairs.copy()
    swapped[:, 0] = [new[int(f)] for f in pairs[:, 0]]
    swapped[:, 1] = [new[int(f)] for f in pairs[:, 1]]
    out = tr.link_tracks([keys[f] for f in order], [polys[f] for f in order], swapped)
    assert out["track"] == tr.link_tracks(keys, polys, pairs)["track"]


def test_residual_frame_keeps_what_differs_per_panel():
    rng = np.random.default_rng(0)
    img = np.zeros((120, 600), np.float32)
    polys = []
    for c in range(8):
        x0 = 20 + 70 * c
        img[20:100, x0 : x0 + 60] = 100 + rng.normal(0, 2, (80, 60))
        img[30:40, x0 + 25 : x0 + 35] += 40  # the junction box every panel has: cancels
        polys.append(_sq(x0, 20, 60, 80))
    img[60:70, 20 + 70 * 5 + 10 : 20 + 70 * 5 + 20] += 40  # a spot on panel 5 only
    rgb = np.repeat(np.clip(img, 0, 255).astype(np.uint8)[:, :, None], 3, 2)
    x, m = tr.residual_frame(rgb, polys)
    assert x.shape == m.shape == (60, 300)
    y, xx = np.unravel_index(np.argmax(np.where(m > 0, x, -np.inf)), x.shape)
    assert 60 <= y * tr.DS < 70 and 20 + 70 * 5 + 10 <= xx * tr.DS < 20 + 70 * 5 + 20


def test_physical_panels_links_two_crops_of_one_colour_scene(tmp_path):
    """Two false-colour frames of one row of panels, the second 160 px (4 columns) to the right."""
    rng = np.random.default_rng(3)
    scene = np.zeros((180, 700), np.float32)
    for c in range(16):
        for y0 in (20, 100):
            x0 = 10 + 40 * c
            scene[y0 : y0 + 50, x0 : x0 + 30] = 110 + rng.normal(0, 3, (50, 30))
            by, bx = rng.integers(5, 40), rng.integers(4, 22)
            scene[y0 + by : y0 + by + 6, x0 + bx : x0 + bx + 5] += 60  # a spot of its own
    pred = {}
    for name, left in (("a", 0), ("b", 160)):
        v = np.clip(scene[:, left : left + 400], 0, 255)
        rgb = np.stack([v, np.where(v > 0, 255 - v, 0), np.where(v > 0, 60, 0)], 2)
        path = tmp_path / "test" / "IR" / "image" / f"{name}.png"
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(rgb.astype(np.uint8)).save(path)
        cols = [c for c in range(16) if 0 <= 10 + 40 * c - left and 40 + 40 * c - left <= 400]
        pred[f"test/IR/image/{name}.png"] = [
            {"label": "solar_panel", "points": _sq(10 + 40 * c - left, y0)}
            for c in cols
            for y0 in (20, 100)
        ]
    pred["test/EO/image/a.png"] = pred["test/IR/image/a.png"]  # not IR: no entry
    out = tr.physical_panels(pred, root=tmp_path, workers=1)
    ka, kb = "test/IR/image/a.png", "test/IR/image/b.png"
    assert out["keys"] == [ka, kb]
    _, _, ncc, dy, dx = out["pairs"][0]
    assert ncc > 0.5 and (dy, dx) == (0, 160)
    assert out["stats"]["tracks_multi"] == 12  # columns 4-9 of both rows
    for n, o in enumerate(pred[kb]):
        a_index = n + 8  # b's column c is a's column c + 4: 8 boxes further on in a's list
        assert (out["track"][(kb, n)] == out["track"].get((ka, a_index))) == (n < 12), (n, o)
