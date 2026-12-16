from pathlib import Path

import numpy as np
from PIL import Image

import solar.hotblob2 as hb


def _panels(tmp_path, spot=None, warm=None, n=8):
    """A grey image of n panels on black; `spot`: index with a small hot spot; `warm`: index
    whose whole panel is brighter and noisier (as near the white end of a palette)."""
    rng = np.random.default_rng(0)
    img = np.zeros((120, 40 + 70 * n), np.float32)
    polys = []
    for i in range(n):
        x0 = 20 + 70 * i
        img[20:100, x0 : x0 + 60] = 100 + rng.normal(0, 2, (80, 60))
        if i == warm:
            img[20:100, x0 : x0 + 60] = 150 + rng.normal(0, 8, (80, 60))
        if i == spot:
            img[55:60, x0 + 28 : x0 + 33] += 30
        polys.append([[x0, 20], [x0 + 60, 20], [x0 + 60, 100], [x0, 100]])
    path = tmp_path / "a.png"
    Image.fromarray(np.clip(img, 0, 255).astype(np.uint8)).save(path)
    return path, polys


def test_spot_own_puts_a_small_spot_above_a_warm_noisy_panel(tmp_path):
    path, polys = _panels(tmp_path, spot=2, warm=5)
    z = hb.spot_own_scores(path, polys)
    assert int(np.nanargmax(z)) == 2
    assert z[2] > z[5]


def test_swap_keeps_the_strong_and_the_count(tmp_path, monkeypatch):
    v2 = np.array([9.0, 5.0, 4.5, 1.0, 0.5, 0.0])
    new = np.array([0.0, -1.0, 3.0, 6.0, 2.0, np.nan])
    monkeypatch.setattr(hb, "load_mask", lambda path: (None, True))
    monkeypatch.setattr(hb, "hot_scores_v2", lambda path, polys: v2)
    sq = [[[i, 0], [i + 1, 0], [i + 1, 1], [i, 1]] for i in range(6)]
    labels = ["hotspot", "hotspot", "hotspot", "solar_panel", "solar_panel", "solar_panel"]
    objs = [{"label": lab, "points": p} for lab, p in zip(labels, sq, strict=True)]
    for o in objs[:3]:
        o["reason"] = "r"
    pred = {"test/IR/image/a.jpg": objs, "test/EO/image/a.jpg": [dict(objs[0])]}
    counts = hb.swap_hot_panels(pred, tmp_path, lambda k, p, q: new, "r2", keep_above=7.5)
    got = [o["label"] for o in pred["test/IR/image/a.jpg"]]
    # panel 0 stays (v2 9 > 7.5); the other two places go to the best new scores: 3 and 2
    assert got == ["hotspot", "solar_panel", "hotspot", "hotspot", "solar_panel", "solar_panel"]
    assert pred["test/IR/image/a.jpg"][3]["reason"] == "r2"
    assert "reason" not in pred["test/IR/image/a.jpg"][1]
    assert pred["test/IR/image/a.jpg"][2]["reason"] == "r"  # kept panels keep their sentence
    assert pred["test/EO/image/a.jpg"][0]["label"] == "hotspot"  # EO untouched
    assert counts == {"images": 1, "kept": 1, "swapped": 1}
    monkeypatch.setattr(hb, "load_mask", lambda path: (None, False))  # grey: not swapped
    assert hb.swap_hot_panels(pred, tmp_path, lambda k, p, q: -new, "r2")["images"] == 0


def test_spot_own_ignores_a_dot_at_the_panel_end(tmp_path):
    path, polys = _panels(tmp_path, spot=2)
    img = np.asarray(Image.open(path)).astype(np.float32)
    x0 = 20 + 70 * 4  # a bright dot at the top end of upright panel 4 (where panels meet)
    img[25:29, x0 + 28 : x0 + 32] += 90
    Image.fromarray(np.clip(img, 0, 255).astype(np.uint8)).save(path)
    z = hb.spot_own_scores(path, polys)
    assert int(np.nanargmax(z)) == 2


def test_drop_keeps_the_strong_the_high_scores_and_cover(tmp_path, monkeypatch):
    v2 = np.array([9.0, 5.0, 4.5, 1.0])
    new = np.array([0.0, 4.0, 1.0, 9.0])
    monkeypatch.setattr(hb, "load_mask", lambda path: (None, True))
    monkeypatch.setattr(hb, "hot_scores_v2", lambda path, polys: v2)
    sq = [[[i, 0], [i + 1, 0], [i + 1, 1], [i, 1]] for i in range(4)]
    labels = ["hotspot", "hotspot", "hotspot", "solar_panel"]
    objs = [{"label": lab, "points": p, "reason": "r"} for lab, p in zip(labels, sq, strict=True)]
    pred = {"test/IR/image/a.jpg": objs}
    counts = hb.drop_hot_panels(pred, tmp_path, lambda k, p, q: new, 3.0)
    assert [o["label"] for o in objs] == ["hotspot", "hotspot", "solar_panel", "solar_panel"]
    assert "reason" not in objs[2]
    assert counts == {"images": 1, "dropped": 1, "kept_for_cover": 0}
    # an image whose hotspots would all go keeps its highest-v2 one
    objs2 = [{"label": "hotspot", "points": p, "reason": "r"} for p in sq[1:3]]
    monkeypatch.setattr(hb, "hot_scores_v2", lambda path, polys: np.array([5.0, 6.0]))
    pred = {"test/IR/image/b.jpg": objs2}
    counts = hb.drop_hot_panels(pred, tmp_path, lambda k, p, q: np.array([0.0, 0.0]), 3.0)
    assert [o["label"] for o in objs2] == ["solar_panel", "hotspot"]
    assert counts == {"images": 1, "dropped": 1, "kept_for_cover": 1}


def test_edge_peaks_finds_a_spot_on_the_top_long_side(tmp_path):
    path, polys = _panels(tmp_path)
    img = np.asarray(Image.open(path)).astype(np.float32)
    x0 = 20 + 70 * 1  # upright panels: the top long side of the patch is the right-hand side
    img[55:59, x0 + 54 : x0 + 58] += 60
    x0 = 20 + 70 * 3  # a spot in the middle of the panel
    img[55:59, x0 + 28 : x0 + 32] += 60
    Image.fromarray(np.clip(img, 0, 255).astype(np.uint8)).save(path)
    e = hb.edge_peaks(path, polys)
    assert e[1] and not e[3]


def test_add_edge_takes_only_the_band_and_the_edge(tmp_path, monkeypatch):
    v2 = np.array([5.0, 3.5, 3.5, 2.0])
    edge = np.array([True, True, False, True])
    monkeypatch.setattr(hb, "load_mask", lambda path: (None, True))
    monkeypatch.setattr(hb, "hot_scores_v2", lambda path, polys: v2)
    monkeypatch.setattr(hb, "edge_peaks", lambda path, polys: edge)
    sq = [[[i, 0], [i + 1, 0], [i + 1, 1], [i, 1]] for i in range(4)]
    objs = [{"label": "solar_panel", "points": p} for p in sq]
    objs[0]["label"] = "hotspot"
    counts = hb.add_edge_hot_panels({"test/IR/image/a.jpg": objs}, tmp_path, 3.0, 4.178, "r")
    assert [o["label"] for o in objs] == ["hotspot", "hotspot", "solar_panel", "solar_panel"]
    assert objs[1]["reason"] == "r"
    assert counts == {"images": 1, "added": 1}


def test_cover_all_gives_every_ir_image_one_hotspot(tmp_path):
    many_dir, few_dir = tmp_path / "t" / "IR" / "many", tmp_path / "t" / "IR" / "few"
    many_dir.mkdir(parents=True)
    few_dir.mkdir(parents=True)
    _, many = _panels(many_dir, spot=2, n=8)  # v2 can rank 8 panels
    _, few = _panels(few_dir, spot=1, n=2)  # 2 panels: no robust z, the raw spot decides
    covered = [{"label": "solar_panel", "points": p} for p in many]
    covered[5] = {"label": "hotspot", "points": many[5], "reason": "old"}
    pred = {
        "t/IR/many/a.png": [{"label": "solar_panel", "points": p} for p in many],
        "t/IR/few/a.png": [{"label": "solar_panel", "points": p} for p in few],
        "t/EO/many/a.png": [{"label": "solar_panel", "points": p} for p in many],
    }
    counts = hb.cover_all(pred, tmp_path, "r")
    assert counts == {"v2": 1, "spot": 1, "first": 0}
    assert [o["label"] for o in pred["t/IR/many/a.png"]].count("hotspot") == 1
    assert (
        pred["t/IR/many/a.png"][2]["label"] == "hotspot"
        and pred["t/IR/many/a.png"][2]["reason"] == "r"
    )
    assert pred["t/IR/few/a.png"][1]["label"] == "hotspot"
    assert all(o["label"] == "solar_panel" for o in pred["t/EO/many/a.png"])  # EO untouched
    already = {"t/IR/many/a.png": covered}
    assert hb.cover_all(already, tmp_path, "r") == {"v2": 0, "spot": 0, "first": 0}
    assert [o.get("reason") for o in covered if o["label"] == "hotspot"] == ["old"]


def test_drop_top_takes_the_strongest_colour_panel_only_when_another_stays(tmp_path, monkeypatch):
    v2 = np.array([9.0, 5.0, 1.0, 0.0])
    monkeypatch.setattr(hb, "hot_scores_v2", lambda path, polys: v2)
    sq = [[[i, 0], [i + 1, 0], [i + 1, 1], [i, 1]] for i in range(4)]

    def image(labels):
        objs = [{"label": lab, "points": p} for lab, p in zip(labels, sq, strict=True)]
        for o in objs:
            if o["label"] == "hotspot":
                o["reason"] = "r"
        return objs

    pred = {
        "t/IR/two/a.jpg": image(["hotspot", "hotspot", "solar_panel", "solar_panel"]),
        "t/IR/one/a.jpg": image(["hotspot", "solar_panel", "solar_panel", "solar_panel"]),
        "t/EO/two/a.jpg": image(["hotspot", "hotspot", "solar_panel", "solar_panel"]),
    }
    monkeypatch.setattr(hb, "load_mask", lambda path: (None, True))  # colour
    assert hb.drop_top_panels(pred, tmp_path, 7.5) == 1
    assert [o["label"] for o in pred["t/IR/two/a.jpg"]][:2] == ["solar_panel", "hotspot"]
    assert "reason" not in pred["t/IR/two/a.jpg"][0]
    assert pred["t/IR/one/a.jpg"][0]["label"] == "hotspot"  # the only hotspot stays
    assert pred["t/EO/two/a.jpg"][0]["label"] == "hotspot"  # EO untouched
    again = {"t/IR/x/a.jpg": image(["hotspot", "hotspot", "solar_panel", "solar_panel"])}
    assert hb.drop_top_panels(again, tmp_path, 10.0) == 0  # 9 is not above 10
    monkeypatch.setattr(hb, "load_mask", lambda path: (None, False))  # grey: untouched
    assert hb.drop_top_panels(again, tmp_path, 7.5) == 0


def test_cell_and_strip_scores_find_their_own_heat_shape(tmp_path):
    rng = np.random.default_rng(1)
    n = 8
    img = np.zeros((120, 40 + 70 * n), np.float32)
    polys = []
    for i in range(n):
        x0 = 20 + 70 * i
        img[20:100, x0 : x0 + 60] = 100 + rng.normal(0, 2, (80, 60))
        polys.append([[x0, 20], [x0 + 60, 20], [x0 + 60, 100], [x0, 100]])
    x2 = 20 + 70 * 2  # panel 2: one cell-sized hot square in the middle of a long side
    img[56:64, x2 + 4 : x2 + 12] += 40
    x5 = 20 + 70 * 5  # panel 5: a warm third along the long side (the upright panel's left third)
    img[20:100, x5 : x5 + 20] += 12
    path = tmp_path / "a.png"
    Image.fromarray(np.clip(img, 0, 255).astype(np.uint8)).save(path)
    cell, strip = hb.cell_scores(path, polys), hb.strip_scores(path, polys)
    assert int(np.nanargmax(cell)) == 2
    assert int(np.nanargmax(strip)) == 5
    assert cell[2] > cell[5] and strip[5] > strip[2]


def test_drop_and_add_by_score_batches(tmp_path, monkeypatch):
    sq = [[[i, 0], [i + 1, 0], [i + 1, 1], [i, 1]] for i in range(4)]

    def image(labels):
        return [{"label": lab, "points": p, **({"reason": "r"} if lab == "hotspot" else {})}
                for lab, p in zip(labels, sq, strict=True)]  # fmt: skip

    score = np.array([0.5, 5.0, 2.0, 9.0])
    monkeypatch.setattr(hb, "load_mask", lambda path: (None, True))  # colour
    pred = {
        "t/IR/a/x.jpg": image(["hotspot", "hotspot", "hotspot", "solar_panel"]),
        "t/IR/b/x.jpg": image(["hotspot", "solar_panel", "solar_panel", "solar_panel"]),
    }
    # lowest first: 0.5 and 2.0 go, 5.0 stays; the image with one hotspot keeps it
    assert hb.drop_hot_by(pred, tmp_path, lambda p, q: score, 3.0, colour=True) == 2
    assert [o["label"] for o in pred["t/IR/a/x.jpg"]] == [
        "solar_panel",
        "hotspot",
        "solar_panel",
        "solar_panel",
    ]
    assert "reason" not in pred["t/IR/a/x.jpg"][0]
    assert pred["t/IR/b/x.jpg"][0]["label"] == "hotspot"
    assert hb.drop_hot_by(pred, tmp_path, lambda p, q: score, 3.0, colour=False) == 0  # grey only
    monkeypatch.setattr(hb, "load_mask", lambda path: (None, False))  # grey
    monkeypatch.setattr(hb, "hot_scores_v2", lambda path, polys: np.array([2.0, 3.0, 0.5, 9.0]))
    grey = {"t/IR/c/x.jpg": image(["solar_panel", "solar_panel", "solar_panel", "hotspot"])}
    strip = np.array([5.0, 1.0, 6.0, 7.0])
    # above 4: panels 0 and 2; panel 2's v2 0.5 is not above 1.0; panel 3 is already a hotspot
    assert (
        hb.add_hot_by(grey, tmp_path, lambda p, q: strip, 4.0, "new", colour=False, v2_min=1.0) == 1
    )
    assert [o["label"] for o in grey["t/IR/c/x.jpg"]] == [
        "hotspot",
        "solar_panel",
        "solar_panel",
        "hotspot",
    ]
    assert grey["t/IR/c/x.jpg"][0]["reason"] == "new"


def test_strip_step_finds_a_step_but_not_a_ramp_or_a_dark_rim(tmp_path):
    rng = np.random.default_rng(2)
    n = 8
    img = np.zeros((120, 40 + 70 * n), np.float32)
    polys = []
    for i in range(n):
        x0 = 20 + 70 * i
        img[20:100, x0 : x0 + 60] = 100 + rng.normal(0, 2, (80, 60))
        polys.append([[x0, 20], [x0 + 60, 20], [x0 + 60, 100], [x0, 100]])
    x5 = 20 + 70 * 5  # panel 5: a warm third along the long side, a step
    img[20:100, x5 : x5 + 20] += 12
    x3 = 20 + 70 * 3  # panel 3: a smooth gradient across the short side
    img[20:100, x3 : x3 + 60] += np.linspace(0, 18, 60)[None, :]
    x1 = 20 + 70 * 1  # panel 1: its box takes in 3 px of the black background on one long side
    polys[1] = [[x1 - 3, 20], [x1 + 60, 20], [x1 + 60, 100], [x1 - 3, 100]]
    path = tmp_path / "a.png"
    Image.fromarray(np.clip(img, 0, 255).astype(np.uint8)).save(path)
    step = hb.strip_step_scores(path, polys)
    assert int(np.nanargmax(step)) == 5
    assert step[5] > 4
    assert step[3] < 2 and step[1] < 2  # the ramp and the dark rim are not strips


def test_add_hot_by_only_in_images_with_a_hotspot(tmp_path, monkeypatch):
    sq = [[[i, 0], [i + 1, 0], [i + 1, 1], [i, 1]] for i in range(3)]
    monkeypatch.setattr(hb, "load_mask", lambda path: (None, False))  # grey
    pred = {
        "t/IR/a/x.jpg": [{"label": "hotspot", "points": sq[0], "reason": "r"}]
        + [{"label": "solar_panel", "points": p} for p in sq[1:]],
        "t/IR/b/x.jpg": [{"label": "solar_panel", "points": p} for p in sq],
    }
    score = np.array([0.0, 5.0, 6.0])
    assert (
        hb.add_hot_by(
            pred, tmp_path, lambda p, q: score, 4.0, "s", colour=False, only_with_hotspot=True
        )
        == 2
    )
    assert all(o["label"] == "solar_panel" for o in pred["t/IR/b/x.jpg"])  # no hotspot: untouched
    assert [o["label"] for o in pred["t/IR/a/x.jpg"]] == ["hotspot", "hotspot", "hotspot"]
    assert (
        hb.add_hot_by(pred, tmp_path, lambda p, q: score, 4.0, "s", colour=False) == 2
    )  # off: b too


def test_relabel_all_panels_takes_every_normal_panel_of_one_palette(tmp_path, monkeypatch):
    sq = [[[i, 0], [i + 1, 0], [i + 1, 1], [i, 1]] for i in range(3)]
    monkeypatch.setattr(hb, "load_mask", lambda path: (None, "colour" in str(path)))
    pred = {
        "t/IR/grey/x.jpg": [{"label": "hotspot", "points": sq[0], "reason": "old"}]
        + [{"label": "solar_panel", "points": p} for p in sq[1:]],
        "t/IR/colour/x.jpg": [{"label": "solar_panel", "points": p} for p in sq],
        "t/EO/grey/x.jpg": [{"label": "solar_panel", "points": p} for p in sq],
    }
    assert hb.relabel_all_panels(pred, tmp_path, "r", colour=False) == {"images": 1, "panels": 2}
    assert [o["label"] for o in pred["t/IR/grey/x.jpg"]] == ["hotspot"] * 3
    assert pred["t/IR/grey/x.jpg"][0]["reason"] == "old"  # existing hotspots keep their sentence
    assert all(o["label"] == "solar_panel" for o in pred["t/IR/colour/x.jpg"])  # other palette
    assert all(o["label"] == "solar_panel" for o in pred["t/EO/grey/x.jpg"])  # EO untouched


def test_swap_by_edge_swaps_equal_counts_and_keeps_a_hotspot(tmp_path, monkeypatch):
    sq = [[[i, 0], [i + 1, 0], [i + 1, 1], [i, 1]] for i in range(5)]
    scores = {
        "a": (np.array([5.0, 4.5, 3.9, 2.0, 9.0]), np.array([False, False, True, True, True])),
        "b": (np.array([5.5, 3.5, 1.0, 0.5, 0.2]), np.array([False, True, True, False, False])),
    }
    monkeypatch.setattr(hb, "load_mask", lambda path: (None, True))  # colour
    monkeypatch.setattr(hb, "hot_scores_v2", lambda path, polys: scores[path.parent.name][0])
    monkeypatch.setattr(hb, "edge_peaks", lambda path, polys: scores[path.parent.name][1])

    def image(labels):
        return [
            {"label": lab, "points": p, **({"reason": "old"} if lab == "hotspot" else {})}
            for lab, p in zip(labels, sq, strict=True)
        ]

    pred = {
        # a: panels 0 and 1 are off-edge hotspots in (4.178, 6]; panel 4 is a strong hotspot
        "t/IR/a/x.jpg": image(["hotspot", "hotspot", "solar_panel", "solar_panel", "hotspot"]),
        # b: its only hotspot is off-edge in range, so it stays
        "t/IR/b/x.jpg": image(
            ["hotspot", "solar_panel", "solar_panel", "solar_panel", "solar_panel"]
        ),
    }
    counts = hb.swap_by_edge(pred, tmp_path, 4.178, 6.0, "new")
    assert counts == {"out": 2, "in": 2, "pool_out": 2, "pool_in": 4, "images": 2}
    # out: a0, a1; in: the two highest edge normals with v2 <= 4.178 -> a2 (3.9), b1 (3.5)
    assert [o["label"] for o in pred["t/IR/a/x.jpg"]] == [
        "solar_panel",
        "solar_panel",
        "hotspot",
        "solar_panel",
        "hotspot",
    ]
    assert pred["t/IR/b/x.jpg"][0]["label"] == "hotspot"  # last hotspot kept
    assert (
        pred["t/IR/b/x.jpg"][1]["label"] == "hotspot" and pred["t/IR/b/x.jpg"][1]["reason"] == "new"
    )
    assert "reason" not in pred["t/IR/a/x.jpg"][0]


def test_keep_top_hot_keeps_one_grey_hotspot_per_image(tmp_path, monkeypatch):
    sq = [[[i, 0], [i + 1, 0], [i + 1, 1], [i, 1]] for i in range(4)]
    v2s = {"a": np.array([5.0, 9.0, 7.0, 1.0]), "b": np.array([8.0, 2.0, 3.0, 4.0])}
    colour = {"a": False, "b": False, "c": True}
    monkeypatch.setattr(hb, "load_mask", lambda path: (None, colour[path.parent.name]))
    monkeypatch.setattr(hb, "hot_scores_v2", lambda path, polys: v2s[path.parent.name])

    def image(labels):
        return [
            {"label": lab, "points": p, **({"reason": "r"} if lab == "hotspot" else {})}
            for lab, p in zip(labels, sq, strict=True)
        ]

    pred = {
        "t/IR/a/x.jpg": image(["hotspot", "hotspot", "hotspot", "solar_panel"]),
        "t/IR/b/x.jpg": image(["hotspot", "solar_panel", "solar_panel", "solar_panel"]),
        "t/IR/c/x.jpg": image(["hotspot", "hotspot", "solar_panel", "solar_panel"]),
    }
    counts = hb.keep_top_hot(pred, tmp_path)
    assert counts == {"images": 1, "removed": 2}
    assert [o["label"] for o in pred["t/IR/a/x.jpg"]] == [
        "solar_panel",
        "hotspot",
        "solar_panel",
        "solar_panel",
    ]
    assert "reason" not in pred["t/IR/a/x.jpg"][0]
    assert pred["t/IR/b/x.jpg"][0]["label"] == "hotspot"  # a single hotspot stays
    assert [o["label"] for o in pred["t/IR/c/x.jpg"]][:2] == ["hotspot", "hotspot"]  # colour


def test_keep_top_hot_leaves_an_image_without_scores(tmp_path, monkeypatch):
    sq = [[[i, 0], [i + 1, 0], [i + 1, 1], [i, 1]] for i in range(3)]
    monkeypatch.setattr(hb, "load_mask", lambda path: (None, False))
    monkeypatch.setattr(hb, "hot_scores_v2", lambda path, polys: np.full(3, np.nan))
    pred = {
        "t/IR/a/x.jpg": [
            {"label": lab, "points": p, **({"reason": "r"} if lab == "hotspot" else {})}
            for lab, p in zip(["hotspot", "hotspot", "solar_panel"], sq, strict=True)
        ]
    }
    assert hb.keep_top_hot(pred, tmp_path) == {"images": 0, "removed": 0}
    assert [o["label"] for o in pred["t/IR/a/x.jpg"]][:2] == ["hotspot", "hotspot"]


def test_relabel_all_panels_can_keep_only_big_images(tmp_path, monkeypatch):
    monkeypatch.setattr(hb, "load_mask", lambda path: (None, False))

    def image(n):
        return [
            {"label": "solar_panel", "points": [[i, 0], [i + 1, 0], [i + 1, 1], [i, 1]]}
            for i in range(n)
        ]

    pred = {"t/IR/small/x.jpg": image(3), "t/IR/big/x.jpg": image(6)}
    assert hb.relabel_all_panels(pred, tmp_path, "r", colour=False, min_panels=5) == {
        "images": 1,
        "panels": 6,
    }
    assert all(o["label"] == "hotspot" for o in pred["t/IR/big/x.jpg"])
    assert all(o["label"] == "solar_panel" for o in pred["t/IR/small/x.jpg"])


def test_drop_weak_far_hot_only_touches_grey_far_shots(monkeypatch):
    def sq(i):
        return [[10 * i, 0], [10 * i + 8, 0], [10 * i + 8, 8], [10 * i, 8]]

    far = [{"label": "solar_panel", "points": sq(i)} for i in range(60)]
    far[3] = {"label": "hotspot", "points": sq(3), "reason": "r"}
    strong = [dict(o) for o in far]
    near = [dict(o) for o in far[:10]]
    pred = {"test/IR/image/a.jpg": far, "test/IR/image/b.jpg": strong, "test/IR/image/c.jpg": near}
    v2 = {"a": 6.0, "b": 9.0, "c": 6.0}
    monkeypatch.setattr(hb, "load_mask", lambda path: (None, False))
    monkeypatch.setattr(
        hb, "hot_scores_v2", lambda path, polys: np.full(len(polys), v2[path.stem], float)
    )
    out = hb.drop_weak_far_hot(pred, Path("."), 7.5)
    assert out == {"images": 1, "removed": 1}
    assert pred["test/IR/image/a.jpg"][3]["label"] == "solar_panel"  # weak, far: back to normal
    assert "reason" not in pred["test/IR/image/a.jpg"][3]
    assert pred["test/IR/image/b.jpg"][3]["label"] == "hotspot"  # strong far shot keeps it
    assert pred["test/IR/image/c.jpg"][3]["label"] == "hotspot"  # near shot untouched


def test_raw_peaks_finds_the_brightest_panel(tmp_path):
    path, polys = _panels(tmp_path, spot=2, warm=5)
    peaks = hb.raw_peaks(path, polys)
    assert np.isfinite(peaks).all()
    assert int(np.argmax(peaks)) in (2, 5)


def test_add_raw_brightest_adds_only_and_skips_ties(tmp_path, monkeypatch):
    sq = [[[i, 0], [i + 1, 0], [i + 1, 1], [i, 1]] for i in range(3)]
    peaks = {
        "a": np.array([10.0, 30.0, 20.0]),  # brightest not sent -> added
        "b": np.array([30.0, 10.0, 20.0]),  # brightest already sent
        "c": np.array([10.0, 30.0, 30.0]),  # tie -> nothing
        "d": np.array([10.0, 30.0, 20.0]),  # colour -> left alone
        "e": np.array([10.0, 30.0, 20.0]),  # no hotspot -> left alone
    }
    monkeypatch.setattr(hb, "load_mask", lambda path: (None, path.parent.name == "d"))
    monkeypatch.setattr(hb, "raw_peaks", lambda path, polys: peaks[path.parent.name])

    def image(labels):
        return [
            {"label": lab, "points": p, **({"reason": "r"} if lab == "hotspot" else {})}
            for lab, p in zip(labels, sq, strict=True)
        ]

    first = ["hotspot", "solar_panel", "solar_panel"]
    pred = {f"t/IR/{k}/x.jpg": image(first) for k in "abcd"}
    pred["t/IR/e/x.jpg"] = image(["solar_panel"] * 3)
    counts = hb.add_raw_brightest(pred, tmp_path, "R", max_panels=50)
    assert counts == {"images": 3, "already": 1, "tied": 1, "added": 1}
    assert [o["label"] for o in pred["t/IR/a/x.jpg"]] == ["hotspot", "hotspot", "solar_panel"]
    assert pred["t/IR/a/x.jpg"][1]["reason"] == "R"
    assert [o["label"] for o in pred["t/IR/c/x.jpg"]] == first
    assert [o["label"] for o in pred["t/IR/d/x.jpg"]] == first
    assert hb.add_raw_brightest(pred, tmp_path, "R", max_panels=3)["images"] == 0  # far shots
