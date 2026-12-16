import numpy as np

from solar.smock import (
    FLOOR,
    close_seams,
    fill_seams,
    grow_answers,
    palette,
    random_fill,
    random_palette,
    seam_mask,
    smock,
)


def _two_panels(gap: int) -> np.ndarray:
    rgb = np.zeros((40, 60 + gap, 3), np.uint8)
    rgb[5:35, 5:30] = 120
    rgb[5:35, 30 + gap : 55 + gap] = 160
    return rgb


def test_thin_seam_closed_with_neighbour_pixels():
    rgb = _two_panels(2)
    gap = seam_mask(rgb)
    assert gap[10:30, 30:32].all() and gap.sum() == 2 * 30
    out = close_seams(rgb)
    assert (out.max(axis=2)[5:35, 5 : 55 + 2] > 0).all()
    assert (out[:5] == 0).all() and (out[:, :5] == 0).all()  # outer background stays black


def test_wide_gap_stays_black():
    out = close_seams(_two_panels(10))
    assert (out[10:30, 31:39] == 0).all()


def test_palette_keeps_background_black_and_ir_only():
    rgb = _two_panels(2)
    out = palette(rgb)
    assert out.max(axis=2)[0, 0] <= 12 and out.max(axis=2)[20, 10] > 12
    assert (smock(rgb, "palette", "EO") == rgb).all()


def test_answers_grow_to_meet_in_the_seam():
    rgb = _two_panels(2)
    objs = [
        {"label": "solar_panel", "points": [[5, 5], [30, 5], [30, 35], [5, 35]]},
        {"label": "solar_panel", "points": [[32, 5], [57, 5], [57, 35], [32, 35]]},
    ]
    left, right = grow_answers(objs, seam_mask(rgb))
    xs_left = [p[0] for p in left["points"]]
    xs_right = [p[0] for p in right["points"]]
    assert max(xs_left) == min(xs_right)  # they touch (ties on the seam go to one side)
    assert min(xs_left) == 5 and max(xs_right) == 57


def test_line_seams_are_visible_dark_lines_above_black():
    rgb = _two_panels(2)
    out = smock(rgb, "line", "EO")
    seam = out[10:30, 30:32].max(axis=2)
    assert (seam > 12).all() and (seam < 120).all()  # filled, darker than both panels
    assert (out[:4] == 0).all()  # outer background untouched by the blur band


def test_random_palette_is_seeded_and_keeps_panels_off_black():
    rgb = _two_panels(2)
    a = random_palette(rgb, np.random.default_rng(3))
    b = random_palette(rgb, np.random.default_rng(3))
    assert (a == b).all()
    assert a.max(axis=2)[0, 0] <= 12 and (a.max(axis=2)[6:34, 6:29] > 12).all()


def test_random_fill_draws_inside_the_chosen_range():
    rng = np.random.default_rng(0)
    vals = [random_fill(rng, {"dark": 0.6, "bright": 0.2, "plain": 0.2}) for _ in range(200)]
    assert all(0.3 <= v <= 0.8 or 1.05 <= v <= 1.3 or v == 1.0 for v in vals)
    assert fill_seams(_two_panels(2), 0.1).max(axis=2)[10:30, 30:32].min() == FLOOR
