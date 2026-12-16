import numpy as np
import pytest

from solar.background import keep_mask, replace_background, rng_for, texture


def _image():
    rgb = np.zeros((60, 80, 3), np.uint8)
    rgb[10:30, 10:40] = 120  # a panel
    rgb[15:18, 20:25] = 5  # a dark spot inside it must survive
    return rgb, [[[10, 10], [40, 10], [40, 30], [10, 30]]]


@pytest.mark.parametrize("kind", ["smooth", "blocks"])
@pytest.mark.parametrize("modality", ["EO", "IR"])
def test_replace_background_keeps_panels_and_fills_black(kind, modality):
    rgb, polys = _image()
    out = replace_background(rgb, polys, kind, modality, rng_for("x", 0, kind))
    keep = keep_mask(rgb.shape[:2], polys)
    assert np.array_equal(out[keep], rgb[keep])
    assert (out[~keep].max(axis=1) > 12).mean() > 0.9  # background no longer black
    if modality == "IR":
        assert np.array_equal(out[..., 0], out[..., 1])  # grey stays grey


def test_textures_are_deterministic_and_kinds_differ():
    a = texture((40, 50), "smooth", "EO", rng_for("s", 0, "smooth"), 100)
    b = texture((40, 50), "smooth", "EO", rng_for("s", 0, "smooth"), 100)
    c = texture((40, 50), "blocks", "EO", rng_for("s", 0, "blocks"), 100)
    assert np.array_equal(a, b)
    assert not np.array_equal(a, c)
    with pytest.raises(ValueError):
        texture((4, 4), "other", "EO", rng_for("s", 0, "x"), 100)
