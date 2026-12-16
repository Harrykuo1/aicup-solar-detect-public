"""S-like versions of training images: the two things the test S group has and the
training images lack.

- `palette` (IR only): the grey image through the ironbow anchors of `solar.hotcnn` (a stretch per
  image over the panels, as each S image scales its own temperature range) and a JPEG round trip;
  the panel model then sees its luminance, as it sees every test IR image (`yolo_baseline`).
- `seams`: neighbouring answer polygons touch in S (no black seam inside a strip), while training
  answers sit about 2 px apart with black between them (the background is painted outside the
  answer union). Black gaps up to `SEAM` px wide between panels are closed (binary closing of the
  non-black mask) and filled with the nearest panel pixel; wider black areas stay.
- `both`: palette, then seams.

`grow_answers` gives the answer polygons the closed seams (each filled pixel to the nearest
answer; the outline becomes the convex hull of the answer and its pixels), as S polygons are drawn
touching. Deterministic: no randomness.

Random versions (the exam's generator differs from the training one):
- `line`, `lineboth` (exam only): seams filled as a soft dark line (the nearest panel pixel at half
  its value, then a 3 x 3 mean over the seam and one pixel around it); `lineboth` after IRONBOW.
- `random_palette`, `fill_seams` (training only, `augment`): a public colour map (matplotlib's
  inferno or magma, CC0; not IRONBOW, which was written looking at the test images)
  with jittered anchors, a random stretch and gamma, starting above the map's black end (panels are
  never black: black is the background), and a random JPEG quality; seams filled dark, bright or
  plain with a random factor and no blur.
"""

import numpy as np
import shapely
from PIL import Image, ImageDraw
from scipy.ndimage import (
    binary_closing,
    binary_dilation,
    binary_erosion,
    distance_transform_edt,
    uniform_filter,
)

from solar.evaluate import to_polygon
from solar.hotcnn import _lut, colourize, jpeg_roundtrip
from solar.masksnap import DARK

KINDS = ("palette", "seams", "both", "line", "lineboth")
SEAM = 6  # px: black gaps up to this wide between panels are closed (training gaps: mostly 2-5 px)
FLOOR = (
    DARK + 8
)  # filled seams stay above the black threshold (they are panel frame, not background)
PUBLIC = {  # matplotlib 3.11 colour maps sampled at 9 points (CC0)
    "inferno": [(0, 0, 4), (33, 12, 74), (87, 16, 110), (138, 34, 106), (188, 55, 84),
                (228, 90, 49), (249, 142, 9), (249, 203, 53), (252, 255, 164)],
    "magma": [(0, 0, 4), (29, 17, 71), (81, 18, 124), (131, 38, 129), (183, 55, 121),
              (231, 82, 99), (252, 137, 97), (254, 196, 136), (252, 253, 191)],
}  # fmt: skip
INSET = 2  # px: new fills take the panel 2 px inside (its outermost pixels are dark from blur)
FILLS = {"dark": (0.3, 0.8), "bright": (1.05, 1.3), "plain": (1.0, 1.0)}  # seam pixel factors


def seam_mask(rgb: np.ndarray) -> np.ndarray:
    """Black pixels inside gaps up to `SEAM` px wide between non-black areas."""
    fg = rgb.max(axis=2) > DARK
    closed = binary_closing(fg, structure=np.ones((SEAM + 1, SEAM + 1), bool), border_value=0)
    return closed & ~fg


def close_seams(rgb: np.ndarray) -> np.ndarray:
    return fill_seams(rgb, 1.0, floor=0, inset=0)


def fill_seams(
    rgb: np.ndarray,
    factor: float,
    floor: int = FLOOR,
    blur: bool = False,
    inset: int = INSET,
    gap: np.ndarray | None = None,
) -> np.ndarray:
    """Seam pixels (`gap`, default `seam_mask(rgb)`) as the nearest panel pixel `inset` px inside
    the panel times `factor` (at least `floor`); with `blur`, a 3 x 3 mean over the seams and one
    pixel around them. Pass `gap` from the grey original when `rgb` went through a JPEG round trip
    (its ringing leaves grey specks in the seams)."""
    gap = seam_mask(rgb) if gap is None else gap
    if not gap.any():
        return rgb.copy()
    fg = (rgb.max(axis=2) > DARK) & ~gap
    inner = binary_erosion(fg, np.ones((3, 3), bool), iterations=inset) if inset else fg
    _, (iy, ix) = distance_transform_edt(~(inner if inner.any() else fg), return_indices=True)
    out = rgb.copy()
    out[gap] = np.clip(rgb[iy[gap], ix[gap]] * factor, floor, 255).round().astype(np.uint8)
    if blur:
        band = binary_dilation(gap, np.ones((3, 3), bool))
        soft = uniform_filter(out.astype(float), size=(3, 3, 1))
        out[band] = soft[band].round().astype(np.uint8)
    return out


def palette(rgb: np.ndarray) -> np.ndarray:
    g = np.asarray(rgb, float).mean(axis=2) if rgb.ndim == 3 else np.asarray(rgb, float)
    fg = (rgb.max(axis=2) if rgb.ndim == 3 else rgb) > DARK
    if not fg.any():
        return rgb.copy()
    return jpeg_roundtrip(colourize(g, fg))


def random_palette(rgb: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """A grey image through a jittered public colour map, as `palette` but random."""
    g = np.asarray(rgb, float).mean(axis=2)
    fg = rgb.max(axis=2) > DARK
    if not fg.any():
        return rgb.copy()
    c = np.clip(np.array(PUBLIC[sorted(PUBLIC)[rng.integers(len(PUBLIC))]], float), 0, 255)
    x = np.linspace(0, 1, len(c))
    x[1:-1] = np.sort(np.clip(x[1:-1] + rng.uniform(-0.04, 0.04, len(x) - 2), 0.01, 0.99))
    lut = _lut(list(zip(x, np.clip(c + rng.uniform(-15, 15, c.shape), 0, 255), strict=True)))
    lo, hi = np.percentile(g[fg], [rng.uniform(0, 3), rng.uniform(97, 100)])
    t = np.clip((g - lo) / max(hi - lo, 1.0), 0, 1) ** rng.uniform(0.7, 1.4)
    t0 = rng.uniform(0.12, 0.25)  # above the map's black end
    out = lut[np.round((t0 + (1 - t0) * t) * 255).astype(int)]
    out[~fg] = 0
    return jpeg_roundtrip(out, int(rng.integers(85, 101)))


def random_fill(rng: np.random.Generator, shares: dict) -> float:
    """A seam factor: a fill drawn from `shares` ({name in FILLS: probability}), then its range."""
    names = sorted(shares)
    lo, hi = FILLS[names[rng.choice(len(names), p=[shares[n] for n in names])]]
    return float(rng.uniform(lo, hi))


def smock(rgb: np.ndarray, kind: str, modality: str) -> np.ndarray:
    """`rgb` (uint8 H x W x 3) as an S-like image of `kind`."""
    if kind not in KINDS:
        raise ValueError(f"unknown kind {kind!r}")
    gap = seam_mask(rgb)  # before the palette's JPEG round trip
    out = rgb
    if kind in ("palette", "both", "lineboth") and modality == "IR":
        out = palette(out)
    if kind in ("seams", "both"):
        out = close_seams(out)
    if kind in ("line", "lineboth"):
        out = fill_seams(out, 0.5, blur=True, gap=gap)
    return out


def grow_answers(objs: list[dict], gap: np.ndarray) -> list[dict]:
    """`objs` with every `gap` pixel given to the nearest answer (outline: convex hull)."""
    h, w = gap.shape
    canvas = Image.new("I", (w, h), 0)
    draw = ImageDraw.Draw(canvas)
    polys = [to_polygon(o["points"]) for o in objs]
    for i in sorted(range(len(objs)), key=lambda i: -(polys[i].area if polys[i] else 0)):
        if polys[i] is not None and len(objs[i]["points"]) >= 3:
            draw.polygon([tuple(p) for p in objs[i]["points"]], fill=i + 1)
    lab = np.asarray(canvas, dtype=np.int32)
    _, (iy, ix) = distance_transform_edt(lab == 0, return_indices=True)
    owner = np.where(gap, lab[iy, ix], 0)
    out = [dict(o) for o in objs]
    for i, p in enumerate(polys):
        r, c = np.nonzero(owner == i + 1)
        if p is None or not len(r):
            continue
        hull = shapely.union_all([p, *shapely.box(c, r, c + 1, r + 1)]).convex_hull
        if hull.geom_type == "Polygon":
            out[i]["points"] = [list(xy) for xy in list(hull.exterior.coords)[:-1]]
    return out
