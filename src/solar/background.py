"""Synthetic backgrounds for the black-edge guard.

Every training and test image has its background painted black (the black area is exactly the
outside of the answer polygons). If private images were not painted, a model that leans
on the black edge would lose its panels. Two texture families, kept apart on purpose:

- `smooth` (training augmentation): multi-octave value noise around a random natural colour
  (EO: grass, soil, gravel, roof; IR: a grey level near the panels', cooler or warmer);
- `blocks` (stress exam only): random flat rectangles and stripes (roads, roofs, rows) over
  fine grain, with colours drawn uniformly, so the exam is not the augmentation it was trained on.

Only pixels outside every answer polygon and darker than the black-edge threshold are replaced,
so no panel pixel changes; the gaps between panels get texture too, as on a real roof or field
(a black ring left around each panel would keep the cue the guard is meant to remove).
"""

import zlib

import numpy as np
from PIL import Image, ImageDraw

from solar.masksnap import DARK

GROW = 0
EO_BASES = (  # RGB centres of natural backgrounds
    (92, 110, 60),  # grass
    (120, 100, 75),  # soil
    (128, 128, 122),  # gravel, concrete
    (150, 80, 60),  # tiled roof
    (70, 75, 80),  # asphalt
)


def rng_for(stem: str, seed: int, kind: str) -> np.random.Generator:
    """Generator fixed by the image stem, the seed and the texture family."""
    return np.random.default_rng([zlib.crc32(stem.encode()), seed, zlib.crc32(kind.encode())])


def keep_mask(shape: tuple[int, int], polygons: list, grow: int = GROW) -> np.ndarray:
    """True on and near the answer polygons (pixels that must not change)."""
    h, w = shape
    im = Image.new("L", (w, h), 0)
    d = ImageDraw.Draw(im)
    for pts in polygons:
        if len(pts) < 3:
            continue
        xy = [tuple(map(float, p)) for p in pts]
        d.polygon(xy, fill=255)
        if grow > 0:
            d.line([*xy, xy[0]], fill=255, width=2 * grow)
    return np.asarray(im) > 0


def _noise(h: int, w: int, rng: np.random.Generator, octaves: int = 4) -> np.ndarray:
    """Value noise in about [-1, 1]: random grids upsampled bicubically, halving amplitude."""
    out = np.zeros((h, w), np.float32)
    amp, total = 1.0, 0.0
    for o in range(octaves):
        cells = 2 ** (o + 2)
        g = rng.standard_normal((cells, cells)).astype(np.float32)
        im = Image.fromarray(g).resize((w, h), Image.BICUBIC)
        out += amp * np.asarray(im, np.float32)
        total += amp
        amp /= 2
    return out / total


def texture(
    shape: tuple[int, int], kind: str, modality: str, rng: np.random.Generator, level: float
) -> np.ndarray:
    """uint8 RGB texture of `shape` (h, w); `level` is the median panel brightness (0-255)."""
    h, w = shape
    if kind == "smooth":
        n = _noise(h, w, rng)[..., None]
        if modality == "EO":
            base = np.asarray(EO_BASES[rng.integers(len(EO_BASES))], np.float32)
            base = base * rng.uniform(0.7, 1.3) + rng.normal(0, 10, 3)
            tex = base + n * rng.uniform(15, 45) + rng.normal(0, 4, (h, w, 1))
        else:
            g = level * rng.uniform(0.5, 1.3) + n * rng.uniform(8, 30)
            tex = np.repeat(g, 3, axis=2) + rng.normal(0, 2, (h, w, 1))
    elif kind == "blocks":
        grey = modality == "IR"
        lo = max(level * 0.4, 20) if grey else 20
        hi = min(level * 1.4, 235) if grey else 235

        def colour():  # EO: half-saturated, real roofs and roads are not pure colours
            if grey:
                return np.full(3, rng.uniform(lo, hi))
            c = rng.uniform(lo, hi, 3)
            return 0.5 * c + 0.5 * c.mean()

        im = Image.new("RGB", (w, h), tuple(int(c) for c in colour()))
        d = ImageDraw.Draw(im)
        for _ in range(int(rng.integers(20, 60))):
            x0, y0 = rng.uniform(-0.1, 1.0) * w, rng.uniform(-0.1, 1.0) * h
            bw, bh = rng.uniform(0.02, 0.4) * w, rng.uniform(0.02, 0.4) * h
            if rng.random() < 0.3:  # stripe: a road or a row
                bw, bh = (
                    (w * 1.5, rng.uniform(0.005, 0.03) * h)
                    if rng.random() < 0.5
                    else (
                        rng.uniform(0.005, 0.03) * w,
                        h * 1.5,
                    )
                )
            d.rectangle([x0, y0, x0 + bw, y0 + bh], fill=tuple(int(c) for c in colour()))
        tex = np.asarray(im, np.float32) + rng.normal(0, 6, (h, w, 1))
    else:
        raise ValueError(f"unknown texture kind {kind!r}")
    return np.clip(tex, 0, 255).astype(np.uint8)


def replace_background(
    rgb: np.ndarray, polygons: list, kind: str, modality: str, rng: np.random.Generator
) -> np.ndarray:
    """Copy of `rgb` with its black background (outside the grown polygons) textured."""
    keep = keep_mask(rgb.shape[:2], polygons)
    dark = rgb.max(axis=2) <= DARK
    fg = ~dark & keep
    level = float(np.median(rgb[fg].mean(axis=1))) if fg.any() else 100.0
    tex = texture(rgb.shape[:2], kind, modality, rng, level)
    out = rgb.copy()
    swap = dark & ~keep
    out[swap] = tex[swap]
    return out
