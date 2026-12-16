"""Snap predicted panel polygons to the black-background mask (guarded).

The non-black area of every training image is exactly the union of the labelled polygons, and test images look masked the same way except false-colour IR.
For one image: every non-black pixel within `reach` px of a predicted polygon is given to the
nearest predicted polygon (so a strip of touching panels is split where the model put the
seams), and each polygon is redrawn as the convex hull of its pixels. Guards:
- a redrawn polygon is kept only when its IoU with the model's polygon is >= `min_iou`;
- false-colour IR images are left alone (cold palette colours are close to black);
- an image is left alone when the band 2-6 px outside the predicted panels is not mostly
  black (`min_ring_black`), so an image without a black background is never snapped. Every test image passes
  (lowest band share 0.31 with the baseline panels, median 0.999);
- the step is optional, so a version without it always exists.
Uses one image at a time (safe under U6).
"""

import numpy as np
import shapely
from PIL import Image, ImageDraw
from scipy.ndimage import binary_erosion, distance_transform_edt, find_objects
from shapely.geometry import MultiPoint

from solar.evaluate import to_polygon
from solar.postprocess import reduce_to_quad

DARK = 12


def load_mask(path) -> tuple[np.ndarray, bool]:
    """Non-black pixels and whether the image uses a false-colour palette."""
    return mask_from_rgb(np.asarray(Image.open(path).convert("RGB")))


def mask_from_rgb(rgb: np.ndarray) -> tuple[np.ndarray, bool]:
    """`load_mask` for an image already in memory (uint8 RGB)."""
    rgb = rgb.astype(np.int16)
    m = rgb.max(axis=2) > DARK
    colour = bool(m.any() and (rgb.max(axis=2) - rgb.min(axis=2))[m].mean() > 20)
    return m, colour


def _hull(points: np.ndarray, shape: str):
    hull = MultiPoint([tuple(p) for p in points]).convex_hull
    if hull.geom_type != "Polygon":
        return None
    coords = [list(c) for c in list(hull.exterior.coords)[:-1]]
    if shape == "quad":
        return reduce_to_quad(coords)
    s = hull.simplify(0.5, preserve_topology=True)
    out = [list(c) for c in list(s.exterior.coords)[:-1]]
    return out if 3 <= len(out) <= 100 else reduce_to_quad(coords)


def snap_image(
    path,
    objs: list[dict],
    reach: float = 6.0,
    min_iou: float = 0.85,
    offset: float = 0.0,
    shape: str = "hull",
    skip_colour: bool = True,
    labels=None,
    min_ring_black: float = 0.25,
) -> tuple[list[dict], dict]:
    """New objects for one image, and counts (snapped, kept, skipped).

    `labels`: only objects with these labels get the new outline (None: all). Every object
    still takes part in the pixel split, so neighbours do not grow into a kept one.
    """
    stats = {"snapped": 0, "kept": 0, "colour_skipped": 0, "label_kept": 0, "image_gated": 0}
    if not objs:
        return objs, stats
    mask, colour = load_mask(path)
    if colour and skip_colour and "/IR/" in str(path):  # EO photos are naturally coloured
        stats["colour_skipped"] = len(objs)
        return objs, stats
    h, w = mask.shape
    canvas = Image.new("I", (w, h), 0)
    draw = ImageDraw.Draw(canvas)
    raw = [to_polygon(o["points"]) for o in objs]
    order = sorted(range(len(objs)), key=lambda i: -(raw[i].area if raw[i] is not None else 0))
    for i in order:  # small polygons drawn last win the rare overlaps
        if raw[i] is not None and len(objs[i]["points"]) >= 3:
            draw.polygon([tuple(p) for p in objs[i]["points"]], fill=i + 1)
    lab = np.asarray(canvas, dtype=np.int32)
    dist, (iy, ix) = distance_transform_edt(lab == 0, return_indices=True)
    ring = (dist > 2) & (dist <= 6)
    if ring.any() and (~mask[ring]).mean() < min_ring_black:  # no black background here
        stats["image_gated"] = len(objs)
        return objs, stats
    assign = np.where(mask & (dist <= reach), lab[iy, ix], 0)
    out = [dict(o) for o in objs]
    for i, sl in enumerate(find_objects(assign)):
        if sl is None or raw[i] is None:
            continue
        region = assign[sl] == i + 1
        if labels is not None and objs[i]["label"] not in labels:
            stats["label_kept"] += 1
            continue
        if region.sum() < 20:
            stats["kept"] += 1
            continue
        edge = region & ~binary_erosion(region)
        r, c = np.nonzero(edge)
        pts = np.stack([c + sl[1].start + offset, r + sl[0].start + offset], axis=1)
        new = _hull(pts, shape)
        poly = to_polygon(new) if new else None
        if poly is None:
            stats["kept"] += 1
            continue
        inter = shapely.intersection(poly, raw[i]).area
        iou = inter / (poly.area + raw[i].area - inter)
        if iou >= min_iou:
            out[i]["points"] = new
            stats["snapped"] += 1
        else:
            stats["kept"] += 1
    return out, stats
