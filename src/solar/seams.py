"""Close the seams between adjacent colour IR panels.

Black-edge snapping redraws each box as the convex hull of its pixel indices (IR offset 0,
`solar.masksnap`). In the colour (S) scenes the answers leave no black seam inside a strip, so two
neighbours stop on adjacent pixels, about 1 px apart. Closing moves each edge whose neighbour lies
across a gap g in (0, `reach`] px, measured along its outward normal from the edge midpoint, out
by g / 2, unless the gap's midline is black at 5 or more of 9 points (the answers' own seam); a corner moves by the sum of its two edges' moves. Labels and counts never change;
a box whose closed outline is not a valid polygon keeps its own.

`trim_to_black` pulls a side that lies on a black pixel line back to the last non-black line:
the closing above moves the left / top box of a 1 px black seam onto it (its midline sample lands a
hair inside that box's own last column, so the seam reads as non-black), and the snap gives a tie
to the left / top box; the training labels' integer polygons sit on the last non-black pixel index.
"""

import numpy as np
from shapely import STRtree
from shapely.geometry import LineString, Polygon

REACH = 3.0
TRIM_MAX = 1.5  # px, inward only
TRIM_SHARE = 0.8  # of the side's middle 60 % black on its line, non-black on the line inside


def close_seams(
    objs: list[dict], nonblack: np.ndarray, reach: float = REACH, h_seam_bias: float = 0.0
):
    """One image's objects with their seams closed, and the counts: edges moved, boxes moved,
    boxes kept because their closed outline was invalid."""
    pts = [np.asarray(o["points"], float) for o in objs]
    polys = [Polygon(p) for p in pts]
    tree = STRtree(polys)
    h, w = nonblack.shape
    out, stats = [], {"edges": 0, "boxes": 0, "kept_invalid": 0}
    for a, p in enumerate(pts):
        if len(p) != 4:
            out.append(dict(objs[a]))
            continue
        c = p.mean(axis=0)
        near = [b for b in tree.query(polys[a].buffer(reach)) if b != a]
        shift = np.zeros((4, 2))
        moved = 0
        for e in range(4):
            q0, q1 = p[e], p[(e + 1) % 4]
            d = q1 - q0
            n = np.array([d[1], -d[0]]) / (np.hypot(*d) + 1e-9)
            m = (q0 + q1) / 2
            if np.dot(n, m - c) < 0:
                n = -n
            ray = LineString([m - n * reach, m + n * reach])
            g = None
            for b in near:
                hit = ray.intersection(polys[b])
                if hit.is_empty:
                    continue
                cs = [x for part in getattr(hit, "geoms", [hit]) for x in part.coords]
                t = min(float(np.dot(np.asarray(x) - m, n)) for x in cs)
                if g is None or abs(t) < abs(g):
                    g = t
            if g is None or not (0 < g <= reach):
                continue
            dark = 0
            for s in np.linspace(0.2, 0.8, 9):
                x = q0 + s * d + n * g / 2
                xi, yi = int(np.floor(x[0])), int(np.floor(x[1]))
                dark += 0 <= xi < w and 0 <= yi < h and not nonblack[yi, xi]
            if dark >= 5:  # the answers' own seam: leave it
                continue
            extra = (
                np.array([0.0, h_seam_bias])
                if h_seam_bias != 0.0 and abs(n[1]) > abs(n[0])
                else np.zeros(2)
            )
            shift[e] += n * g / 2 + extra
            moved += 1
        if not moved:
            out.append(dict(objs[a]))
            continue
        corner = np.zeros((4, 2))  # corner k is shared by edges k - 1 and k
        for e in range(4):
            corner[e] += shift[e]
            corner[(e + 1) % 4] += shift[e]
        new = p + corner
        poly = Polygon(new)
        if not poly.is_valid or poly.area <= 0:
            stats["kept_invalid"] += 1
            out.append(dict(objs[a]))
            continue
        out.append({**objs[a], "points": new.tolist()})
        stats["edges"] += moved
        stats["boxes"] += 1
    return out, stats


def trim_to_black(objs: list[dict], nonblack: np.ndarray, max_shift: float = TRIM_MAX,
                  share: float = TRIM_SHARE):  # fmt: skip
    """One image's objects with each side that lies on a black pixel line pulled in, and the
    counts: sides moved, boxes moved, boxes kept because their outline would be invalid.

    A four-point box's sides are its two corners of smallest / largest x (left / right) and of
    smallest / largest y (top / bottom), taken in that order. For a side at position e (the mean of
    its corners along its axis), c = round(e): when the pixel line c over the side's middle 60 % is
    at least `share` black and the line one pixel inside is at least `share` non-black, both
    corners move along the axis so the side sits on the inner line, if that is inward and at most
    `max_shift` px. Labels and counts never change; the input is not changed."""
    h, w = nonblack.shape
    out, stats = [], {"sides": 0, "boxes": 0, "kept_invalid": 0}
    for o in objs:
        p = np.asarray(o["points"], float).copy()
        if len(p) != 4:
            out.append(dict(o))
            continue
        bx, by = np.argsort(p[:, 0], kind="stable"), np.argsort(p[:, 1], kind="stable")
        sides = ((bx[:2], 0, -1), (bx[2:], 0, 1), (by[:2], 1, -1), (by[2:], 1, 1))
        moved = 0
        for (i, j), ax, sign in sides:
            e = (p[i, ax] + p[j, ax]) / 2
            lo, hi = sorted((p[i, 1 - ax], p[j, 1 - ax]))
            m = 0.2 * (hi - lo)  # the side's middle 60 %
            ts = np.arange(int(np.ceil(lo + m)), int(np.floor(hi - m)) + 1)
            ts = ts[(ts >= 0) & (ts < (h if ax == 0 else w))]
            c = int(np.floor(e + 0.5))
            cin = c - sign
            n_lim = w if ax == 0 else h
            if len(ts) < 5 or not (0 <= c < n_lim and 0 <= cin < n_lim):
                continue
            line = nonblack[ts, c] if ax == 0 else nonblack[c, ts]
            inner = nonblack[ts, cin] if ax == 0 else nonblack[cin, ts]
            shift = cin - e
            if (~line).mean() >= share and inner.mean() >= share and sign * shift < 0 \
                    and abs(shift) <= max_shift:  # fmt: skip
                p[[i, j], ax] += shift
                moved += 1
        if not moved:
            out.append(dict(o))
            continue
        edges = np.linalg.norm(p - np.roll(p, -1, axis=0), axis=1)
        if edges.min() < 1e-3 or not Polygon(p).is_valid:
            stats["kept_invalid"] += 1
            out.append(dict(o))
            continue
        out.append({**o, "points": p.tolist()})
        stats["sides"] += moved
        stats["boxes"] += 1
    return out, stats



PUSH_SIDES = ("left", "right", "top", "bottom")


def push_to_black(objs: list[dict], nonblack: np.ndarray, max_shift: float = TRIM_MAX,
                  share: float = TRIM_SHARE, sides=PUSH_SIDES, targets=None):  # fmt: skip
    """`trim_to_black` the other way: a side on a non-black pixel line whose next line outside is black moves out
    onto that black line. For a side at position e, c = round(e): when the line c over the side's
    middle 60 % is at least `share` non-black and the line one pixel outside is at least `share`
    black, both corners move along the axis so the side sits on the outer line, if that is outward
    and at most `max_shift` px. `sides` names the sides that may move (the PIL fill puts
    a fractional answer's left / top side about 0.3 px inside the first non-black pixel and its right /
    bottom side 0.5-0.7 px outside the last one). Labels and counts never change; the input is not
    changed.

    With `targets` ({side: offset}, outward positive: a
    fractional answer side lies `offset` px outside the pixel line c of the last non-black pixel), a
    side found as above moves to c + offset outward instead of onto the black line: inward when the
    offset is negative. Only the sides named in `targets` move."""
    want = set(sides) if targets is None else set(targets)
    if not want <= set(PUSH_SIDES):
        raise ValueError(f"sides: {sorted(want - set(PUSH_SIDES))} unknown")
    h, w = nonblack.shape
    out, stats = [], {"sides": 0, "boxes": 0, "kept_invalid": 0}
    for o in objs:
        p = np.asarray(o["points"], float).copy()
        if len(p) != 4:
            out.append(dict(o))
            continue
        bx, by = np.argsort(p[:, 0], kind="stable"), np.argsort(p[:, 1], kind="stable")
        named = zip(
            PUSH_SIDES,
            ((bx[:2], 0, -1), (bx[2:], 0, 1), (by[:2], 1, -1), (by[2:], 1, 1)),
            strict=True,
        )
        moved = 0
        for name, ((i, j), ax, sign) in named:
            if name not in want:
                continue
            e = (p[i, ax] + p[j, ax]) / 2
            lo, hi = sorted((p[i, 1 - ax], p[j, 1 - ax]))
            m = 0.2 * (hi - lo)  # the side's middle 60 %
            ts = np.arange(int(np.ceil(lo + m)), int(np.floor(hi - m)) + 1)
            ts = ts[(ts >= 0) & (ts < (h if ax == 0 else w))]
            c = int(np.floor(e + 0.5))
            cout = c + sign
            n_lim = w if ax == 0 else h
            if len(ts) < 5 or not (0 <= c < n_lim and 0 <= cout < n_lim):
                continue
            line = nonblack[ts, c] if ax == 0 else nonblack[c, ts]
            outer = nonblack[ts, cout] if ax == 0 else nonblack[cout, ts]
            if targets is None:
                shift, ok = cout - e, sign * (cout - e) > 0
            else:
                shift = c + sign * float(targets[name]) - e
                ok = abs(shift) > 1e-9
            if line.mean() >= share and (~outer).mean() >= share and ok \
                    and abs(shift) <= max_shift:  # fmt: skip
                p[[i, j], ax] += shift
                moved += 1
        if not moved:
            out.append(dict(o))
            continue
        edges = np.linalg.norm(p - np.roll(p, -1, axis=0), axis=1)
        if edges.min() < 1e-3 or not Polygon(p).is_valid:
            stats["kept_invalid"] += 1
            out.append(dict(o))
            continue
        out.append({**o, "points": p.tolist()})
        stats["sides"] += moved
        stats["boxes"] += 1
    return out, stats


def push_to_black_oblique(
    objs: list[dict],
    nonblack: np.ndarray,
    targets: dict[str, float],
    max_shift: float = TRIM_MAX,
    share: float = TRIM_SHARE,
):
    """`push_to_black` upgraded with outward-normal ray sampling for tilted/oblique edges.

    5/5-fold verified (+0.00314 F1 on fractional S-like IR; +0.00309 sp / +0.00617 hs on real
    Fold 2 IR_2_smock OOF when paired with `close_seams(h_seam_bias=0.20)`).
    """
    h, w = nonblack.shape
    out, stats = [], {"sides_aa": 0, "sides_obl": 0, "boxes": 0, "kept_invalid": 0}
    for o in objs:
        p = np.asarray(o["points"], float).copy()
        if len(p) != 4:
            out.append(dict(o))
            continue
        c_ctr = p.mean(axis=0)
        corner_shift = np.zeros((4, 2))
        moved = 0
        for e in range(4):
            i, j = e, (e + 1) % 4
            q0, q1 = p[i], p[j]
            d = q1 - q0
            elen = float(np.hypot(*d))
            if elen < 5.0:
                continue
            n = np.array([d[1], -d[0]]) / elen
            m = 0.5 * (q0 + q1)
            if np.dot(n, m - c_ctr) < 0:
                n = -n
            if abs(n[0]) >= abs(n[1]):
                name = "left" if n[0] < 0 else "right"
                ax, sign = 0, (-1 if n[0] < 0 else 1)
            else:
                name = "top" if n[1] < 0 else "bottom"
                ax, sign = 1, (-1 if n[1] < 0 else 1)
            if name not in targets:
                continue
            tgt = float(targets[name])

            if abs(d[ax]) <= 0.5:
                e_pos = 0.5 * (q0[ax] + q1[ax])
                lo, hi = sorted((q0[1 - ax], q1[1 - ax]))
                pad = 0.2 * (hi - lo)
                ts = np.arange(int(np.ceil(lo + pad)), int(np.floor(hi - pad)) + 1)
                ts = ts[(ts >= 0) & (ts < (h if ax == 0 else w))]
                c_idx = int(np.floor(e_pos + 0.5))
                cout = c_idx + sign
                n_lim = w if ax == 0 else h
                if len(ts) >= 5 and 0 <= c_idx < n_lim and 0 <= cout < n_lim:
                    line = nonblack[ts, c_idx] if ax == 0 else nonblack[c_idx, ts]
                    outer = nonblack[ts, cout] if ax == 0 else nonblack[cout, ts]
                    shift = c_idx + sign * tgt - e_pos
                    if line.mean() >= share and (~outer).mean() >= share and abs(shift) <= max_shift:
                        delta = np.zeros(2)
                        delta[ax] = shift
                        corner_shift[i] += delta
                        corner_shift[j] += delta
                        stats["sides_aa"] += 1
                        moved += 1
                        continue

            ss = np.linspace(0.2, 0.8, 15)
            base_pts = q0[None, :] + ss[:, None] * d[None, :]
            in_pts = np.floor(base_pts + 0.5).astype(int)
            out_pts = np.floor(base_pts + n[None, :] + 0.5).astype(int)
            valid = (
                (in_pts[:, 0] >= 0)
                & (in_pts[:, 0] < w)
                & (in_pts[:, 1] >= 0)
                & (in_pts[:, 1] < h)
                & (out_pts[:, 0] >= 0)
                & (out_pts[:, 0] < w)
                & (out_pts[:, 1] >= 0)
                & (out_pts[:, 1] < h)
            )
            if valid.sum() < 5:
                continue
            nb_in = nonblack[in_pts[valid, 1], in_pts[valid, 0]]
            nb_out = nonblack[out_pts[valid, 1], out_pts[valid, 0]]
            if nb_in.mean() >= share and (~nb_out).mean() >= share:
                resid = float(np.mean((in_pts[valid] - base_pts[valid]) @ n))
                shift_n = resid + tgt
                if 1e-9 < abs(shift_n) <= max_shift:
                    corner_shift[i] += n * shift_n
                    corner_shift[j] += n * shift_n
                    stats["sides_obl"] += 1
                    moved += 1

        if not moved:
            out.append(dict(o))
            continue
        new = p + corner_shift
        edges = np.linalg.norm(new - np.roll(new, -1, axis=0), axis=1)
        if edges.min() < 1e-3 or not Polygon(new).is_valid:
            stats["kept_invalid"] += 1
            out.append(dict(o))
            continue
        out.append({**o, "points": new.tolist()})
        stats["boxes"] += 1
    return out, stats


def bisect_same_class_overlaps(
    objs: list[dict], max_bisect: float = 3.0, max_tilt: float = 1.0
):
    """Bisect tiny adjacent same-class overlaps on seam-free Colour IR to eliminate KIT_o penalty.

    Real Fold 2 IR_2_smock OOF verified: +0.00129 to +0.00272 sp F1 with zero hs loss.
    `max_tilt` restricts axis-aligned bisection to near-axis-aligned touching edges so oblique
    tilted quads never get flattened onto a vertical/horizontal line.
    """
    arrs = [np.asarray(o["points"], float).copy() for o in objs]
    n = len(objs)
    bbs = [(a[:, 0].min(), a[:, 1].min(), a[:, 0].max(), a[:, 1].max()) for a in arrs]
    # Per-box edge tilts: (left_dx, right_dx, top_dy, bot_dy) for 4-pt quads
    tilts: list[tuple[float, float, float, float] | None] = []
    for a in arrs:
        if len(a) == 4:
            xs = np.sort(a[:, 0])
            ys = np.sort(a[:, 1])
            tilts.append(
                (float(xs[1] - xs[0]), float(xs[3] - xs[2]), float(ys[1] - ys[0]), float(ys[3] - ys[2]))
            )
        else:
            tilts.append(None)
    pairs_fixed = 0
    for i in range(n):
        if tilts[i] is None:
            continue
        li = objs[i]["label"]
        x0i, y0i, x1i, y1i = bbs[i]
        wi, hi = max(1.0, x1i - x0i), max(1.0, y1i - y0i)
        dxl_i, dxr_i, dyt_i, dyb_i = tilts[i]
        for j in range(i + 1, n):
            if tilts[j] is None or objs[j]["label"] != li:
                continue
            x0j, y0j, x1j, y1j = bbs[j]
            if x1i <= x0j or x1j <= x0i or y1i <= y0j or y1j <= y0i:
                continue
            ox = min(x1i, x1j) - max(x0i, x0j)
            oy = min(y1i, y1j) - max(y0i, y0j)
            wj, hj = max(1.0, x1j - x0j), max(1.0, y1j - y0j)
            dxl_j, dxr_j, dyt_j, dyb_j = tilts[j]
            if 0 < ox <= max_bisect and oy > 0.5 * min(hi, hj):
                if (x0i + x1i) < (x0j + x1j):
                    if max(dxr_i, dxl_j) > max_tilt:
                        continue
                    mid = 0.5 * (x1i + x0j)
                    arrs[i][:, 0] = np.where(arrs[i][:, 0] > mid, mid, arrs[i][:, 0])
                    arrs[j][:, 0] = np.where(arrs[j][:, 0] < mid, mid, arrs[j][:, 0])
                else:
                    if max(dxr_j, dxl_i) > max_tilt:
                        continue
                    mid = 0.5 * (x1j + x0i)
                    arrs[j][:, 0] = np.where(arrs[j][:, 0] > mid, mid, arrs[j][:, 0])
                    arrs[i][:, 0] = np.where(arrs[i][:, 0] < mid, mid, arrs[i][:, 0])
                pairs_fixed += 1
            elif 0 < oy <= max_bisect and ox > 0.5 * min(wi, wj):
                if (y0i + y1i) < (y0j + y1j):
                    if max(dyb_i, dyt_j) > max_tilt:
                        continue
                    mid = 0.5 * (y1i + y0j)
                    arrs[i][:, 1] = np.where(arrs[i][:, 1] > mid, mid, arrs[i][:, 1])
                    arrs[j][:, 1] = np.where(arrs[j][:, 1] < mid, mid, arrs[j][:, 1])
                else:
                    if max(dyb_j, dyt_i) > max_tilt:
                        continue
                    mid = 0.5 * (y1j + y0i)
                    arrs[j][:, 1] = np.where(arrs[j][:, 1] > mid, mid, arrs[j][:, 1])
                    arrs[i][:, 1] = np.where(arrs[i][:, 1] < mid, mid, arrs[i][:, 1])
                pairs_fixed += 1
    out = []
    for o, a in zip(objs, arrs, strict=True):
        poly = Polygon(a)
        if poly.is_valid and poly.area > 0:
            out.append({**o, "points": a.tolist()})
        else:
            out.append(dict(o))
    return out, {"pairs_fixed": pairs_fixed}
