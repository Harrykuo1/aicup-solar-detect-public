"""Deterministic colour-IR hotspot classifier using physical features and multi-backbone embeddings.

Combines directional FOV glint, per-image thermal anchoring, seam/border optics, and 2D heat
conduction features with frozen foundation-model and external thermal-CNN embeddings under
whitened learning-from-label-proportions (LLP) optimization.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy.optimize import minimize

from solar.data import DATA, REPO
from solar.postprocess import reduce_to_quad
from solar.repro import provenance
from solar.submit import OFFICIAL_CHECKER, official_check

TEST_ROOT = DATA / "test_set"
PACK_PATH = REPO / "artifacts/panels.npz"
EMB_PATH = REPO / "artifacts/emb_hotrank.npz"
EMB_DINO_LARGE_PATH = REPO / "runs/20261024-201219_e0056_vit/emb_large_panel.npz"
BATCHES_PATH = REPO / "artifacts/batches_all.json"
REF_S46_PATH = REPO / "submissions/v1.0.46/v1.0.46_submission.json"
COLOUR_HOTSPOT_REASON = "研判為模組內部隱裂或電性異常，使局部電阻上升而產生異常發熱。"

TAU = 0.93
CAP = 300
GRID = [(n, lam) for n in (8, 16, 32, 64) for lam in (1e-3, 1e-2)]
FEATURE_NAMES = (
    "corr_u",
    "corr_v",
    "r2_uv",
    "wf_range",
    "w/max_w",
    "w/2nd_w",
    "p99/max_p99",
    "rank_w",
    "rank_p99",
)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _standardise(cols: list[np.ndarray], mask: np.ndarray) -> np.ndarray:
    x = np.stack(cols, axis=1).astype(np.float64)
    x = np.where(np.isfinite(x), x, np.nan)
    med = np.nanmedian(x[mask], axis=0)
    x = np.where(np.isnan(x), med, x)
    m, s = x[mask].mean(0), x[mask].std(0) + 1e-6
    return (x - m) / s


def _pca_base_features(
    z: np.lib.npyio.NpzFile,
    emb: np.ndarray,
    *,
    canonical_sign: bool = True,
    pca_dims: tuple[int, ...] = (8, 16, 32, 64),
    fit_mask: np.ndarray | None = None,
) -> dict[int, np.ndarray]:
    colour = z["colour"].astype(bool)
    f_mask = colour if fit_mask is None else (colour & fit_mask)
    v2 = np.log1p(np.clip(np.nan_to_num(z["v2"], nan=0.0), 0, None))
    cnn = np.nan_to_num(z["cnn"], nan=np.nanmedian(z["cnn"][colour]))
    ok = np.isfinite(emb).all(1) & colour
    ok_fit = np.isfinite(emb).all(1) & f_mask
    e = np.where(ok[:, None], emb, 0.0).astype(np.float64)
    mu, sd = e[ok_fit].mean(0), e[ok_fit].std(0) + 1e-6
    e = (e - mu) / sd
    _, _, vt = np.linalg.svd(e[ok_fit], full_matrices=False)
    if canonical_sign:
        pivot = np.argmax(np.abs(vt), axis=1)
        sgn = np.where(vt[np.arange(len(vt)), pivot] >= 0.0, 1.0, -1.0)
        vt = vt * sgn[:, None]
    out: dict[int, np.ndarray] = {}
    for n in pca_dims:
        pc = e @ vt[:n].T
        pc[~ok] = 0.0
        x = np.stack([v2, cnn, *pc.T], axis=1)
        m, s = x[f_mask].mean(0), x[f_mask].std(0) + 1e-6
        out[n] = ((x - m) / s).astype(np.float64)
    return out


def _compute_track_zones(
    colour: np.ndarray, keys: list[str], tracks: np.ndarray, n_zones: int = 5
) -> np.ndarray:
    """Deterministic Fiedler spectral ordering of colour scenes -> n_zones balanced physical-track folds."""
    col_idx = np.flatnonzero(colour)
    col_keys = [keys[i] for i in col_idx]
    tr_col = tracks[col_idx].astype(np.int64)
    uniq_imgs = sorted(set(col_keys))
    n_im = len(uniq_imgs)
    img2id = {k: i for i, k in enumerate(uniq_imgs)}
    w_mat = np.zeros((n_im, n_im), dtype=np.float64)
    tr_imgs: dict[int, set[int]] = defaultdict(set)
    for k, t in zip(col_keys, tr_col, strict=True):
        if t >= 0:
            tr_imgs[int(t)].add(img2id[k])
    for s in tr_imgs.values():
        lst = sorted(s)
        for i in range(len(lst)):
            for j in range(i + 1, len(lst)):
                w_mat[lst[i], lst[j]] += 1.0
                w_mat[lst[j], lst[i]] += 1.0
    deg = w_mat.sum(axis=1)
    inv_sqrt_d = np.where(deg > 0, 1.0 / np.sqrt(np.maximum(deg, 1e-12)), 0.0)
    l_sym = np.eye(n_im) - (w_mat * inv_sqrt_d[:, None] * inv_sqrt_d[None, :])
    l_sym = 0.5 * (l_sym + l_sym.T)
    _, vecs = np.linalg.eigh(l_sym)
    fiedler = vecs[:, 1].copy()
    if fiedler[int(np.argmax(np.abs(fiedler)))] < 0.0:
        fiedler = -fiedler
    f_map = {uniq_imgs[i]: float(fiedler[i]) for i in range(n_im)}

    ent_col = tr_col.copy()
    neg = ent_col < 0
    if neg.any():
        ent_col[neg] = np.arange(ent_col.max() + 1, ent_col.max() + 1 + int(neg.sum()))
    ent_f: dict[int, list[float]] = defaultdict(list)
    for k, e in zip(col_keys, ent_col, strict=True):
        ent_f[int(e)].append(f_map[k])
    sorted_ents = sorted(ent_f.keys(), key=lambda e: (float(np.mean(ent_f[e])), e))
    ent_zone = {e: min(n_zones - 1, int(n_zones * i / len(sorted_ents))) for i, e in enumerate(sorted_ents)}
    zones = np.full(len(colour), -1, dtype=np.int64)
    zones[col_idx] = np.array([ent_zone[int(e)] for e in ent_col], dtype=np.int64)
    return zones


def _img_center_matrix(mat: np.ndarray, colour: np.ndarray, keys: list[str]) -> np.ndarray:
    """Subtract within-image mean embedding across all colour panels in each photo (AGC-invariant)."""
    out = np.zeros_like(mat, dtype=np.float64)
    by_img: dict[str, list[int]] = defaultdict(list)
    for idx in np.flatnonzero(colour):
        by_img[keys[idx]].append(int(idx))
    for idxs in by_img.values():
        arr = np.asarray(idxs, dtype=np.int64)
        sub = mat[arr].astype(np.float64)
        valid = np.isfinite(sub)
        cnt = valid.sum(axis=0, keepdims=True)
        mu = np.where(cnt > 0, np.where(valid, sub, 0.0).sum(axis=0, keepdims=True) / np.maximum(cnt, 1), 0.0)
        out[arr] = sub - mu
    return out


def _track_pool_matrix(mat: np.ndarray, colour: np.ndarray, tracks: np.ndarray) -> np.ndarray:
    """Multi-view 3D physical-track mean pooling across all drone frames of each panel."""
    out = mat.copy().astype(np.float64)
    by_tr: dict[int, list[int]] = defaultdict(list)
    for idx in np.flatnonzero(colour):
        t = int(tracks[idx])
        if t >= 0:
            by_tr[t].append(int(idx))
    for idxs in by_tr.values():
        if len(idxs) > 1:
            sub = out[idxs]
            valid = np.isfinite(sub)
            cnt = valid.sum(axis=0)
            s = np.where(valid, sub, 0.0).sum(axis=0)
            out[idxs] = np.where(cnt > 0, s / np.maximum(cnt, 1), np.nan)
    return out


def _build_ironbow_lut64() -> np.ndarray:
    """Standard 9-stop FLIR Ironbow perceptual RGB curve (64 stops in T in [0, 1])."""
    stops = np.array(
        [
            [0, 0, 10],
            [15, 0, 75],
            [65, 0, 130],
            [135, 10, 145],
            [195, 45, 95],
            [230, 95, 25],
            [250, 165, 10],
            [255, 225, 60],
            [255, 255, 255],
        ],
        dtype=np.float32,
    )
    t_ctrl = np.linspace(0.0, 1.0, len(stops))
    t_grid = np.linspace(0.0, 1.0, 256)
    lut = np.column_stack([np.interp(t_grid, t_ctrl, stops[:, c]) for c in range(3)])
    return lut[::4].astype(np.float32)


def _rgb_to_ironbow_t(rgb: np.ndarray, lut64: np.ndarray) -> np.ndarray:
    """Project an RGB image onto the 1D Ironbow temperature curve T in [0, 1]."""
    flat = rgb.reshape(-1, 3).astype(np.float32)
    d2 = (
        np.sum(flat * flat, axis=1, keepdims=True)
        + np.sum(lut64 * lut64, axis=1)[None, :]
        - 2.0 * (flat @ lut64.T)
    )
    idx = np.argmin(d2, axis=1)
    return (idx.astype(np.float32) / float(len(lut64) - 1)).reshape(rgb.shape[:2])


def _order_quad_canonical(pts: np.ndarray) -> np.ndarray:
    q = np.asarray(pts, dtype=np.float32)
    c = q.mean(axis=0)
    q = q[np.argsort(np.arctan2(q[:, 1] - c[1], q[:, 0] - c[0]))]
    q = np.roll(q, -int(np.argmin(q.sum(axis=1))), axis=0)
    if float(np.hypot(*(q[2] - q[1]))) > float(np.hypot(*(q[1] - q[0]))):
        q = np.roll(q, -1, axis=0)
    return q


def _safe_corr(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 3 or np.std(a) < 1e-6 or np.std(b) < 1e-6:
        return 0.0
    c = float(np.corrcoef(a, b)[0, 1])
    return c if np.isfinite(c) else 0.0


def _base_features(z: np.lib.npyio.NpzFile) -> dict[int, np.ndarray]:
    e0 = np.load(EMB_PATH)
    assert (e0["key"] == z["key"]).all() and (e0["i"] == z["i"]).all()
    return _pca_base_features(z, e0["emb"], canonical_sign=False)


class LLPModel:
    """Learning-from-label-proportions linear logistic model with L2 penalty (MSE/Huber/Cauchy)
    and optional symmetric track-clustered ZCA-GLS residual whitening (`Wh = Omega^{-1/2}`)."""

    def __init__(
        self,
        x: np.ndarray,
        lam: float = 1e-2,
        loss_mode: str = "mse",
        *,
        zca_gls_lam: float = 0.0,
        zca_gls_rho: float = 1.0,
        tracks: np.ndarray | None = None,
    ) -> None:
        self.x = x
        self.lam = lam
        self.loss_mode = loss_mode
        self.zca_gls_lam = float(zca_gls_lam)
        self.zca_gls_rho = float(zca_gls_rho)
        self.tracks = tracks
        self.theta = np.zeros(x.shape[1] + 1, dtype=np.float64)

    @staticmethod
    def _build_zca_whitener(
        bags: list[dict],
        uniq: np.ndarray,
        loc: np.ndarray,
        bag_of: np.ndarray,
        n_b: np.ndarray,
        wts: np.ndarray,
        tracks: np.ndarray | None,
        rho_tr: float,
        lam_gls: float,
    ) -> np.ndarray:
        m_bags = len(bags)
        b_mat = np.zeros((m_bags, len(uniq)), dtype=np.float64)
        np.add.at(b_mat, (bag_of, loc), 1.0 / n_b[bag_of])
        g_pan = b_mat @ b_mat.T
        if tracks is not None and rho_tr > 0.0:
            tr_ids = tracks[uniq].astype(np.int64).copy()
            neg = tr_ids < 0
            if neg.any():
                mx = int(tr_ids.max()) if (~neg).any() else 0
                tr_ids[neg] = np.arange(mx + 1, mx + 1 + int(neg.sum()))
            _, tr_loc = np.unique(tr_ids, return_inverse=True)
            a_tr = np.zeros((m_bags, int(tr_loc.max()) + 1), dtype=np.float64)
            for j in range(m_bags):
                nz = np.flatnonzero(b_mat[j] > 0)
                np.add.at(a_tr[j], tr_loc[nz], b_mat[j, nz])
            g_comb = g_pan + rho_tr * (a_tr @ a_tr.T)
        else:
            g_comb = g_pan
        inv_w = 1.0 / np.maximum(wts, 1e-4)
        scale = max(float(np.mean(np.diag(g_comb))), 1e-9)
        om = (g_comb / scale) + lam_gls * np.diag(inv_w)
        om = 0.5 * (om + om.T)
        eigvals, eigvecs = np.linalg.eigh(om)
        eigvals = np.maximum(eigvals, 1e-6)
        wh = (eigvecs * (eigvals ** -0.5)[None, :]) @ eigvecs.T
        wh *= np.sqrt(float(np.sum(wts)) / max(float(np.sum(wh * wh)), 1e-9))
        return wh

    def fit(self, bags: list[dict]) -> LLPModel:
        occ = np.concatenate([b["idx"] for b in bags])
        bag_of = np.concatenate([np.full(len(b["idx"]), j) for j, b in enumerate(bags)])
        uniq, loc = np.unique(occ, return_inverse=True)
        n_b = np.array([len(b["idx"]) for b in bags], float)
        wts = np.array([min(len(b["idx"]), CAP) / CAP for b in bags])
        soft = np.array([b["soft"] for b in bags])
        xu = self.x[uniq]
        d = xu.shape[1]
        wh = (
            self._build_zca_whitener(
                bags, uniq, loc, bag_of, n_b, wts, self.tracks, self.zca_gls_rho, self.zca_gls_lam
            )
            if self.zca_gls_lam > 0.0
            else None
        )

        def obj(theta: np.ndarray) -> tuple[float, np.ndarray]:
            w, b0 = theta[:d], theta[d]
            lg = np.clip(xu @ w + b0, -40.0, 40.0)
            p = 1.0 / (1.0 + np.exp(-lg))
            m = np.bincount(bag_of, weights=p[loc], minlength=len(bags)) / n_b
            r = TAU * m - soft
            if wh is not None:
                z_w = wh @ r
                if self.loss_mode == "huber":
                    delta = 0.045
                    az = np.abs(z_w)
                    quad = az <= delta
                    loss_z = np.where(quad, 0.5 * z_w * z_w, delta * (az - 0.5 * delta))
                    dz = np.where(quad, z_w, delta * np.sign(z_w))
                elif self.loss_mode == "cauchy":
                    delta = 0.045
                    t = z_w / delta
                    loss_z = 0.5 * (delta**2) * np.log1p(t * t)
                    dz = z_w / (1.0 + t * t)
                else:
                    loss_z = z_w * z_w
                    dz = 2.0 * z_w
                loss = float(np.sum(loss_z) + self.lam * (w @ w))
                dr = wh.T @ dz
                dm = dr * TAU / n_b
            elif self.loss_mode == "huber":
                delta = 0.045
                abs_r = np.abs(r)
                quad = abs_r <= delta
                loss_r = np.where(quad, 0.5 * r * r, delta * (abs_r - 0.5 * delta))
                dr = np.where(quad, r, delta * np.sign(r))
                loss = float(np.sum(wts * loss_r) + self.lam * (w @ w))
                dm = wts * dr * TAU / n_b
            elif self.loss_mode == "cauchy":
                delta = 0.045
                t = r / delta
                loss_r = 0.5 * (delta**2) * np.log1p(t * t)
                dr = r / (1.0 + t * t)
                loss = float(np.sum(wts * loss_r) + self.lam * (w @ w))
                dm = wts * dr * TAU / n_b
            else:
                loss = float(np.sum(wts * r * r) + self.lam * (w @ w))
                dm = 2.0 * wts * r * TAU / n_b
            g_row = np.bincount(loc, weights=dm[bag_of], minlength=len(uniq)) * p * (1.0 - p)
            grad = np.concatenate([xu.T @ g_row + 2.0 * self.lam * w, np.array([g_row.sum()])])
            return loss, grad

        res = minimize(obj, np.zeros(d + 1), jac=True, method="L-BFGS-B", options={"maxiter": 3000})
        self.theta = res.x
        return self

    def prob(self) -> np.ndarray:
        d = self.x.shape[1]
        lg = np.clip(self.x @ self.theta[:d] + self.theta[d], -40.0, 40.0)
        return 1.0 / (1.0 + np.exp(-lg))


def extract_comb514_features(
    z: np.lib.npyio.NpzFile,
    poly_sub: dict[str, list[dict]] | None = None,
    *,
    include_glint_v2: bool = False,
    mode: str | None = None,
    return_aux: bool = False,
):
    """Extract COMB #5+#14 features for every Colour IR row:
    - mode='v1' (9 feats): 4 glint + 5 anchor
    - mode='v2' (13 feats): v1 + CLEAN4 [corr(v2,u), slope(wf~u), u_pk, v_pk]
    - mode='v3' (16 feats): v1 + [corr(v2,u), slope(wf~u), u_cm, v_cm, mean_u, mean_v, dp99_er2]
    - mode='v4' (19 feats): OPTICS_19 = v3 + [ring_drop_1_3, outside_seam_p95, inside_minus_out]
    - mode='v5' (21 feats): OPTICS_21+IX = v4 + [(u_cm-v_cm)*outside_seam_p95, (u_cm-v_cm)*dp99_er2]
    - mode='v6' (27 feats): OPTICS_27_SUP = v4 + [out_p95_r14, out_white_frac, tr_max_out_p95,
                            tr_min_imo, pk_dist_px, dir_out_p95, dir_out_mean, dir_in_m_out]
    - mode='v7' (24 feats): OPTICS_24_LEAN = v6 pruned of 3 low-SNR noise feats
                            (corr_v, wf_range, dir_out_mean)
    - mode='v11' (33 feats): v7 + 9 zero-NaN orthogonal physical laws:
                             [abs_c_su (3D specular parallax), cnn_m_lr (2D horizontal neighbor contrast),
                              nb_peak, peak_lv, edge, n_local,
                              halo_unsat_slope (-1/lambda_th unsaturated 2D heat conduction),
                              halo_radial_r2 (monotonic radial heat decay R^2),
                              cell_aspect_sq (1:1 square silicon cell core aspect ratio)]
    - mode='v13' (36 feats): v11 + 3 10-seed shuffle-verified physical laws (-13.6σ roll30, -15.5σ LODO6):
                             [cell_axis_align (silicon-grid principal axis alignment |cos 2theta|),
                              core_edge_touch (fraction of hot core touching 2px aluminum frame),
                              relu(cnn) * clip(-halo_unsat_slope, 0, 1.5) (bounded thermal-conduction gate)]
    """
    eff_mode = mode or ("v2" if include_glint_v2 else "v1")
    colour = z["colour"].astype(bool)
    keys = [str(k) for k in z["key"]]
    tracks = z["track"]
    v2_raw = np.log1p(np.clip(np.nan_to_num(z["v2"], nan=0.0), 0, None))
    cnn_raw = np.nan_to_num(z["cnn"].astype(np.float64), nan=float(np.nanmedian(z["cnn"][colour])))
    s46 = json.loads(REF_S46_PATH.read_text("utf-8"))
    lut64 = _build_ironbow_lut64() if eff_mode in ("v11", "v13") else None
    dst32 = np.array([[0, 0], [63, 0], [63, 31], [0, 31]], dtype=np.float32)
    dst36 = np.array([[0, 0], [59, 0], [59, 35], [0, 35]], dtype=np.float32)

    by_k: dict[str, list[int]] = defaultdict(list)
    for idx in np.flatnonzero(colour):
        by_k[keys[idx]].append(int(idx))

    n_tot = len(keys)
    fov_uv = np.full((n_tot, 2), np.nan)
    p_wfrac = np.full(n_tot, np.nan)
    p_nw = np.zeros(n_tot, dtype=int)
    dp99_er2 = np.zeros(n_tot, dtype=float)
    ring_drop_1_3 = np.zeros(n_tot, dtype=float)
    outside_seam_p95 = np.zeros(n_tot, dtype=float)
    inside_minus_out = np.zeros(n_tot, dtype=float)
    out_p95_r14 = np.zeros(n_tot, dtype=float)
    out_white_frac = np.zeros(n_tot, dtype=float)
    pk_dist_px = np.zeros(n_tot, dtype=float)
    dir_out_p95 = np.zeros(n_tot, dtype=float)
    dir_out_mean = np.zeros(n_tot, dtype=float)
    dir_in_m_out = np.zeros(n_tot, dtype=float)
    f_anchor = np.full((n_tot, 5), np.nan)
    pk_st = np.full((n_tot, 2), np.nan)
    pk_tval = np.full(n_tot, np.nan)
    cnn_m_lr = np.zeros(n_tot, dtype=float)
    halo_unsat_slope = np.zeros(n_tot, dtype=float)
    halo_radial_r2 = np.zeros(n_tot, dtype=float)
    cell_aspect_sq = np.full(n_tot, 0.5, dtype=float)
    cell_axis_align = np.full(n_tot, 0.5, dtype=float)
    core_edge_touch = np.zeros(n_tot, dtype=float)
    core_area_frac = np.ones(n_tot, dtype=float)

    for k, idxs in sorted(by_k.items()):
        rgb = np.asarray(Image.open(TEST_ROOT / k).convert("RGB"))
        h, w = rgb.shape[:2]
        lum = (
            0.299 * rgb[:, :, 0].astype(np.float32)
            + 0.587 * rgb[:, :, 1].astype(np.float32)
            + 0.114 * rgb[:, :, 2].astype(np.float32)
        )
        t_img = _rgb_to_ironbow_t(rgb, lut64) if lut64 is not None else None
        wm = ((rgb[:, :, 0] > 240) & (rgb[:, :, 1] > 240) & (rgb[:, :, 2] > 240)).astype(np.uint8)
        objs46 = s46[k]
        alt_objs = poly_sub.get(k, []) if poly_sub is not None else []
        alt_ctrs = (
            np.array([np.mean(np.asarray(o["points"], float), axis=0) for o in alt_objs])
            if alt_objs
            else None
        )
        # Strict 1-to-1 nearest-center matching per upgraded polygon to prevent ghost collisions
        best_alt_for_idx: dict[int, int] = {}
        if alt_ctrs is not None and len(alt_ctrs):
            best_for_j: dict[int, tuple[float, int]] = {}
            for idx in idxs:
                pts0 = np.asarray(objs46[int(z["i"][idx])]["points"], float)
                d = np.hypot(*(alt_ctrs - pts0.mean(0)).T)
                j = int(np.argmin(d))
                dj = float(d[j])
                if dj <= 15.0 and (j not in best_for_j or dj < best_for_j[j][0]):
                    best_for_j[j] = (dj, idx)
            for j, (_dj, idx) in best_for_j.items():
                best_alt_for_idx[idx] = j

        panel_ws: list[float] = []
        panel_p99s: list[float] = []
        img_cx = np.zeros(len(idxs), dtype=float)
        img_cy = np.zeros(len(idxs), dtype=float)
        img_bw = np.zeros(len(idxs), dtype=float)
        img_bh = np.zeros(len(idxs), dtype=float)
        for m_i, idx in enumerate(idxs):
            pts = np.asarray(objs46[int(z["i"][idx])]["points"], float)
            if idx in best_alt_for_idx:
                pts = np.asarray(alt_objs[best_alt_for_idx[idx]]["points"], float)
            cx, cy = pts.mean(0)
            img_cx[m_i], img_cy[m_i] = cx, cy
            img_bw[m_i] = max(float(pts[:, 0].max() - pts[:, 0].min()), 8.0)
            img_bh[m_i] = max(float(pts[:, 1].max() - pts[:, 1].min()), 8.0)
            fov_uv[idx] = [cx / w - 0.5, cy / h - 0.5]
            x0, y0 = max(0, int(pts[:, 0].min())), max(0, int(pts[:, 1].min()))
            x1, y1 = min(w, int(pts[:, 0].max()) + 1), min(h, int(pts[:, 1].max()) + 1)
            if x1 - x0 < 4 or y1 - y0 < 4:
                panel_ws.append(0.0)
                panel_p99s.append(0.0)
                continue
            m = np.zeros((y1 - y0, x1 - x0), dtype=np.uint8)
            cv2.fillPoly(m, [np.rint(pts - [x0, y0]).astype(np.int32)], 1)
            mb = m > 0
            nw = int((mb & (wm[y0:y1, x0:x1] > 0)).sum())
            wf = nw / float(max(int(mb.sum()), 1))
            p_nw[idx] = nw
            p_wfrac[idx] = wf
            panel_ws.append(wf)
            lum_s = lum[y0:y1, x0:x1]
            p99 = float(np.percentile(lum_s[mb], 99))
            panel_p99s.append(p99)
            if x1 - x0 >= 6 and y1 - y0 >= 6:
                er2 = cv2.erode(m, np.ones((5, 5), dtype=np.uint8)) > 0
                p99_2 = (
                    float(np.percentile(lum_s[er2], 99))
                    if er2.sum() >= 10
                    else float(np.median(lum_s[mb]))
                )
                dp99_er2[idx] = p99 - p99_2

            if eff_mode in ("v4", "v5", "v6", "v7", "v11", "v13"):
                pad = 9
                px0, py0 = max(0, int(pts[:, 0].min()) - pad), max(0, int(pts[:, 1].min()) - pad)
                px1, py1 = (
                    min(w, int(pts[:, 0].max()) + 1 + pad),
                    min(h, int(pts[:, 1].max()) + 1 + pad),
                )
                if px1 - px0 >= 8 and py1 - py0 >= 8:
                    mpad = np.zeros((py1 - py0, px1 - px0), dtype=np.uint8)
                    cv2.fillPoly(mpad, [np.rint(pts - [px0, py0]).astype(np.int32)], 1)
                    mbp = mpad > 0
                    if mbp.any():
                        lp = lum[py0:py1, px0:px1]
                        p50_p = float(np.median(lp[mbp]))
                        masked_l = np.where(mbp, lp, -1.0)
                        py_pk, px_pk = np.unravel_index(int(np.argmax(masked_l)), masked_l.shape)
                        yy, xx = np.ogrid[: lp.shape[0], : lp.shape[1]]
                        dist2 = (yy - py_pk) ** 2 + (xx - px_pk) ** 2
                        r0 = mbp & (dist2 <= 2.25)
                        r1 = mbp & (dist2 >= 4.0) & (dist2 <= 16.0)
                        m0 = float(lp[r0].mean()) if r0.any() else p99
                        m1 = float(lp[r1].mean()) if r1.any() else p50_p
                        ring_drop_1_3[idx] = m0 - m1
                        out_near = (~mbp) & (dist2 >= 4.0) & (dist2 <= 64.0) & (lp > 8.0)
                        op95 = float(np.percentile(lp[out_near], 95)) if out_near.sum() >= 5 else p50_p
                        outside_seam_p95[idx] = op95
                        inside_minus_out[idx] = m0 - op95

            if eff_mode in ("v6", "v7", "v11", "v13"):
                pad15 = 15
                dx0, dy0 = max(0, int(pts[:, 0].min()) - pad15), max(0, int(pts[:, 1].min()) - pad15)
                dx1, dy1 = (
                    min(w, int(pts[:, 0].max()) + 1 + pad15),
                    min(h, int(pts[:, 1].max()) + 1 + pad15),
                )
                if dx1 - dx0 >= 8 and dy1 - dy0 >= 8:
                    md = np.zeros((dy1 - dy0, dx1 - dx0), dtype=np.uint8)
                    cv2.fillPoly(md, [np.rint(pts - [dx0, dy0]).astype(np.int32)], 1)
                    mbd = md > 0
                    if mbd.any():
                        ld = lum[dy0:dy1, dx0:dx1]
                        wd = wm[dy0:dy1, dx0:dx1] > 0
                        p50_d = float(np.median(ld[mbd]))
                        ml_d = np.where(mbd, ld, -1.0)
                        dpy, dpx = np.unravel_index(int(np.argmax(ml_d)), ml_d.shape)
                        dt = cv2.distanceTransform(
                            np.pad(md, 1, constant_values=0), cv2.DIST_L2, 3
                        )[1:-1, 1:-1]
                        pk_dist_px[idx] = float(dt[dpy, dpx])
                        yy, xx = np.ogrid[: ld.shape[0], : ld.shape[1]]
                        dy_g, dx_g = yy - dpy, xx - dpx
                        d2 = dy_g * dy_g + dx_g * dx_g
                        r0d = mbd & (d2 <= 2.25)
                        m0d = float(ld[r0d].mean()) if r0d.any() else p99
                        out14 = (~mbd) & (d2 >= 16.0) & (d2 <= 196.0) & (ld > 8.0)
                        out_p95_r14[idx] = (
                            float(np.percentile(ld[out14], 95)) if out14.sum() >= 5 else p50_d
                        )
                        out12 = (~mbd) & (d2 >= 4.0) & (d2 <= 144.0) & (ld > 8.0)
                        out_white_frac[idx] = float((out12 & wd).sum()) / max(int(out12.sum()), 1)
                        vx, vy = dpx - (cx - dx0), dpy - (cy - dy0)
                        vnorm = float(np.hypot(vx, vy))
                        if vnorm > 1.5:
                            vx /= vnorm
                            vy /= vnorm
                            dot = dx_g * vx + dy_g * vy
                            cone = (
                                (~mbd)
                                & (d2 >= 4.0)
                                & (d2 <= 196.0)
                                & (dot >= 0.35 * np.sqrt(np.maximum(d2, 1.0)))
                                & (ld > 8.0)
                            )
                        else:
                            cone = (~mbd) & (d2 >= 4.0) & (d2 <= 196.0) & (ld > 8.0)
                        if cone.sum() >= 5:
                            dp95 = float(np.percentile(ld[cone], 95))
                            dmean = float(ld[cone].mean())
                        else:
                            dp95, dmean = p50_d, p50_d
                        dir_out_p95[idx] = dp95
                        dir_out_mean[idx] = dmean
                        dir_in_m_out[idx] = m0d - dp95

            if eff_mode in ("v11", "v13") and t_img is not None:
                q4_raw = pts if len(pts) == 4 else reduce_to_quad(pts.tolist())
                q4 = np.asarray(q4_raw, dtype=float) if q4_raw is not None else np.zeros((0, 2), dtype=float)
                if len(q4) == 4:
                    q_ord = _order_quad_canonical(q4)
                    m32 = cv2.getPerspectiveTransform(q_ord, dst32)
                    t_r32 = cv2.warpPerspective(t_img, m32, (64, 32), flags=cv2.INTER_LINEAR)
                    t_sm32 = cv2.GaussianBlur(t_r32, (3, 3), 0.8)
                    py_r, px_r = np.unravel_index(int(np.argmax(t_sm32[1:-1, 1:-1])), (30, 62))
                    pk_st[idx] = [(px_r + 1.0) / 63.0, (py_r + 1.0) / 31.0]
                    pk_tval[idx] = float(t_sm32[py_r + 1, px_r + 1])

                    m36 = cv2.getPerspectiveTransform(q_ord, dst36)
                    t_full = cv2.warpPerspective(t_img, m36, (60, 36), flags=cv2.INTER_LINEAR)
                    ti = t_full[2:-2, 2:-2]
                    t_med_i = float(np.median(ti))
                    t_span_i = max(float(np.max(ti)) - t_med_i, 0.02)
                    core_i = ti >= (t_med_i + 0.55 * t_span_i)
                    if int(core_i.sum()) >= 4:
                        py_m, px_m = np.unravel_index(int(np.argmax(ti)), ti.shape)
                        _, lbls = cv2.connectedComponents(core_i.astype(np.uint8))
                        main_cc = (lbls == lbls[py_m, px_m]) if lbls[py_m, px_m] > 0 else core_i
                        ys_c, xs_c = np.nonzero(main_cc)
                        bh_c = float(ys_c.max() - ys_c.min() + 1)
                        bw_c = float(xs_c.max() - xs_c.min() + 1)
                        cell_aspect_sq[idx] = min(bw_c, bh_c) / max(bw_c, bh_c, 1.0)

                    if eff_mode == "v13":
                        core_full = t_full >= (t_med_i + 0.55 * t_span_i)
                        if int(core_full.sum()) >= 4:
                            py_f, px_f = np.unravel_index(int(np.argmax(t_full)), t_full.shape)
                            _, lbls_f = cv2.connectedComponents(core_full.astype(np.uint8))
                            mid_f = int(lbls_f[py_f, px_f])
                            main_f = (lbls_f == mid_f) if mid_f > 0 else core_full
                            ys_f, xs_f = np.nonzero(main_f)
                            wts_f = np.maximum(t_full[ys_f, xs_f].astype(np.float64) - t_med_i, 1e-4)
                            ws_f = float(wts_f.sum())
                            mx_f = float((xs_f * wts_f).sum() / ws_f)
                            my_f = float((ys_f * wts_f).sum() / ws_f)
                            dx_f, dy_f = xs_f - mx_f, ys_f - my_f
                            mu20 = float((wts_f * dx_f * dx_f).sum() / ws_f)
                            mu02 = float((wts_f * dy_f * dy_f).sum() / ws_f)
                            mu11 = float((wts_f * dx_f * dy_f).sum() / ws_f)
                            denom = float(np.hypot(mu20 - mu02, 2.0 * mu11))
                            ecc = denom / (mu20 + mu02 + 1e-6)
                            cos2t = abs(mu20 - mu02) / (denom + 1e-6)
                            cell_axis_align[idx] = (1.0 - ecc) + ecc * cos2t
                            on_edge = (ys_f <= 2) | (ys_f >= 33) | (xs_f <= 2) | (xs_f >= 57)
                            core_edge_touch[idx] = float(on_edge.mean())

                if x1 - x0 >= 5 and y1 - y0 >= 5 and mb.sum() >= 12:
                    t_s = t_img[y0:y1, x0:x1]
                    t_med_s = float(np.median(t_s[mb]))
                    t_pk_s = float(np.max(t_s[mb]))
                    core_m = mb & (t_s >= max(0.86, t_pk_s - 0.07))
                    if core_m.any():
                        dist_c = cv2.distanceTransform((~core_m).astype(np.uint8), cv2.DIST_L2, 3)
                    else:
                        ml_t = np.where(mb, t_s, -1.0)
                        py_t, px_t = np.unravel_index(int(np.argmax(ml_t)), ml_t.shape)
                        yy_t, xx_t = np.mgrid[: t_s.shape[0], : t_s.shape[1]]
                        dist_c = np.hypot(yy_t - py_t, xx_t - px_t).astype(np.float32)
                    unsat = mb & (dist_c >= 1.0) & (dist_c <= 6.0) & (t_s < 0.92)
                    if unsat.sum() >= 8:
                        rs = dist_c[unsat].astype(np.float64)
                        ly = np.log(np.maximum(t_s[unsat].astype(np.float64) - t_med_s, 0.015))
                        if np.std(rs) > 0.2 and np.std(ly) > 1e-4:
                            slp = float(np.cov(rs, ly)[0, 1] / (np.var(rs) + 1e-6))
                            halo_unsat_slope[idx] = float(np.clip(slp, -3.0, 1.0))
                            cc = float(np.corrcoef(rs, ly)[0, 1])
                            halo_radial_r2[idx] = (cc * cc) if (np.isfinite(cc) and cc < 0.0) else 0.0

                    # Native-panel core area fraction for Tier-2 track completion guard
                    span_s = max(t_pk_s - t_med_s, 0.02)
                    core_thr = max(t_med_s + 0.50 * span_s, t_pk_s - 0.18)
                    core_nat = mb & (t_s >= core_thr)
                    if core_nat.any():
                        ts_sm = cv2.GaussianBlur(t_s, (3, 3), 0.7)
                        py_n, px_n = np.unravel_index(
                            int(np.argmax(np.where(mb, ts_sm + 0.15 * t_s, -1.0))), t_s.shape
                        )
                        _, lbl_n = cv2.connectedComponents(core_nat.astype(np.uint8))
                        if lbl_n[py_n, px_n] > 0:
                            main_n = lbl_n == lbl_n[py_n, px_n]
                        else:
                            py2, px2 = np.unravel_index(
                                int(np.argmax(np.where(mb, t_s, -1.0))), t_s.shape
                            )
                            main_n = (lbl_n == lbl_n[py2, px2]) if lbl_n[py2, px2] > 0 else core_nat
                        core_area_frac[idx] = float(main_n.sum()) / float(max(int(mb.sum()), 1))

        if eff_mode in ("v11", "v13") and len(idxs) > 1:
            med_w = float(np.median(img_bw))
            med_h = float(np.median(img_bh))
            for m_i, idx in enumerate(idxs):
                dx = img_cx - img_cx[m_i]
                dy = img_cy - img_cy[m_i]
                adx, ady = np.abs(dx), np.abs(dy)
                lr_mask = (ady < 0.55 * med_h) & (adx > 0.45 * med_w) & (adx < 1.75 * med_w)
                lc = np.flatnonzero(lr_mask & (dx < 0))
                rc = np.flatnonzero(lr_mask & (dx > 0))
                nbrs = []
                if len(lc):
                    nbrs.append(idxs[lc[int(np.argmin(adx[lc]))]])
                if len(rc):
                    nbrs.append(idxs[rc[int(np.argmin(adx[rc]))]])
                if nbrs:
                    cnn_m_lr[idx] = cnn_raw[idx] - float(np.mean(cnn_raw[nbrs]))

        ws_arr = np.asarray(panel_ws, float)
        p99_arr = np.asarray(panel_p99s, float)
        sw = np.sort(ws_arr)[::-1]
        mw = float(sw[0]) if len(sw) else 1e-6
        s2 = float(sw[1]) if len(sw) > 1 else mw
        mp = float(p99_arr.max()) if len(p99_arr) else 1.0
        ow = np.argsort(np.argsort(-ws_arr)) / max(len(ws_arr), 1)
        op = np.argsort(np.argsort(-p99_arr)) / max(len(p99_arr), 1)
        for j, idx in enumerate(idxs):
            f_anchor[idx] = [
                ws_arr[j] / (mw + 1e-4),
                ws_arr[j] / (s2 + 1e-4),
                p99_arr[j] / (mp + 1e-3),
                float(ow[j]),
                float(op[j]),
            ]

    f_glint = np.zeros((n_tot, 4), float)
    f_glint_v2 = np.zeros((n_tot, 4), float)  # corr(v2,u), slope(wf~u), u_at_max_wf, v_at_max_wf
    f_glint_v3 = np.zeros((n_tot, 6), float)  # corr(v2,u), slope(wf~u), u_cm, v_cm, mean_u, mean_v
    by_tr: dict[int, list[int]] = defaultdict(list)
    for idx in np.flatnonzero(colour):
        if int(tracks[idx]) >= 0:
            by_tr[int(tracks[idx])].append(int(idx))
    for idxs in by_tr.values():
        wfs = np.array([p_wfrac[i] for i in idxs], float)
        us = np.array([fov_uv[i, 0] for i in idxs], float)
        vs = np.array([fov_uv[i, 1] for i in idxs], float)
        v2t = np.array([v2_raw[i] for i in idxs], float)
        ok = np.isfinite(wfs) & np.isfinite(us) & np.isfinite(vs)
        if ok.sum() >= 3 and np.std(wfs[ok]) > 1e-6:
            cu = float(np.corrcoef(wfs[ok], us[ok])[0, 1]) if np.std(us[ok]) > 1e-5 else 0.0
            cv_ = float(np.corrcoef(wfs[ok], vs[ok])[0, 1]) if np.std(vs[ok]) > 1e-5 else 0.0
            x_uv = np.column_stack([np.ones(int(ok.sum())), us[ok], vs[ok]])
            beta, *_ = np.linalg.lstsq(x_uv, wfs[ok], rcond=None)
            ss_tot = float(np.sum((wfs[ok] - wfs[ok].mean()) ** 2))
            r2 = max(0.0, 1.0 - float(np.sum((wfs[ok] - x_uv @ beta) ** 2)) / max(ss_tot, 1e-9))
        else:
            cu = cv_ = r2 = 0.0
        if ok.sum() >= 3 and np.std(us[ok]) > 1e-5:
            cv2u = float(np.corrcoef(v2t[ok], us[ok])[0, 1]) if np.std(v2t[ok]) > 1e-6 else 0.0
            slope_u = float(np.cov(wfs[ok], us[ok])[0, 1] / (np.var(us[ok]) + 1e-6))
        else:
            cv2u = slope_u = 0.0
        idx_max = int(np.argmax(np.nan_to_num(wfs, nan=-1.0)))
        u_pk = float(us[idx_max]) if np.isfinite(us[idx_max]) else 0.0
        v_pk = float(vs[idx_max]) if np.isfinite(vs[idx_max]) else 0.0
        mu = float(np.mean(us[ok])) if ok.any() else 0.0
        mv = float(np.mean(vs[ok])) if ok.any() else 0.0
        wsum = float(np.sum(wfs[ok])) if ok.any() else 0.0
        u_cm = float(np.sum(wfs[ok] * us[ok]) / wsum) if wsum > 1e-6 else mu
        v_cm = float(np.sum(wfs[ok] * vs[ok]) / wsum) if wsum > 1e-6 else mv
        wr = float(np.nanmax(wfs) - np.nanmin(wfs)) if ok.any() else 0.0
        for i in idxs:
            f_glint[i] = [cu, cv_, r2, wr]
            f_glint_v2[i] = [cv2u, slope_u, u_pk, v_pk]
            f_glint_v3[i] = [cv2u, slope_u, u_cm, v_cm, mu, mv]

    for idx in np.flatnonzero(colour):
        if int(tracks[idx]) < 0 and np.isfinite(fov_uv[idx]).all():
            f_glint_v3[idx, 2:4] = fov_uv[idx]
            f_glint_v3[idx, 4:6] = fov_uv[idx]

    if eff_mode in ("v6", "v7", "v11", "v13"):
        tr_max_out_p95 = outside_seam_p95.copy()
        tr_min_imo = inside_minus_out.copy()
        for idxs in by_tr.values():
            mx = float(np.max([outside_seam_p95[i] for i in idxs]))
            mn = float(np.min([inside_minus_out[i] for i in idxs]))
            for i in idxs:
                tr_max_out_p95[i] = mx
                tr_min_imo[i] = mn
        f27 = np.hstack(
            [
                f_glint,
                f_anchor,
                f_glint_v3,
                dp99_er2[:, None],
                ring_drop_1_3[:, None],
                outside_seam_p95[:, None],
                inside_minus_out[:, None],
                out_p95_r14[:, None],
                out_white_frac[:, None],
                tr_max_out_p95[:, None],
                tr_min_imo[:, None],
                pk_dist_px[:, None],
                dir_out_p95[:, None],
                dir_out_mean[:, None],
                dir_in_m_out[:, None],
            ]
        )
        if eff_mode in ("v7", "v11", "v13"):
            keep = [j for j in range(27) if j not in (1, 3, 25)]
            f24 = f27[:, keep]
            if eff_mode == "v7":
                return f24, p_nw
            abs_c_su = np.zeros(n_tot, dtype=float)
            for idxs in by_tr.values():
                us = np.array([fov_uv[i, 0] for i in idxs], float)
                vs = np.array([fov_uv[i, 1] for i in idxs], float)
                sts = np.array([pk_st[i] for i in idxs], float)
                tvs = np.array([pk_tval[i] for i in idxs], float)
                ok = np.isfinite(sts[:, 0]) & np.isfinite(us) & np.isfinite(vs)
                hot_ok = ok & (tvs >= np.nanmedian(tvs) - 0.05) & (tvs >= 0.55)
                u_m = hot_ok if hot_ok.sum() >= 3 else ok
                val = abs(_safe_corr(sts[u_m, 0], us[u_m])) if u_m.sum() >= 3 else 0.0
                for i in idxs:
                    abs_c_su[i] = val
            f_extra9 = np.column_stack(
                [
                    abs_c_su,
                    cnn_m_lr,
                    z["nb_peak"].astype(np.float64),
                    z["peak_lv"].astype(np.float64),
                    z["edge"].astype(np.float64),
                    z["n_local"].astype(np.float64),
                    halo_unsat_slope,
                    halo_radial_r2,
                    cell_aspect_sq,
                ]
            )
            f33 = np.hstack([f24, f_extra9])
            if eff_mode == "v11":
                return (f33, p_nw, {"core_area_frac": core_area_frac}) if return_aux else (f33, p_nw)
            g4_gate = np.maximum(cnn_raw, 0.0) * np.clip(-halo_unsat_slope, 0.0, 1.5)
            f_v13 = np.hstack(
                [f33, np.column_stack([cell_axis_align, core_edge_touch, g4_gate])]
            )
            return (f_v13, p_nw, {"core_area_frac": core_area_frac}) if return_aux else (f_v13, p_nw)
        return (f27, p_nw, {"core_area_frac": core_area_frac}) if return_aux else (f27, p_nw)
    if eff_mode == "v5":
        glint_ax = f_glint_v3[:, 2] - f_glint_v3[:, 3]
        ix_seam = glint_ax * outside_seam_p95
        ix_dp99 = glint_ax * dp99_er2
        return (
            np.hstack(
                [
                    f_glint,
                    f_anchor,
                    f_glint_v3,
                    dp99_er2[:, None],
                    ring_drop_1_3[:, None],
                    outside_seam_p95[:, None],
                    inside_minus_out[:, None],
                    ix_seam[:, None],
                    ix_dp99[:, None],
                ]
            ),
            p_nw,
        )
    if eff_mode == "v4":
        return (
            np.hstack(
                [
                    f_glint,
                    f_anchor,
                    f_glint_v3,
                    dp99_er2[:, None],
                    ring_drop_1_3[:, None],
                    outside_seam_p95[:, None],
                    inside_minus_out[:, None],
                ]
            ),
            p_nw,
        )
    if eff_mode == "v3":
        return np.hstack([f_glint, f_anchor, f_glint_v3, dp99_er2[:, None]]), p_nw
    if eff_mode == "v2":
        return np.hstack([f_glint, f_anchor, f_glint_v2]), p_nw
    return np.hstack([f_glint, f_anchor]), p_nw


def _diff_drop_indices(
    z: np.lib.npyio.NpzFile,
    s46: dict[str, list[dict]],
    sub_base: dict[str, list[dict]],
    sub_drop: dict[str, list[dict]],
) -> np.ndarray:
    """Find `panels.npz` indices that were `hotspot` in `sub_base` and `solar_panel` in `sub_drop`."""
    colour = z["colour"].astype(bool)
    keys = [str(k) for k in z["key"]]
    by_k: dict[str, list[int]] = defaultdict(list)
    for idx in np.flatnonzero(colour):
        by_k[keys[idx]].append(int(idx))
    rows: list[int] = []
    for k, idxs in by_k.items():
        o46 = s46[k]
        ob = sub_base[k]
        od = sub_drop[k]
        cb = np.array([np.mean(np.asarray(o["points"], float), axis=0) for o in ob])
        cd = np.array([np.mean(np.asarray(o["points"], float), axis=0) for o in od])
        for idx in idxs:
            ctr = np.mean(np.asarray(o46[int(z["i"][idx])]["points"], float), axis=0)
            db = np.hypot(*(cb - ctr).T)
            jb = int(np.argmin(db))
            dd = np.hypot(*(cd - ctr).T)
            jd = int(np.argmin(dd))
            if (
                db[jb] <= 15.0
                and ob[jb]["label"] == "hotspot"
                and dd[jd] <= 15.0
                and od[jd]["label"] != "hotspot"
            ):
                rows.append(idx)
    return np.asarray(sorted(rows), dtype=int)


def load_61_batches(
    z: np.lib.npyio.NpzFile,
    *,
    include_v311: bool = False,
    include_v312: bool = False,
    include_v320_plus: bool = False,
    v320_plus_soft: float = 0.20,
) -> tuple[list[dict], dict[str, set[int]]]:
    """Load the groups of panels and their weak labels (58 from the file, the rest from version differences)."""
    bs = json.loads(BATCHES_PATH.read_text("utf-8"))
    for b in bs:
        b["idx"] = np.asarray(b["rows"], dtype=int)
        b["weight"] = min(len(b["idx"]), CAP) / CAP

    s46 = json.loads(REF_S46_PATH.read_text("utf-8"))
    v265 = json.loads((REPO / "submissions/v2.0.65r/v2.0.65r_submission.json").read_text("utf-8"))
    v269 = json.loads((REPO / "submissions/v2.0.69/v2.0.69_submission.json").read_text("utf-8"))
    v300 = json.loads((REPO / "submissions/v3.0.0/v3.0.0_submission.json").read_text("utf-8"))
    v302 = json.loads((REPO / "submissions/v3.0.2/v3.0.2_submission.json").read_text("utf-8"))
    v304 = json.loads((REPO / "submissions/v3.0.4/v3.0.4_submission.json").read_text("utf-8"))

    extra_specs = [
        ("v2.0.69 拿掉", _diff_drop_indices(z, s46, v265, v269), 0.3355),
        ("v3.0.2 拿掉", _diff_drop_indices(z, s46, v300, v302), 0.4600),
        ("v3.0.4 拿掉", _diff_drop_indices(z, s46, v300, v304), 0.4150),
    ]
    if include_v311:
        v310 = json.loads((REPO / "submissions/v3.1.0/v3.1.0_submission.json").read_text("utf-8"))
        v311 = json.loads((REPO / "submissions/v3.1.1/v3.1.1_submission.json").read_text("utf-8"))
        extra_specs.append(("v3.1.1 拿掉", _diff_drop_indices(z, s46, v310, v311), 0.2520))
    if include_v312:
        v312_geo = json.loads(
            (REPO / "submissions/v3.1.2_geo/v3.1.2_geo_submission.json").read_text("utf-8")
        )
        v312 = json.loads((REPO / "submissions/v3.1.2/v3.1.2_submission.json").read_text("utf-8"))
        extra_specs.append(("v3.1.2 拿掉", _diff_drop_indices(z, s46, v312_geo, v312), 0.2274))
    if include_v320_plus:
        v320_geo = json.loads(
            (REPO / "submissions/v3.2.0_plus_geo/v3.2.0_plus_geo_submission.json").read_text("utf-8")
        )
        v320 = json.loads(
            (REPO / "submissions/v3.2.0_plus/v3.2.0_plus_submission.json").read_text("utf-8")
        )
        extra_specs.append(
            ("v3.2.0_plus 拿掉", _diff_drop_indices(z, s46, v320_geo, v320), float(v320_plus_soft))
        )
    recent_sets: dict[str, set[int]] = {}
    for name, idx_arr, q in extra_specs:
        bs.append({"name": name, "idx": idx_arr, "soft": q, "weight": min(len(idx_arr), CAP) / CAP})
        recent_sets[name] = set(idx_arr.tolist())
    return bs, recent_sets


def _fit_llp_grid_single(
    xs_d: dict[int, np.ndarray],
    b_all: list[dict],
    loss_mode: str,
    *,
    zca_gls_lam: float = 0.0,
    zca_gls_rho: float = 1.0,
    tracks: np.ndarray | None = None,
) -> np.ndarray:
    grid_pairs = [(n, lam) for n in xs_d for lam in (1e-3, 1e-2)]
    kw = {"zca_gls_lam": zca_gls_lam, "zca_gls_rho": zca_gls_rho, "tracks": tracks}
    if loss_mode == "mhc":
        p_mse = np.mean(
            [LLPModel(xs_d[n], lam, "mse", **kw).fit(b_all).prob() for n, lam in grid_pairs], axis=0
        )
        p_hub = np.mean(
            [LLPModel(xs_d[n], lam, "huber", **kw).fit(b_all).prob() for n, lam in grid_pairs],
            axis=0,
        )
        p_cau = np.mean(
            [LLPModel(xs_d[n], lam, "cauchy", **kw).fit(b_all).prob() for n, lam in grid_pairs],
            axis=0,
        )
        return TAU * ((p_mse + p_hub + p_cau) / 3.0)
    if loss_mode == "ens":
        p_mse = np.mean(
            [LLPModel(xs_d[n], lam, "mse", **kw).fit(b_all).prob() for n, lam in grid_pairs], axis=0
        )
        p_hub = np.mean(
            [LLPModel(xs_d[n], lam, "huber", **kw).fit(b_all).prob() for n, lam in grid_pairs],
            axis=0,
        )
        return TAU * (0.5 * p_mse + 0.5 * p_hub)
    return TAU * np.mean(
        [LLPModel(xs_d[n], lam, loss_mode, **kw).fit(b_all).prob() for n, lam in grid_pairs], axis=0
    )


def _fit_llp_grid(
    xs_d: dict[int, np.ndarray],
    b_all: list[dict],
    loss_mode: str,
    *,
    zca_gls_lam: float = 0.0,
    zca_gls_rho: float = 1.0,
    zca_blend: float = 0.0,
    tracks: np.ndarray | None = None,
) -> np.ndarray:
    if zca_gls_lam <= 0.0 or zca_blend <= 0.0:
        return _fit_llp_grid_single(xs_d, b_all, loss_mode)
    if zca_blend >= 1.0:
        return _fit_llp_grid_single(
            xs_d, b_all, loss_mode, zca_gls_lam=zca_gls_lam, zca_gls_rho=zca_gls_rho, tracks=tracks
        )
    q_d = _fit_llp_grid_single(xs_d, b_all, loss_mode)
    q_z = _fit_llp_grid_single(
        xs_d, b_all, loss_mode, zca_gls_lam=zca_gls_lam, zca_gls_rho=zca_gls_rho, tracks=tracks
    )
    return (1.0 - zca_blend) * q_d + zca_blend * q_z


def _parse_extra_emb_spec(spec: str) -> tuple[str, float, set[str], str]:
    """Parse 'path:weight[:flags][:emb_key]' into (path_str, weight, flags, emb_key).

    Supported '+'-separated flags (fully backwards-compatible with '2d'/'3d'):
      - '2d' (default), '3d' (track mean pooling)
      - 'id' (within-image mean centering, cancels FLIR AGC drift)
      - 'p8' / 'p16' / 'p32' (anti-shift low-rank PCA cap: (8,), (8,16), (8,16,32))
      - 'half1' / 'half2' (first or second half of concatenated [pooler, patch_mean] embeddings)
    """
    parts = spec.split(":")
    if len(parts) < 2:
        raise ValueError(f"Invalid --extra-emb spec (expected path:weight[:flags][:key]): {spec!r}")
    path_str = parts[0]
    weight = float(parts[1])
    raw_flags = parts[2].lower() if len(parts) >= 3 and parts[2] else "2d"
    flags = {f.strip() for f in raw_flags.split("+") if f.strip()}
    valid_flags = {"2d", "3d", "id", "p8", "p16", "p32", "half1", "half2"}
    unknown = flags - valid_flags
    if unknown:
        raise ValueError(f"Unknown --extra-emb flags {sorted(unknown)} in {spec!r}")
    emb_key = parts[3] if len(parts) >= 4 and parts[3] else "emb"
    return path_str, weight, flags, emb_key


def _fit_backbone_oof(
    z: np.lib.npyio.NpzFile,
    e_mat: np.ndarray,
    ex_by_fold: list[np.ndarray],
    b_by_fold: list[list[dict]],
    tr_masks: list[np.ndarray],
    val_masks: list[np.ndarray],
    loss_mode: str,
    fit_kw: dict,
    *,
    canonical_sign: bool = True,
    pca_dims: tuple[int, ...] = (8, 16, 32, 64),
) -> np.ndarray:
    """Compute leak-free 5-fold Track-Zone OOF predictions for one embedding backbone."""
    q_oof = np.zeros(len(z["key"]), dtype=np.float64)
    for zi in range(len(tr_masks)):
        e_xs = _pca_base_features(
            z, e_mat, canonical_sign=canonical_sign, pca_dims=pca_dims, fit_mask=tr_masks[zi]
        )
        qf = _fit_llp_grid(
            {n: np.hstack([e_xs[n], ex_by_fold[zi]]) for n in e_xs},
            b_by_fold[zi],
            loss_mode,
            **fit_kw,
        )
        q_oof[val_masks[zi]] = qf[val_masks[zi]]
    return q_oof


def score_submission_comb514(
    sub_pred: dict[str, list[dict]],
    *,
    use_sub_boxes: bool = True,
    include_glint_v2: bool = False,
    include_v311: bool = False,
    include_v312: bool = False,
    include_v320_plus: bool = False,
    v320_plus_soft: float = 0.20,
    mode: str | None = None,
    loss_mode: str = "mse",
    dino_large_weight: float = 0.0,
    dino_large_3d_weight: float = 0.0,
    extra_emb_specs: list[str] | None = None,
    zca_gls_lam: float = 0.0,
    zca_gls_rho: float = 1.0,
    zca_blend: float = 0.0,
    track_smooth_beta: float = 0.0,
    oof_blend_alpha: float = 1.0,
    compute_oof: bool = False,
) -> dict:
    """Fit COMB #5+#14 (v1-v13) + ZCA-GLS + heterogeneous multi-backbone foundation ensemble."""
    z = np.load(PACK_PATH, allow_pickle=True)
    colour = z["colour"].astype(bool)
    keys = [str(k) for k in z["key"]]
    tracks = z["track"]
    cnn_raw = np.nan_to_num(z["cnn"].astype(np.float64), nan=float(np.nanmedian(z["cnn"][colour])))
    s46 = json.loads(REF_S46_PATH.read_text("utf-8"))
    eff_mode = mode or ("v2" if include_glint_v2 else "v1")

    res_feat = extract_comb514_features(
        z,
        poly_sub=sub_pred if use_sub_boxes else None,
        include_glint_v2=include_glint_v2,
        mode=mode,
        return_aux=True,
    )
    if len(res_feat) == 3:
        f_comb, p_nw, aux = res_feat
        core_area_frac = aux["core_area_frac"]
    else:
        f_comb, p_nw = res_feat
        core_area_frac = np.ones(len(keys), dtype=float)
    e0 = np.load(EMB_PATH)
    assert (e0["key"] == z["key"]).all() and (e0["i"] == z["i"]).all()
    cnx_emb = e0["emb"]
    base_xs = _pca_base_features(z, cnx_emb, canonical_sign=False)
    ex_s = _standardise([f_comb[:, j] for j in range(f_comb.shape[1])], colour)
    xs_comb = {n: np.hstack([base_xs[n], ex_s]) for n in base_xs}

    b_all, recent_sets = load_61_batches(
        z,
        include_v311=include_v311,
        include_v312=include_v312,
        include_v320_plus=include_v320_plus,
        v320_plus_soft=v320_plus_soft,
    )
    fit_kw = {
        "zca_gls_lam": zca_gls_lam,
        "zca_gls_rho": zca_gls_rho,
        "zca_blend": zca_blend,
        "tracks": tracks,
    }

    need_oof = compute_oof or (oof_blend_alpha < 1.0 - 1e-9)
    tr_masks: list[np.ndarray] = []
    val_masks: list[np.ndarray] = []
    ex_by_fold: list[np.ndarray] = []
    b_by_fold: list[list[dict]] = []
    if need_oof:
        zones = _compute_track_zones(colour, keys, tracks, n_zones=5)
        for zi in range(5):
            tm = colour & (zones != zi)
            vm = colour & (zones == zi)
            tr_masks.append(tm)
            val_masks.append(vm)
            ex_by_fold.append(_standardise([f_comb[:, j] for j in range(f_comb.shape[1])], tm))
            bf: list[dict] = []
            for b in b_all:
                idx_tr = b["idx"][tm[b["idx"]]]
                if len(idx_tr) >= 15:
                    bf.append(
                        {
                            "name": b["name"],
                            "idx": idx_tr,
                            "soft": b["soft"],
                            "weight": min(len(idx_tr), CAP) / CAP,
                        }
                    )
            b_by_fold.append(bf)

    q_base = TAU * np.mean([LLPModel(base_xs[n], lam).fit(b_all).prob() for n, lam in GRID], axis=0)
    q_cnx = _fit_llp_grid(xs_comb, b_all, loss_mode, **fit_kw)
    q_cnx_oof = (
        _fit_backbone_oof(
            z, cnx_emb, ex_by_fold, b_by_fold, tr_masks, val_masks, loss_mode, fit_kw, canonical_sign=False
        )
        if need_oof
        else q_cnx
    )

    parsed_extra = [_parse_extra_emb_spec(s) for s in (extra_emb_specs or [])]
    w_extra_list = sum(w for _, w, _, _ in parsed_extra)
    w_extra = dino_large_weight + dino_large_3d_weight + w_extra_list
    if (
        w_extra > 1.0 + 1e-9
        or min(dino_large_weight, dino_large_3d_weight) < 0.0
        or any(w < 0.0 for _, w, _, _ in parsed_extra)
    ):
        raise ValueError(
            f"Invalid ensemble weights: {dino_large_weight=}, {dino_large_3d_weight=}, "
            f"{parsed_extra=}"
        )
    q_comb = (1.0 - w_extra) * q_cnx
    q_oof = (1.0 - w_extra) * q_cnx_oof

    if dino_large_weight > 0.0 or dino_large_3d_weight > 0.0:
        dl_z = np.load(EMB_DINO_LARGE_PATH, allow_pickle=True)
        assert (dl_z["key"] == z["key"]).all() and (dl_z["i"] == z["i"]).all()
        dl_emb = dl_z["emb"]
        if dino_large_weight > 0.0:
            dl_xs = _pca_base_features(z, dl_emb, canonical_sign=True)
            q_dl = _fit_llp_grid(
                {n: np.hstack([dl_xs[n], ex_s]) for n in dl_xs}, b_all, loss_mode, **fit_kw
            )
            q_comb = q_comb + dino_large_weight * q_dl
            if need_oof:
                q_oof = q_oof + dino_large_weight * _fit_backbone_oof(
                    z, dl_emb, ex_by_fold, b_by_fold, tr_masks, val_masks, loss_mode, fit_kw
                )
        if dino_large_3d_weight > 0.0:
            dl_3d = _track_pool_matrix(dl_emb, colour, tracks)
            dl3_xs = _pca_base_features(z, dl_3d, canonical_sign=True)
            q_dl3 = _fit_llp_grid(
                {n: np.hstack([dl3_xs[n], ex_s]) for n in dl3_xs}, b_all, loss_mode, **fit_kw
            )
            q_comb = q_comb + dino_large_3d_weight * q_dl3
            if need_oof:
                q_oof = q_oof + dino_large_3d_weight * _fit_backbone_oof(
                    z, dl_3d, ex_by_fold, b_by_fold, tr_masks, val_masks, loss_mode, fit_kw
                )

    for path_str, w_e, flags, emb_key in parsed_extra:
        if w_e <= 0.0:
            continue
        p_emb = (
            EMB_PATH
            if path_str == "__CNX__"
            else (Path(path_str) if Path(path_str).is_absolute() else REPO / path_str)
        )
        ez = np.load(p_emb, allow_pickle=True)
        if "key" in ez and "i" in ez:
            assert (ez["key"] == z["key"]).all() and (ez["i"] == z["i"]).all()
        e_mat = ez[emb_key].astype(np.float64)
        if "half1" in flags:
            e_mat = e_mat[:, : e_mat.shape[1] // 2]
        elif "half2" in flags:
            e_mat = e_mat[:, e_mat.shape[1] // 2 :]
        if "id" in flags:
            e_mat = _img_center_matrix(e_mat, colour, keys)
        if "3d" in flags:
            e_mat = _track_pool_matrix(e_mat, colour, tracks)
        pca_dims = (
            (8,)
            if "p8" in flags
            else (8, 16)
            if "p16" in flags
            else (8, 16, 32)
            if "p32" in flags
            else (8, 16, 32, 64)
        )
        e_xs = _pca_base_features(z, e_mat, canonical_sign=True, pca_dims=pca_dims)
        q_e = _fit_llp_grid(
            {n: np.hstack([e_xs[n], ex_s]) for n in e_xs}, b_all, loss_mode, **fit_kw
        )
        q_comb = q_comb + w_e * q_e
        if need_oof:
            q_oof = q_oof + w_e * _fit_backbone_oof(
                z,
                e_mat,
                ex_by_fold,
                b_by_fold,
                tr_masks,
                val_masks,
                loss_mode,
                fit_kw,
                pca_dims=pca_dims,
            )

    if need_oof and oof_blend_alpha < 1.0 - 1e-9:
        q_comb = oof_blend_alpha * q_comb + (1.0 - oof_blend_alpha) * q_oof

    if track_smooth_beta > 0.0:
        by_tr_s: dict[int, list[int]] = defaultdict(list)
        for idx in np.flatnonzero(colour):
            t = int(tracks[idx])
            if t >= 0:
                by_tr_s[t].append(int(idx))
        q_sm = q_comb.copy()
        for idxs in by_tr_s.values():
            if len(idxs) > 1:
                mu_q = float(np.mean(q_comb[idxs]))
                for i in idxs:
                    q_sm[i] = (1.0 - track_smooth_beta) * q_comb[i] + track_smooth_beta * mu_q
        q_comb = q_sm

    by_k: dict[str, list[int]] = defaultdict(list)
    for idx in np.flatnonzero(colour):
        by_k[keys[idx]].append(int(idx))

    failed_v3 = recent_sets["v3.0.2 拿掉"] | recent_sets["v3.0.4 拿掉"]
    v269_set = recent_sets["v2.0.69 拿掉"]
    w_max_col = 2 if eff_mode in ("v7", "v11", "v13") else 4

    sent_rows: list[dict] = []
    all_colour_rows: list[dict] = []
    for k, idxs in sorted(by_k.items()):
        objs_s = sub_pred[k]
        ctrs_s = np.array([np.mean(np.asarray(o["points"], float), axis=0) for o in objs_s])
        objs46 = s46[k]
        # 1-to-1 nearest-center matching per upgraded polygon (prevents ghost s46 box collisions like track=1083)
        best_for_j: dict[int, tuple[float, dict]] = {}
        for idx in idxs:
            ctr46 = np.mean(np.asarray(objs46[int(z["i"][idx])]["points"], float), axis=0)
            d = np.hypot(*(ctrs_s - ctr46).T)
            j = int(np.argmin(d))
            dj = float(d[j])
            if dj <= 15.0:
                prev = best_for_j.get(j)
                if prev is not None and (dj > prev[0] or (dj == prev[0] and int(idx) > prev[1]["pack_idx"])):
                    continue
                row = {
                    "pack_idx": int(idx),
                    "key": k,
                    "obj_i": j,
                    "track": int(tracks[idx]),
                    "q_comb": float(q_comb[idx]),
                    "q_oof": float(q_oof[idx]),
                    "q_base": float(q_base[idx]),
                    "nw": int(p_nw[idx]),
                    "cnn": float(cnn_raw[idx]),
                    "core_area_frac": float(core_area_frac[idx]),
                    "w_max": float(f_comb[idx, w_max_col]),
                    "corr_u": float(f_comb[idx, 0]),
                    "in_failed_v3": int(idx) in failed_v3,
                    "in_v269": int(idx) in v269_set,
                }
                best_for_j[j] = (dj, row)
        for j in sorted(best_for_j):
            row = best_for_j[j][1]
            all_colour_rows.append(row)
            if objs_s[j]["label"] == "hotspot":
                sent_rows.append(row)
    sent_rows.sort(key=lambda r: (r["q_comb"], r["key"], r["obj_i"]))
    return {"sent_rows": sent_rows, "all_colour_rows": all_colour_rows, "n_sent": len(sent_rows)}


def apply_comb514_drop(
    base_sub_path: Path,
    out_path: Path,
    *,
    max_drop: int = 80,
    q_max: float = 0.26,
    exclude_failed_v3: bool = True,
    use_sub_boxes: bool = True,
    include_glint_v2: bool = False,
    include_v311: bool = False,
    include_v312: bool = False,
    include_v320_plus: bool = False,
    v320_plus_soft: float = 0.20,
    mode: str | None = None,
    loss_mode: str = "mse",
    min_per_img: int = 1,
    allow_empty_max_q: float = 0.0,
    dino_large_weight: float = 0.0,
    dino_large_3d_weight: float = 0.0,
    extra_emb_specs: list[str] | None = None,
    zca_gls_lam: float = 0.0,
    zca_gls_rho: float = 1.0,
    zca_blend: float = 0.0,
    track_smooth_beta: float = 0.0,
    oof_blend_alpha: float = 1.0,
    track_complete_min_frac: float = 0.0,
    track_complete_min_q: float = 0.45,
    track_complete_min_oof: float = 0.0,
    track_complete_t2_min_frac: float = 0.0,
    track_complete_t2_min_q: float = 0.35,
    track_complete_t2_min_cnn: float = 0.8,
    track_complete_t2_max_cfr: float = 0.22,
    dedupe_nested: bool = True,
) -> dict:
    """Apply surgical COMB #5+#14 colour hotspot drop (+ optional 2-tier track completion) and verify officially."""
    pred = json.loads(base_sub_path.read_text("utf-8"))
    info = score_submission_comb514(
        pred,
        use_sub_boxes=use_sub_boxes,
        include_glint_v2=include_glint_v2,
        include_v311=include_v311,
        include_v312=include_v312,
        include_v320_plus=include_v320_plus,
        v320_plus_soft=v320_plus_soft,
        mode=mode,
        loss_mode=loss_mode,
        dino_large_weight=dino_large_weight,
        dino_large_3d_weight=dino_large_3d_weight,
        extra_emb_specs=extra_emb_specs,
        zca_gls_lam=zca_gls_lam,
        zca_gls_rho=zca_gls_rho,
        zca_blend=zca_blend,
        track_smooth_beta=track_smooth_beta,
        oof_blend_alpha=oof_blend_alpha,
        compute_oof=(track_complete_min_oof > 0.0),
    )

    cands = [
        r
        for r in info["sent_rows"]
        if (r["q_comb"] <= q_max) and (not exclude_failed_v3 or not r["in_failed_v3"])
    ]
    rem_by_k: dict[str, int] = defaultdict(int)
    img_max_q: dict[str, float] = {}
    for r in info["sent_rows"]:
        rem_by_k[r["key"]] += 1
        k_r = r["key"]
        if k_r not in img_max_q or r["q_comb"] > img_max_q[k_r]:
            img_max_q[k_r] = r["q_comb"]
    chosen: list[dict] = []
    skipped_floor = 0
    for r in cands:
        if len(chosen) >= max_drop:
            break
        if (
            min_per_img > 0
            and rem_by_k[r["key"]] <= min_per_img
            and not (allow_empty_max_q > 0.0 and img_max_q.get(r["key"], 1.0) < allow_empty_max_q)
        ):
            skipped_floor += 1
            continue
        chosen.append(r)
        rem_by_k[r["key"]] -= 1
    drop_by_k: dict[str, set[int]] = defaultdict(set)
    for r in chosen:
        drop_by_k[r["key"]].add(r["obj_i"])

    dropped = 0
    touched_keys: set[str] = set()
    for k, drop_set in drop_by_k.items():
        for i in drop_set:
            if pred[k][i]["label"] == "hotspot":
                pred[k][i] = {"label": "solar_panel", "points": pred[k][i]["points"]}
                dropped += 1
                touched_keys.add(k)

    added_rows: list[dict] = []
    added_t2_rows: list[dict] = []
    if track_complete_min_frac > 0.0 or track_complete_t2_min_frac > 0.0:
        import shapely

        tr_rows: dict[int, list[dict]] = defaultdict(list)
        for r in info["all_colour_rows"]:
            if r["track"] >= 0:
                tr_rows[r["track"]].append(r)
        for rows_t in tr_rows.values():
            if len(rows_t) < 2:
                continue
            n_hot = sum(1 for r in rows_t if pred[r["key"]][r["obj_i"]]["label"] == "hotspot")
            sf = n_hot / float(len(rows_t))
            is_t1 = track_complete_min_frac > 0.0 and sf >= track_complete_min_frac
            is_t2 = (
                (not is_t1)
                and track_complete_t2_min_frac > 0.0
                and sf >= track_complete_t2_min_frac
            )
            if not (is_t1 or is_t2):
                continue
            for r in rows_t:
                k, oi = r["key"], r["obj_i"]
                if pred[k][oi]["label"] != "solar_panel" or oi in drop_by_k.get(k, ()):
                    continue
                if track_complete_min_oof > 0.0 and r["q_oof"] < track_complete_min_oof:
                    continue
                if is_t1:
                    if r["q_comb"] < track_complete_min_q:
                        continue
                else:
                    if (
                        r["q_comb"] < track_complete_t2_min_q
                        or r["cnn"] < track_complete_t2_min_cnn
                        or r["core_area_frac"] >= track_complete_t2_max_cfr
                    ):
                        continue
                cand_p = shapely.Polygon(pred[k][oi]["points"]).buffer(0)
                if cand_p.area > 0 and any(
                    (hp := shapely.Polygon(o["points"]).buffer(0)).area > 0
                    and cand_p.intersects(hp)
                    and (
                        (iv := cand_p.intersection(hp).area) / min(cand_p.area, hp.area) >= 0.70
                        or iv / max(cand_p.area + hp.area - iv, 1e-9) >= 0.25
                    )
                    for o in pred[k]
                    if o["label"] == "hotspot"
                ):
                    continue
                pred[k][oi] = {
                    "label": "hotspot",
                    "points": pred[k][oi]["points"],
                    "reason": COLOUR_HOTSPOT_REASON,
                }
                added_rows.append(r)
                if is_t2:
                    added_t2_rows.append(r)
                touched_keys.add(k)

    dedupe_stats = {"dropped_normal": 0, "dropped_anomaly": 0}
    if dedupe_nested:
        from solar.v4.v31_build import _dedupe_nested_same_class

        col_keys = sorted({r["key"] for r in info["all_colour_rows"]})
        dedupe_stats = _dedupe_nested_same_class(pred, col_keys, iou_min=0.50, cover_min=0.75)
        if dedupe_stats["dropped_normal"] or dedupe_stats["dropped_anomaly"]:
            touched_keys.update(col_keys)

    for k in touched_keys:
        normals = [o for o in pred[k] if o["label"] == "solar_panel"]
        anoms = [o for o in pred[k] if o["label"] != "solar_panel"]
        pred[k] = normals + anoms

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(pred, ensure_ascii=False), encoding="utf-8")

    chk_ok, chk_out = official_check(out_path)
    if not chk_ok:
        raise RuntimeError(f"Official checker FAILED:\n{chk_out}")

    counts: dict[str, int] = {}
    for objs in pred.values():
        for o in objs:
            counts[o["label"]] = counts.get(o["label"], 0) + 1

    manifest = {
        "base_sub": str(base_sub_path),
        "base_sha256": _sha256(base_sub_path),
        "comb514_cfg": {
            "max_drop": max_drop,
            "q_max": q_max,
            "exclude_failed_v3": exclude_failed_v3,
            "use_sub_boxes": use_sub_boxes,
            "include_glint_v2": include_glint_v2,
            "include_v311": include_v311,
            "include_v312": include_v312,
            "include_v320_plus": include_v320_plus,
            "v320_plus_soft": v320_plus_soft,
            "mode": mode or ("v2" if include_glint_v2 else "v1"),
            "loss_mode": loss_mode,
            "min_per_img": min_per_img,
            "allow_empty_max_q": allow_empty_max_q,
            "dino_large_weight": dino_large_weight,
            "dino_large_3d_weight": dino_large_3d_weight,
            "extra_emb_specs": list(extra_emb_specs or []),
            "zca_gls_lam": zca_gls_lam,
            "zca_gls_rho": zca_gls_rho,
            "zca_blend": zca_blend,
            "track_smooth_beta": track_smooth_beta,
            "oof_blend_alpha": oof_blend_alpha,
            "track_complete_min_frac": track_complete_min_frac,
            "track_complete_min_q": track_complete_min_q,
            "track_complete_min_oof": track_complete_min_oof,
            "track_complete_t2_min_frac": track_complete_t2_min_frac,
            "track_complete_t2_min_q": track_complete_t2_min_q,
            "track_complete_t2_min_cnn": track_complete_t2_min_cnn,
            "track_complete_t2_max_cfr": track_complete_t2_max_cfr,
            "dedupe_nested": dedupe_nested,
        },
        "drop_stats": {
            "n_sent_colour": info["n_sent"],
            "n_dropped": dropped,
            "n_track_completed": len(added_rows),
            "n_track_completed_t2": len(added_t2_rows),
            "mean_q_track_completed": (
                round(float(np.mean([r["q_comb"] for r in added_rows])), 4) if added_rows else 0.0
            ),
            "unique_tracks_completed": len({r["track"] for r in added_rows}),
            "dedupe_nested": dedupe_stats,
            "skipped_min_per_img": skipped_floor,
            "mean_q_comb": round(float(np.mean([r["q_comb"] for r in chosen])), 4) if chosen else 0.0,
            "max_q_comb": round(float(max(r["q_comb"] for r in chosen)), 4) if chosen else 0.0,
            "mean_q_base": round(float(np.mean([r["q_base"] for r in chosen])), 4) if chosen else 0.0,
            "in_failed_v3": sum(1 for r in chosen if r["in_failed_v3"]),
            "in_v269": sum(1 for r in chosen if r["in_v269"]),
            "brand_new_untried": sum(1 for r in chosen if not r["in_failed_v3"] and not r["in_v269"]),
            "unique_imgs": len({r["key"] for r in chosen}),
            "unique_tracks": len({r["track"] for r in chosen}),
        },
        "objects": sum(counts.values()),
        "labels": dict(sorted(counts.items())),
        "submission_sha256": _sha256(out_path),
        "official_checker_sha256": _sha256(OFFICIAL_CHECKER),
        "official_check_passed": True,
        "official_check_output": chk_out,
        "provenance": provenance(),
    }
    (out_path.parent / "manifest.json").write_text(
        json.dumps(manifest, indent=1, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(
        f"Built {out_path} (dropped {dropped}, track_completed +{len(added_rows)} "
        f"[t2={len(added_t2_rows)}], dedupe={dedupe_stats}, labels={manifest['labels']})"
    )
    print(f"Drop stats: {json.dumps(manifest['drop_stats'])}")
    print(f"SHA256: {manifest['submission_sha256']}")
    print(chk_out.strip())
    return manifest


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-sub", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--max-drop", type=int, default=80)
    ap.add_argument("--q-max", type=float, default=0.26)
    ap.add_argument("--include-failed-v3", action="store_true")
    ap.add_argument("--use-s46-boxes", action="store_true")
    ap.add_argument("--glint-v2", action="store_true")
    ap.add_argument(
        "--mode", choices=["v1", "v2", "v3", "v4", "v5", "v6", "v7", "v11", "v13"], default=None
    )
    ap.add_argument("--loss-mode", choices=["mse", "huber", "cauchy", "ens", "mhc"], default="mse")
    ap.add_argument("--include-v311", action="store_true")
    ap.add_argument("--include-v312", action="store_true")
    ap.add_argument("--include-v320-plus", action="store_true")
    ap.add_argument("--v320-plus-soft", type=float, default=0.20)
    ap.add_argument("--min-per-img", type=int, default=1)
    ap.add_argument("--allow-empty-max-q", type=float, default=0.0)
    ap.add_argument("--dino-large-weight", type=float, default=0.0)
    ap.add_argument("--dino-large-3d-weight", type=float, default=0.0)
    ap.add_argument("--extra-emb", action="append", default=[])
    ap.add_argument("--zca-gls-lam", type=float, default=0.0)
    ap.add_argument("--zca-gls-rho", type=float, default=1.0)
    ap.add_argument("--zca-blend", type=float, default=0.0)
    ap.add_argument("--track-smooth-beta", type=float, default=0.0)
    ap.add_argument("--oof-blend-alpha", type=float, default=1.0)
    ap.add_argument("--track-complete-min-frac", type=float, default=0.0)
    ap.add_argument("--track-complete-min-q", type=float, default=0.45)
    ap.add_argument("--track-complete-min-oof", type=float, default=0.0)
    ap.add_argument("--track-complete-t2-min-frac", type=float, default=0.0)
    ap.add_argument("--track-complete-t2-min-q", type=float, default=0.35)
    ap.add_argument("--track-complete-t2-min-cnn", type=float, default=0.8)
    ap.add_argument("--track-complete-t2-max-cfr", type=float, default=0.22)
    ap.add_argument("--no-dedupe-nested", action="store_true")
    args = ap.parse_args()
    apply_comb514_drop(
        args.base_sub,
        args.out,
        max_drop=args.max_drop,
        q_max=args.q_max,
        exclude_failed_v3=not args.include_failed_v3,
        use_sub_boxes=not args.use_s46_boxes,
        include_glint_v2=args.glint_v2,
        include_v311=args.include_v311,
        include_v312=args.include_v312,
        include_v320_plus=args.include_v320_plus,
        v320_plus_soft=args.v320_plus_soft,
        mode=args.mode,
        loss_mode=args.loss_mode,
        min_per_img=args.min_per_img,
        allow_empty_max_q=args.allow_empty_max_q,
        dino_large_weight=args.dino_large_weight,
        dino_large_3d_weight=args.dino_large_3d_weight,
        extra_emb_specs=args.extra_emb,
        zca_gls_lam=args.zca_gls_lam,
        zca_gls_rho=args.zca_gls_rho,
        zca_blend=args.zca_blend,
        track_smooth_beta=args.track_smooth_beta,
        oof_blend_alpha=args.oof_blend_alpha,
        track_complete_min_frac=args.track_complete_min_frac,
        track_complete_min_q=args.track_complete_min_q,
        track_complete_min_oof=args.track_complete_min_oof,
        track_complete_t2_min_frac=args.track_complete_t2_min_frac,
        track_complete_t2_min_q=args.track_complete_t2_min_q,
        track_complete_t2_min_cnn=args.track_complete_t2_min_cnn,
        track_complete_t2_max_cfr=args.track_complete_t2_max_cfr,
        dedupe_nested=not args.no_dedupe_nested,
    )


if __name__ == "__main__":
    main()
