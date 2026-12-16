"""Fit the linear head `solar.v2.head` applies (learning from label proportions).

Training data: artifacts/batches_head.json, a list of groups of panels, each with one weak label,
the share of the group that counts as a hotspot. The README says where the weak labels
come from; no panel is labelled by hand. The head never outputs a label for a listed panel: it learns 10 to 66 weights on the features
below and scores every panel with them.

Features per panel: log(1 + heat score), the HotRankNet score (mean of three seeds), and the first
principal components of the HotRankNet embedding (artifacts/emb_hotrank.npz). Eight logistic
members, 8 / 16 / 32 / 64 components times two L2 penalties, each minimise the squared difference
between a group's mean probability and its weak label, weighted by min(panels, 300) / 300 (L-BFGS).

The final version uses two heads: the first 31 groups (the 300 hotspots it scores lowest go back to
normal) and the first 37 groups (the 150 normal panels it scores highest become hotspots).

Run: OMP_NUM_THREADS=1 python -m solar.v2.head_fit --groups 31 --out runs/20261028-153808_e0063_head
"""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

from solar.data import REPO

PANELS = REPO / "artifacts/panels.npz"
EMB = REPO / "artifacts/emb_hotrank.npz"
GROUPS = REPO / "artifacts/batches_head.json"
NETS = [f"runs/20261020-140000_e0038_rank/full_ref_s{s}/model.pt" for s in range(3)]
GRID = [(n, lam) for n in (8, 16, 32, 64) for lam in (1e-3, 1e-2)]
TAU, CAP = 0.93, 300


def fit(x: np.ndarray, groups: list[dict], lam: float) -> np.ndarray:
    """w, b minimising sum_g w_g (tau mean_g sigmoid(x w + b) - label_g)^2 + lam |w|^2."""
    wts = np.array([min(len(g["idx"]), CAP) / CAP for g in groups])

    def f(theta):
        w, b0 = theta[:-1], theta[-1]
        loss, gw, gb = lam * w @ w, 2 * lam * w, 0.0
        for g, wt in zip(groups, wts, strict=True):
            xb = x[g["idx"]]
            p = 1 / (1 + np.exp(-(xb @ w + b0)))
            r = TAU * p.mean() - g["soft"]
            loss += wt * r * r
            dp = p * (1 - p) / len(p)
            gw = gw + 2 * wt * r * TAU * (dp @ xb)
            gb += 2 * wt * r * TAU * dp.sum()
        return loss, np.r_[gw, gb]

    return minimize(f, np.zeros(x.shape[1] + 1), jac=True, method="L-BFGS-B").x


def fit_head(n_groups: int) -> dict:
    z = np.load(PANELS)
    emb = np.load(EMB)["emb"]
    groups = json.loads(GROUPS.read_text("utf-8"))[:n_groups]
    groups = [{"idx": np.array(g["rows"], int), "soft": float(g["soft"])} for g in groups]
    colour = z["colour"]
    ok = np.isfinite(emb).all(1) & colour
    e = np.where(ok[:, None], emb, 0.0)
    mu, sd = e[ok].mean(0), e[ok].std(0) + 1e-6
    e = (e - mu) / sd
    _, _, vt = np.linalg.svd(e[ok], full_matrices=False)
    v2 = np.log1p(np.clip(np.nan_to_num(z["v2"], nan=0.0), 0, None))
    fill = np.nanmedian(z["cnn"])
    cnn = np.nan_to_num(z["cnn"], nan=fill)
    out = {"emb_mu": mu, "emb_sd": sd, "vt": vt[:64], "cnn_fill": np.float64(fill), "tau": TAU}
    for j, (n, lam) in enumerate(GRID):
        pc = e @ vt[:n].T
        pc[~ok] = 0.0
        x = np.stack([v2, cnn, *pc.T], axis=1)
        m, s = x[colour].mean(0), x[colour].std(0) + 1e-6
        theta = fit(((x - m) / s).astype(np.float64), groups, lam)
        out |= {
            f"n{j}": np.int64(n),
            f"lam{j}": np.float64(lam),
            f"m{j}": m,
            f"s{j}": s,
            f"theta{j}": theta,
        }
    mus, sds = [], []
    for net in NETS:  # each seed's score is standardised over the test panels, then averaged
        v = np.load(REPO / Path(net).parent / "test_scores.npz")["score"].astype(float)
        mus.append(np.nanmean(v[np.isfinite(v)]))
        sds.append(np.nanstd(v[np.isfinite(v)]) or 1.0)
    out |= {"net_mu": np.array(mus), "net_sd": np.array(sds), "nets": np.array(NETS)}
    return out | {"members": np.int64(len(GRID))}


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--groups", type=int, required=True, help="fit on the first N groups")
    ap.add_argument("--out", type=Path, required=True, help="the folder head.npz goes to")
    a = ap.parse_args()
    head = fit_head(a.groups)
    a.out.mkdir(parents=True, exist_ok=True)
    np.savez(a.out / "head.npz", **head)
    print(f"{a.groups} groups, {len(GRID)} members -> {a.out / 'head.npz'}")


if __name__ == "__main__":
    main()
