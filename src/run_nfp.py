"""NFP personalisation comparator (H2): blend of a population model with global and personal nearest-neighbour
post-meal response curves.

    pred = (1-w)/2 * pop + (1-w)/2 * kNN_global + w * kNN_personal,   w = n / (n + LAM)

kNN operates on meal descriptors (carbs, fat, protein, fiber, g0), standardised on the training fold only, with
inverse-distance weights 1/(d+1e-6); neighbours contribute their observed post-meal delta curve (g(t0+h) - g0),
added to the query's g0. Masked target points are ignored per horizon.
  global pool   : all eligible windows of training-fold persons (outer fold k), k_g = 10
  personal pool : S2_nfp_ctx3   -> the test person's windows on days 0-2 (eval windows: day >= 3)        [primary]
                  S2_nfp_online -> the person's earlier windows whose 120-min outcome had ended before t0  [supplementary]
pop = any model's S1 (cold-start) prediction; output {base}__S2_nfp_ctx3 / {base}__S2_nfp_online.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dataset import load, scenario_s1  # noqa: E402
from exp import PRED, log, save_preds  # noqa: E402

FEATS = ["carbs", "fat", "protein", "fiber", "g0"]
K_G, K_P, LAM = 10, 5, 5.0
DEFAULT_BASES = ["ridge_cgm", "xgb", "catboost", "lstm", "tcn", "transformer", "neural_ode", "ctxmod", "full"]


def knn_curve(Xq, Xp, Dp, k):
    """Inverse-distance weighted mean of pool delta curves Dp [P,24] (NaN = unobserved) for queries Xq."""
    out = np.full((len(Xq), Dp.shape[1]), np.nan)
    if len(Xp) == 0:
        return out
    d = np.sqrt(((Xq[:, None, :] - Xp[None, :, :]) ** 2).sum(-1))
    kk = min(k, len(Xp))
    nn = np.argsort(d, 1)[:, :kk]
    for i in range(len(Xq)):
        wts = 1.0 / (d[i, nn[i]] + 1e-6)
        C = Dp[nn[i]]
        ok = ~np.isnan(C)
        num = np.where(ok, C, 0) * wts[:, None]
        den = ok * wts[:, None]
        with np.errstate(invalid="ignore"):
            out[i] = num.sum(0) / den.sum(0)
    return out


def blend(pop, glob, pers, n):
    w = (n / (n + LAM))[:, None]
    glob = np.where(np.isnan(glob), pop, glob)
    pers = np.where(np.isnan(pers), glob, pers)
    return (1 - w) / 2 * pop + (1 - w) / 2 * glob + w * pers


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bases", nargs="*", default=None)
    a = ap.parse_args()
    bases = a.bases or [b for b in DEFAULT_BASES if (PRED / f"{b}__S1.npz").exists()]
    w = load("cgmacros")
    meta = w.meta
    X = meta[FEATS].to_numpy(float)
    X = np.where(np.isnan(X), 0.0, X)
    g0 = meta.g0.to_numpy(float)
    Dl = np.where(w.tgt_mask, w.tgt_g, np.nan) - g0[:, None]
    day, sid, t0 = meta.day.to_numpy(), meta.sid.to_numpy(), meta.t0.to_numpy()
    t_start = time.time()
    # kNN parts do not depend on the base model: compute once per fold
    G = np.full(Dl.shape, np.nan); Pc = np.full(Dl.shape, np.nan); Po = np.full(Dl.shape, np.nan)
    nc = np.zeros(len(meta)); no = np.zeros(len(meta))
    ev = day >= 3
    for k in range(5):
        itr, ite = scenario_s1(w, k)
        mu, sd = X[itr].mean(0), X[itr].std(0) + 1e-9
        Z = (X - mu) / sd
        q = ite[ev[ite]]
        G[q] = g0[q, None] + knn_curve(Z[q], Z[itr], Dl[itr], K_G)
        for s in np.unique(sid[q]):
            qs = q[sid[q] == s]
            ctx = ite[(sid[ite] == s) & (day[ite] < 3)]
            nc[qs] = len(ctx)
            Pc[qs] = g0[qs, None] + knn_curve(Z[qs], Z[ctx], Dl[ctx], K_P)
            allp = ite[sid[ite] == s]
            for i in qs:
                prior = allp[t0[allp] + np.timedelta64(120, "m") <= t0[i]]
                no[i] = len(prior)
                Po[i] = g0[i] + knn_curve(Z[[i]], Z[prior], Dl[prior], K_P)[0]
    for b in bases:
        pop = np.load(PRED / f"{b}__S1.npz")["pred"]
        for name, P, n in (("S2_nfp_ctx3", Pc, nc), ("S2_nfp_online", Po, no)):
            out = np.full_like(pop, np.nan)
            out[ev] = np.clip(blend(pop[ev], G[ev], P[ev], n[ev]), 40, 400)
            save_preds(b, name, out, dict(k_g=K_G, k_p=K_P, lam=LAM, feats=FEATS))
            i = 11
            ok = ev & w.tgt_mask[:, i]
            rm = float(np.sqrt(np.mean((out[ok, i] - w.tgt_g[ok, i]) ** 2)))
            log(f"F5-nfp-{b}-{name}", 5, "src/run_nfp.py", dict(base=b, k_g=K_G, k_p=K_P, lam=LAM, feats=FEATS),
                "-", time.time() - t_start, 0, dict(rmse60_evaldays=round(rm, 2)), "eval windows day>=3")
            print(f"{b:12s} {name:14s} RMSE60(day>=3) = {rm:.2f}  mean n_personal={n[ev].mean():.1f}", flush=True)


if __name__ == "__main__":
    main()
