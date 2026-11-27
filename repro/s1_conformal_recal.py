"""Post hoc (plan dışı) recalibration of the S1 prediction intervals, 2026-11-27.

The published intervals (run_hybrid.py) are split-conformal on the inner-validation persons of each outer fold.
Those 7 persons were also used for early stopping and configuration selection, so their residuals are optimistic
and the intervals under-cover (~73-75 % at the 80 % level). Nothing is retrained here: every method below only
re-uses saved cold-start predictions of the outer test persons (results/preds/*__S1*.npz) to choose a different
calibration set. All scores are absolute residuals |y - yhat| per horizon (normalised in `norm_fold`).

Methods (calibration set for a window of test person p in outer fold k)
  inner_val     published method: inner-validation persons of fold k (ensemble residuals). Hybrids + NN only.
  lopo_fold     the other test persons of fold k (same fitted model, never used for training, early stopping or
                tuning). Exact split-conformal under person exchangeability; ~8 persons per calibration set.
  lopo_oof      all other 44 persons, out-of-fold residuals from their own fold models (cross-conformal; larger
                calibration set, approximate because the residuals come from five different fitted models).
  lopo_oof_pw   as lopo_oof, but each calibration person gets total weight 1 (person-level exchangeability).
  mondrian_oof  as lopo_oof, restricted to persons of the same diagnostic group (healthy / prediabetes / T2D,
                a baseline characteristic known before any forecast).
  norm_fold     normalised scores |r| / s(x). The scale s(x) is a linear model of |r| on pre-t0 inputs only
                (g0, CGM slope over the last 30 min, CGM SD over the last 60 min, meal carbohydrate), fitted on
                the out-of-fold residuals of persons in the other four folds; the quantile of the normalised
                scores is taken over the other test persons of fold k (as lopo_fold), so calibration stays
                independent of the fitted scale.

Outputs (results/reproduction/s1/conformal/)
  coverage_summary.csv      model x method x level x horizon: coverage (+ person-bootstrap CI), person-level
                            coverage (mean, min, p10, persons more than 10 points under the nominal level),
                            group coverage, fold coverage range, mean/median width, interval (Winkler) score
  conditional_coverage.csv  coverage and width by diagnostic group and by g0 band, 60 min
  results/preds/<model>__S1_conformal_recal.npz   half-widths q80_<method>, q95_<method> [N, 24]
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from dataset import load, scenario_s1  # noqa: E402
from exp import PRED, log  # noqa: E402

OUT = ROOT / "results/reproduction/s1/conformal"
HYB = ["full", "ctxmod", "neural_ode", "no_physloss", "no_corr", "no_hyper", "no_static", "no_activity", "hba1c"]
NN = ["lstm", "tcn", "transformer"]
OTHER = ["catboost", "xgb", "ridge_cgm", "physio_pop", "arimax", "persist"]
METHODS = ["inner_val", "lopo_fold", "lopo_oof", "lopo_oof_pw", "mondrian_oof", "norm_fold"]
ALPHAS = {80: 0.2, 95: 0.05}
EVAL_H = (30, 60, 90, 120)
G0_BANDS = [(0, 100, "<100"), (100, 140, "100-140"), (140, 180, "140-180"), (180, 1e9, ">=180")]
N_BOOT = 2000


def cq(scores: np.ndarray, alpha: float, weights: np.ndarray | None = None, n_units: float | None = None) -> float:
    """Conformal quantile. Unweighted: the ceil((n+1)(1-alpha))-th smallest score (np.inf if it does not exist).
    Weighted: smallest score whose cumulative weight reaches (1-alpha)(n_units+1); weights sum to n_units."""
    s = scores[~np.isnan(scores)]
    if weights is None:
        n = len(s)
        k = int(np.ceil((n + 1) * (1 - alpha)))
        return float(np.sort(s)[k - 1]) if 0 < k <= n else np.inf
    wts = weights[~np.isnan(scores)]
    o = np.argsort(s)
    c = np.cumsum(wts[o])
    j = np.searchsorted(c, (1 - alpha) * (n_units + 1) - 1e-9)
    return float(s[o][j]) if j < len(s) else np.inf


def features(w) -> np.ndarray:
    """Pre-t0 inputs for the normalising scale (all available at forecast time)."""
    H = w.hist_g.astype(float)                       # 37 points, 5-min grid, last column = t0
    g0 = H[:, -1]
    slope = (H[:, -1] - H[:, -7]) / 30.0             # mg/dL/min over the last 30 min
    sd60 = np.nanstd(H[:, -13:], axis=1)
    carbs = w.meta.carbs.to_numpy(float)
    return np.column_stack([g0, slope, np.abs(slope), sd60, carbs])


def fit_scale(X: np.ndarray, r: np.ndarray):
    """Least-squares model of |r| on X (+intercept); returns a function giving a floored positive scale."""
    ok = ~np.isnan(r)
    Xf = X[ok]
    med = np.nanmedian(Xf, axis=0)
    fill = lambda Z: np.where(np.isnan(Z), med, Z)  # noqa: E731
    A = np.column_stack([np.ones(ok.sum()), fill(Xf)])
    beta, *_ = np.linalg.lstsq(A, r[ok], rcond=None)
    floor = 0.25 * float(np.mean(r[ok]))
    return lambda Z: np.maximum(np.column_stack([np.ones(len(Z)), fill(Z)]) @ beta, floor)


def calibrate(model: str, w, P: np.ndarray, val: dict | None, fold_of: np.ndarray, X: np.ndarray) -> dict:
    """Half-widths per method and level, shape [N, 24] (NaN where no prediction)."""
    Y, Mk = w.tgt_g.astype(float), w.tgt_mask & ~np.isnan(P)
    R = np.where(Mk, np.abs(Y - P), np.nan)                   # out-of-fold absolute residuals (test persons)
    sids = w.meta.sid.to_numpy()
    grp = w.meta.group.to_numpy()
    persons = np.unique(sids)
    n_win = pd.Series(sids).value_counts()
    pw = 1.0 / n_win.reindex(sids).to_numpy()                 # person weights: each person sums to 1
    Q = {f"q{lvl}_{m}": np.full(P.shape, np.nan) for lvl in ALPHAS for m in METHODS}
    nH = P.shape[1]
    # scale models for norm_fold: one per (fold, horizon), fitted on the other folds' OOF residuals
    scale = {}
    for k in range(5):
        tr = fold_of != k
        for j in range(nH):
            scale[k, j] = fit_scale(X[tr], R[tr, j])
    for k in range(5):
        _, ite = scenario_s1(w, k)
        if val is not None:   # published: inner-validation ensemble residuals
            yv, mv = Y[val[f"iva_{k}"]], w.tgt_mask[val[f"iva_{k}"]]
            rv = np.where(mv, np.abs(val[f"val_seed_{k}"].mean(0) - yv), np.nan)
            for lvl, a in ALPHAS.items():
                Q[f"q{lvl}_inner_val"][ite] = np.array([cq(rv[:, j], a) for j in range(nH)])[None, :]
        Sn = np.full(R.shape, np.nan)                                # normalised scores of fold-k test windows
        Sc = np.full(R.shape, np.nan)                                # their scales
        for j in range(nH):
            Sc[ite, j] = scale[k, j](X[ite])
            Sn[ite, j] = R[ite, j] / Sc[ite, j]
        for p in np.unique(sids[ite]):
            rows = ite[sids[ite] == p]
            cal_f = ite[sids[ite] != p]                                  # other test persons, same fold
            cal_o = np.flatnonzero(sids != p)                            # all other persons (OOF)
            cal_g = np.flatnonzero((sids != p) & (grp == grp[rows[0]]))  # same diagnostic group
            m_o = len(persons) - 1
            for lvl, a in ALPHAS.items():
                for j in range(nH):
                    Q[f"q{lvl}_lopo_fold"][rows, j] = cq(R[cal_f, j], a)
                    Q[f"q{lvl}_lopo_oof"][rows, j] = cq(R[cal_o, j], a)
                    Q[f"q{lvl}_lopo_oof_pw"][rows, j] = cq(R[cal_o, j], a, pw[cal_o], m_o)
                    Q[f"q{lvl}_mondrian_oof"][rows, j] = cq(R[cal_g, j], a)
                    Q[f"q{lvl}_norm_fold"][rows, j] = cq(Sn[cal_f, j], a) * Sc[rows, j]
    for key in Q:
        Q[key][~Mk] = np.nan
    if val is None:
        for lvl in ALPHAS:
            Q.pop(f"q{lvl}_inner_val")
    return Q


def boot_cov(cov: np.ndarray, sid: np.ndarray, rng) -> tuple[float, float]:
    """Person-bootstrap 95 % CI of the window-pooled coverage."""
    u, inv = np.unique(sid, return_inverse=True)
    hit = np.bincount(inv, cov.astype(float), len(u)); cnt = np.bincount(inv, None, len(u))
    idx = rng.integers(0, len(u), (N_BOOT, len(u)))
    b = hit[idx].sum(1) / cnt[idx].sum(1) * 100
    return float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


def evaluate(model, w, P, Q, fold_of, rng):
    Y, Mk = w.tgt_g.astype(float), w.tgt_mask & ~np.isnan(P)
    sids, grp = w.meta.sid.to_numpy(), w.meta.group.to_numpy()
    g0 = w.hist_g[:, -1].astype(float)
    rows, cond = [], []
    for key, q in Q.items():
        lvl, meth = int(key[1:3]), key[4:]
        a = ALPHAS[lvl]
        for h in EVAL_H:
            i = h // 5 - 1
            ok = Mk[:, i] & ~np.isnan(q[:, i])
            y, p, hw = Y[ok, i], P[ok, i], q[ok, i]
            cov = np.abs(y - p) <= hw
            lo, hi = p - hw, p + hw
            wink = (hi - lo) + (2 / a) * (np.maximum(lo - y, 0) + np.maximum(y - hi, 0))
            pc = pd.Series(cov).groupby(sids[ok]).mean() * 100
            fc = pd.Series(cov).groupby(fold_of[ok]).mean() * 100
            clo, chi = boot_cov(cov, sids[ok], rng)
            r = dict(model=model, method=meth, level=lvl, horizon=h, n=int(ok.sum()), n_inf=int(np.isinf(hw).sum()),
                     coverage=cov.mean() * 100, cov_lo=clo, cov_hi=chi, person_cov_mean=pc.mean(),
                     person_cov_min=pc.min(), person_cov_p10=pc.quantile(0.10),
                     persons_below=int((pc < lvl - 10).sum()), n_persons=len(pc),
                     fold_cov_min=fc.min(), fold_cov_max=fc.max(),
                     width_mean=float(np.mean(2 * hw[np.isfinite(hw)])), width_median=float(np.median(2 * hw)),
                     winkler=float(np.mean(wink)) if np.all(np.isfinite(hw)) else np.inf)
            for g in ("healthy", "prediabetes", "T2D"):
                r[f"cov_{g}"] = cov[grp[ok] == g].mean() * 100
            rows.append(r)
            if h == 60:
                for g in ("healthy", "prediabetes", "T2D"):
                    s = grp[ok] == g
                    cond.append(dict(model=model, method=meth, level=lvl, horizon=h, stratum="group", band=g,
                                     n=int(s.sum()), coverage=cov[s].mean() * 100, width_mean=float(np.mean(2 * hw[s]))))
                for lo_, hi_, lab in G0_BANDS:
                    s = (g0[ok] >= lo_) & (g0[ok] < hi_)
                    cond.append(dict(model=model, method=meth, level=lvl, horizon=h, stratum="g0", band=lab,
                                     n=int(s.sum()), coverage=cov[s].mean() * 100 if s.any() else np.nan,
                                     width_mean=float(np.mean(2 * hw[s])) if s.any() else np.nan))
    return rows, cond


def main():
    t0, c0 = time.time(), time.process_time()
    OUT.mkdir(parents=True, exist_ok=True)
    w = load("cgmacros")
    fold_of = np.full(len(w.meta), -1)
    for k in range(5):
        fold_of[scenario_s1(w, k)[1]] = k
    X = features(w)
    rng = np.random.default_rng(20261127)
    rows, cond = [], []
    for m in HYB + NN + OTHER:
        f = PRED / f"{m}__S1.npz"
        if not f.exists():
            continue
        P = np.load(f)["pred"].astype(float)
        sf = PRED / f"{m}__S1_seeds.npz"
        val = None
        if sf.exists():
            z = np.load(sf)
            if "iva_0" in z.files:
                val = {key: z[key] for key in z.files if key.startswith(("iva_", "val_seed_"))}
        Q = calibrate(m, w, P, val, fold_of, X)
        np.savez_compressed(PRED / f"{m}__S1_conformal_recal.npz", **{k: v.astype(np.float32) for k, v in Q.items()})
        r, c = evaluate(m, w, P, Q, fold_of, rng)
        rows += r; cond += c
        print(f"{m}: done ({time.time() - t0:.0f}s)", flush=True)
    S = pd.DataFrame(rows)
    S.to_csv(OUT / "coverage_summary.csv", index=False, float_format="%.3f")
    pd.DataFrame(cond).to_csv(OUT / "conditional_coverage.csv", index=False, float_format="%.3f")
    s60 = S[(S.horizon == 60)]
    for m in ("full", "catboost"):
        for meth in METHODS:
            x = s60[(s60.model == m) & (s60.method == meth)].set_index("level")
            if len(x):
                log(f"R-conformal-{m}-{meth}-S1", 5, "repro/s1_conformal_recal.py",
                    dict(model=m, method=meth, scores="abs residual" if meth != "norm_fold" else "normalised",
                         plan="plan disi (post hoc), no retraining"), "-", time.time() - t0, time.process_time() - c0,
                    {f"cov{l}_60": round(float(x.loc[l, "coverage"]), 2) for l in x.index} |
                    {f"width{l}_60": round(float(x.loc[l, "width_mean"]), 2) for l in x.index} |
                    {f"person_min{l}_60": round(float(x.loc[l, "person_cov_min"]), 1) for l in x.index},
                    "post hoc interval recalibration from saved S1 predictions")
    show = s60[s60.model.isin(["full", "ctxmod", "neural_ode", "catboost", "lstm", "physio_pop"])]
    print(show[["model", "method", "level", "coverage", "cov_lo", "cov_hi", "person_cov_min", "persons_below",
                "cov_T2D", "cov_healthy", "width_mean", "winkler"]].to_string(index=False, float_format=lambda v: f"{v:.1f}"))


if __name__ == "__main__":
    main()
