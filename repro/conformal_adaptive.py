"""Post hoc (plan dışı 20), 2026-11-27: person- and input-adaptive split-conformal intervals, S1, S3 and S4.

Question: can the interval width follow the person and the situation (instead of one width for everybody) without
losing coverage and without retraining? All methods use the saved cold-start forecasts only.

Design (same in every cohort, mirrors the S2 context-day design of the paper)
  context windows  meals whose whole 120-min target window ends before day 3 (day + 120 min <= 3 days)
  eval windows     meals on day >= 3 (the S2 evaluation days); every method is evaluated on these windows only
  calibration      for person p, the eval windows of the other persons of the same outer fold (S1) or of the same
                   external cohort / S4 population (S3, S4); the model never saw any of them (lopo design)
Scores per horizon h (30, 60, 90, 120 min), r = |y - yhat|:
  const         r                         (lopo_fold / lopo_ext restricted to eval windows; reference)
  input         r / s_h(x)                s_h: linear model of r on pre-t0 inputs (g0, 30-min slope, |slope|,
                                          60-min CGM SD, meal carbohydrate). S1: fitted on all windows of the other
                                          four folds (independent of fold k). S3/S4: fitted on the context windows of
                                          all persons of the cohort (past data, treated symmetrically for all persons)
  person        r / rho_p                 rho_p: the person's own error scale from his/her context windows, shrunk
                                          to the population: sqrt((sum r_c^2 + K m) / (n_c + K)), r_c over context
                                          windows x 4 horizons, m = pooled mean of r_c^2 over the population, K = 20
                                          (about 5 context windows; fixed in advance, sensitivity K = 0, 8, 40)
  input_person  r / (s_h(x) rho'_p)       rho'_p as rho_p but from the input-normalised context residuals
Leakage: rho_p uses glucose observed after meals that ended before day 3, i.e. before every eval window starts.
Outputs: results/reproduction/external/adaptive/summary.csv, paired.csv, conditional.csv
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "repro"))
from dataset import load, scenario_s1  # noqa: E402
from exp import PRED, log  # noqa: E402
from s1_conformal_recal import boot_cov, cq, features, fit_scale  # noqa: E402

OUT = ROOT / "results/reproduction/external/adaptive"
H = (30, 60, 90, 120)
ALPHAS = {80: 0.2, 95: 0.05}
K_MAIN = 20
K_SENS = (0, 8, 40)
MODELS = ["full", "catboost", "xgb", "ctxmod", "neural_ode", "lstm", "physio_pop"]
G0_BANDS = [(0, 100, "<100"), (100, 140, "100-140"), (140, 180, "140-180"), (180, 1e9, ">=180")]
N_BOOT = 2000


def residuals(sc, model, w):
    if sc == "s1":
        P = np.load(PRED / f"{model}__S1.npz")["pred"].astype(float)
    elif sc == "s3":
        P = np.load(PRED / f"{model}__S3.npz")["pred"].astype(float)
    else:
        from run_s4 import horizon_errors
        P = np.load(PRED / "s4" / f"{model}.npz")["pred"].astype(float)
        R = np.full((len(w), len(H)), np.nan)
        for j, h in enumerate(H):
            ok, p, y = horizon_errors(w, P, h)
            R[ok, j] = np.abs(y[ok] - p[ok])
        return R
    cols = [h // 5 - 1 for h in H]
    return np.where(w.tgt_mask[:, cols] & ~np.isnan(P[:, cols]), np.abs(w.tgt_g[:, cols] - P[:, cols]), np.nan)


def person_scale(R, person, ctx, pop_rows, K):
    """rho_p for every row: shrunk RMS of the person's context residuals (all 4 horizons)."""
    rc = R[ctx & pop_rows]
    m = float(np.nanmean(rc ** 2))
    rho = np.full(len(R), np.sqrt(m))
    for p in np.unique(person[pop_rows]):
        c = ctx & pop_rows & (person == p)
        v = R[c][~np.isnan(R[c])]
        rho[pop_rows & (person == p)] = np.sqrt((np.sum(v ** 2) + K * m) / (len(v) + K))
    return rho


def half_widths(Sn, scale, person, ev, unit_of):
    """Conformal half-widths for eval windows: q(normalised scores of the other persons in the same unit) x scale."""
    Q = {lvl: np.full(Sn.shape, np.nan) for lvl in ALPHAS}
    for u in np.unique(unit_of[ev]):
        rows = np.flatnonzero(ev & (unit_of == u))
        for p in np.unique(person[rows]):
            r_p, cal = rows[person[rows] == p], rows[person[rows] != p]
            for lvl, a in ALPHAS.items():
                for j in range(len(H)):
                    Q[lvl][r_p, j] = cq(Sn[cal, j], a) * scale[r_p, j]
    return Q


def run_cohort(sc, w, person, unit_of, pop_rows, fold_of, rng):
    X = features(w)
    day = w.meta.day.to_numpy(float)
    ctx = (day + 120 / 1440) <= 3
    ev = (day >= 3) & pop_rows
    grp = w.meta.group.to_numpy().astype(str) if "group" in w.meta else np.full(len(w), "all")
    g0 = w.hist_g[:, -1].astype(float)
    rows_s, rows_c, Wk = [], [], {}
    for m in MODELS:
        f = {"s1": PRED / f"{m}__S1.npz", "s3": PRED / f"{m}__S3.npz"}.get(sc, PRED / "s4" / f"{m}.npz")
        if not f.exists():
            continue
        R = residuals(sc if sc in ("s1", "s3") else "s4", m, w)
        # input scale s_h(x)
        S = np.full(R.shape, np.nan)
        for j in range(len(H)):
            if sc == "s1":
                for k in range(5):
                    tr, te = fold_of != k, fold_of == k
                    S[te, j] = fit_scale(X[tr], R[tr, j])(X[te])
            else:
                fit = ctx & pop_rows
                S[pop_rows, j] = fit_scale(X[fit], R[fit, j])(X[pop_rows])
        one = np.ones_like(R)
        variants = {"const": one}
        variants["input"] = S
        for K in (K_MAIN,) + K_SENS:
            rho = person_scale(R, person, ctx, pop_rows, K)[:, None] * one
            variants[f"person_K{K}"] = rho
            rho2 = person_scale(R / S, person, ctx, pop_rows, K)[:, None] * one
            variants[f"input_person_K{K}"] = S * rho2
        for name, scale in variants.items():
            Q = half_widths(R / scale, scale, person, ev, unit_of)
            for lvl, a in ALPHAS.items():
                q = Q[lvl]
                Wk[(m, name, lvl)] = (R, q)
                for j, h in enumerate(H):
                    ok = ev & ~np.isnan(R[:, j]) & ~np.isnan(q[:, j])
                    r, hw = R[ok, j], q[ok, j]
                    cov = r <= hw
                    wink = 2 * hw + (2 / a) * np.maximum(r - hw, 0)
                    pp = pd.DataFrame(dict(p=person[ok], c=cov)).groupby("p")["c"].agg(["mean", "size"])
                    big = pp[pp["size"] >= 5]["mean"] * 100
                    lo, hi = boot_cov(cov, person[ok], rng)
                    row = dict(scenario=sc, model=m, method=name, level=lvl, horizon=h, n=int(ok.sum()),
                               n_persons=len(pp), coverage=cov.mean() * 100, cov_lo=lo, cov_hi=hi,
                               person_cov_mean=pp["mean"].mean() * 100, person_cov_min=pp["mean"].min() * 100,
                               persons5=len(big), persons5_below=int((big < lvl - 10).sum()),
                               person5_cov_sd=float(big.std()), width_mean=float(np.mean(2 * hw)),
                               width_median=float(np.median(2 * hw)), winkler=float(np.mean(wink)))
                    for g in sorted(set(grp[ok])):
                        row[f"cov_{g}"] = cov[grp[ok] == g].mean() * 100
                    rows_s.append(row)
                    if h == 60:
                        for lo_, hi_, lab in G0_BANDS:
                            s = (g0[ok] >= lo_) & (g0[ok] < hi_)
                            if s.any():
                                rows_c.append(dict(scenario=sc, model=m, method=name, level=lvl, stratum="g0", band=lab,
                                                   n=int(s.sum()), coverage=cov[s].mean() * 100,
                                                   width_mean=float(np.mean(2 * hw[s]))))
                        for g in sorted(set(grp[ok])):
                            s = grp[ok] == g
                            rows_c.append(dict(scenario=sc, model=m, method=name, level=lvl, stratum="group", band=g,
                                               n=int(s.sum()), coverage=cov[s].mean() * 100,
                                               width_mean=float(np.mean(2 * hw[s]))))
    return rows_s, rows_c, Wk


def paired(sc, Wk, person, rng, pairs):
    """Pooled Winkler difference (a - b) with person bootstrap, eval windows common to both."""
    out = []
    for (ma, na), (mb, nb) in pairs:
        for lvl, a in ALPHAS.items():
            if (ma, na, lvl) not in Wk or (mb, nb, lvl) not in Wk:
                continue
            (Ra, qa), (Rb, qb) = Wk[(ma, na, lvl)], Wk[(mb, nb, lvl)]
            for j, h in enumerate(H):
                ok = ~np.isnan(qa[:, j]) & ~np.isnan(qb[:, j]) & ~np.isnan(Ra[:, j]) & ~np.isnan(Rb[:, j])
                wa = 2 * qa[ok, j] + (2 / a) * np.maximum(Ra[ok, j] - qa[ok, j], 0)
                wb = 2 * qb[ok, j] + (2 / a) * np.maximum(Rb[ok, j] - qb[ok, j], 0)
                d = wa - wb
                pu, inv = np.unique(person[ok], return_inverse=True)
                idx = rng.integers(0, len(pu), (N_BOOT, len(pu)))
                s, c = np.bincount(inv, d, len(pu)), np.bincount(inv, None, len(pu))
                b = s[idx].sum(1) / c[idx].sum(1)
                out.append(dict(scenario=sc, a=f"{ma}:{na}", b=f"{mb}:{nb}", level=lvl, horizon=h, n=int(ok.sum()),
                                winkler_a=float(wa.mean()), winkler_b=float(wb.mean()), d=float(d.mean()),
                                d_lo=float(np.percentile(b, 2.5)), d_hi=float(np.percentile(b, 97.5))))
    return out


def main():
    t0, c0 = time.time(), time.process_time()
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20261127)
    S, C, D = [], [], []
    main_m = [f"person_K{K_MAIN}", f"input_person_K{K_MAIN}", "input"]
    pairs = [(("full", m), ("full", "const")) for m in main_m]
    pairs += [(("catboost", m), ("catboost", "const")) for m in main_m]
    pairs += [(("full", m), ("catboost", m)) for m in ["const"] + main_m]
    # S1
    w = load("cgmacros")
    fold_of = np.full(len(w), -1)
    for k in range(5):
        fold_of[scenario_s1(w, k)[1]] = k
    person = w.meta.sid.to_numpy().astype(str)
    s, c, Wk = run_cohort("s1", w, person, fold_of, np.ones(len(w), bool), fold_of, rng)
    S += s; C += c; D += paired("s1", Wk, person, rng, pairs)
    print(f"s1 done ({time.time() - t0:.0f}s)", flush=True)
    # S3
    w = load("bigideas")
    person = w.meta.sid.to_numpy().astype(str)
    s, c, Wk = run_cohort("s3", w, person, np.zeros(len(w), int), np.ones(len(w), bool), None, rng)
    S += s; C += c; D += paired("s3", Wk, person, rng, pairs)
    print(f"s3 done ({time.time() - t0:.0f}s)", flush=True)
    # S4 (primary population and all windows)
    from run_s4 import populations
    w = load("shanghai", sensor="libre")
    person = w.meta.person.to_numpy().astype(str)
    for pop, sel in populations(w).items():
        if pop == "S4-ins":
            continue
        s, c, Wk = run_cohort("s4" if pop == "S4" else "s4all", w, person, np.zeros(len(w), int), sel, None, rng)
        S += s; C += c; D += paired("s4" if pop == "S4" else "s4all", Wk, person, rng, pairs)
    print(f"s4 done ({time.time() - t0:.0f}s)", flush=True)
    S, C, D = pd.DataFrame(S), pd.DataFrame(C), pd.DataFrame(D)
    S.to_csv(OUT / "summary.csv", index=False, float_format="%.3f")
    C.to_csv(OUT / "conditional.csv", index=False, float_format="%.3f")
    D.to_csv(OUT / "paired.csv", index=False, float_format="%.3f")
    x = S[(S.horizon == 60) & (S.model == "full")]
    for sc, g in x.groupby("scenario"):
        met = {f"{r.method}_{r.level}": [round(r.coverage, 1), round(r.width_mean, 1), round(r.winkler, 1),
                                          r.persons5_below] for r in g.itertuples() if not r.method.endswith(("K0", "K8", "K40"))}
        log(f"R-conformal-adaptive-full-{sc}", 5, "repro/conformal_adaptive.py",
            dict(scenario=sc, K=K_MAIN, eval="day>=3", plan="plan disi 20 (post hoc)"), "-", time.time() - t0,
            time.process_time() - c0, met, "metrics: coverage, width, Winkler, persons(>=5 eval windows) >10 pt below")
    show = x[~x.method.str.endswith(("K0", "K8", "K40"))]
    print(show[["scenario", "method", "level", "n", "coverage", "cov_lo", "cov_hi", "persons5", "persons5_below",
                "person5_cov_sd", "width_mean", "winkler"]].to_string(index=False, float_format=lambda v: f"{v:.1f}"))
    d = D[D.horizon == 60]
    print(d[["scenario", "a", "b", "level", "winkler_a", "winkler_b", "d", "d_lo", "d_hi"]]
          .to_string(index=False, float_format=lambda v: f"{v:.1f}"))


if __name__ == "__main__":
    main()
