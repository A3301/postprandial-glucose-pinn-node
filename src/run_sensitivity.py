"""Sensitivity analyses (docs/analysis_plan.md §8.1, 8.4, 8.5) in scenario S1 for the proposed model, the best
data-driven baseline of the primary analysis (CatBoost) and persistence.

Variants:
  libre        CGMacros Libre (native 15 min); history aligned to the last native reading <= t0 (carried forward
               at most 10 min); horizon h is evaluated at the native reading anchor + h (grid offset h - delta)
  merge0       meal-merge rule: no merging (identical timestamps only)
  merge60      meal-merge rule: 60 min
  incl_future  windows with another meal within 120 min included (the future meal is never an input)
No re-tuning: each outer fold reuses the configuration chosen in the primary analysis (hybrid: full__S1 extra;
CatBoost: experiments/log.csv F3-catboost-S1); hybrid with one seed (as the ablations). Same person-level folds.
Outputs: results/preds/sens/{variant}__{model}.npz, results/phase5/sensitivity.csv, sensitivity_tests.csv
"""
from __future__ import annotations

import argparse
import ast
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent / "baselines"))
from dataset import ROOT, Standardizer, load, scenario_s1, tabular  # noqa: E402
from exp import PRED, log, set_threads  # noqa: E402
import metrics as M  # noqa: E402

VARIANTS = {"libre": dict(ds="cgmacros", sensor="libre"), "merge0": dict(ds="cgmacros_m0"),
            "merge60": dict(ds="cgmacros_m60"), "incl_future": dict(ds="cgmacros", rule="incl_future")}
OUTP = PRED / "sens"
OUT = ROOT / "results/phase5"
CLIP = (40.0, 400.0)


def catboost_cfgs():
    rows = [r for r in csv.DictReader(open(ROOT / "experiments/log.csv", encoding="utf-8"))
            if r["experiment_id"] == "F3-catboost-S1"]
    L = ast.literal_eval(rows[-1]["notes"].split(":", 1)[1].strip())
    return [c for _, c in L]


def hybrid_cfgs():
    ex = json.loads(str(np.load(PRED / "full__S1.npz")["extra"]))
    return {d["fold"]: d["cfg"] for d in ex["info"]}


def eval_index(w, variant, h):
    """Column of the target grid used for horizon h (per window)."""
    n = len(w)
    if variant == "libre":
        d = np.nan_to_num(w.meta.libre_delta.to_numpy(float)).astype(int)
        return (h - d) // 5 - 1
    return np.full(n, M.hidx(h))


def horizon_errors(w, variant, P, h):
    j = eval_index(w, variant, h)
    r = np.arange(len(w))
    ok = w.tgt_mask[r, j] & ~np.isnan(P[r, j])
    return ok, P[r, j], w.tgt_g[r, j]


def run_variant(variant, models, n_threads):
    from run_tabular import fill_targets, fit_predict  # noqa: E402
    from run_hybrid import ens_predict, fit_one  # noqa: E402
    kw = VARIANTS[variant]
    ds = kw["ds"]
    w = load(ds, sensor=kw.get("sensor", "primary"), rule=kw.get("rule", "primary"))
    OUTP.mkdir(parents=True, exist_ok=True)
    cat, hyb = catboost_cfgs(), hybrid_cfgs()
    preds = {}
    for model in models:
        f = OUTP / f"{variant}__{model}.npz"
        if f.exists():
            preds[model] = np.load(f)["pred"]; continue
        t0, c0 = time.time(), time.process_time()
        P = np.full_like(w.tgt_g, np.nan)
        for k in range(5):
            itr, ite = scenario_s1(w, k)
            wtr, wte = w.subset(itr), w.subset(ite)
            if model == "persist":
                P[ite] = np.repeat(wte.hist_g[:, -1:], 24, axis=1)
            elif model == "catboost":
                X, Xte = tabular(wtr), tabular(wte)
                g0 = wtr.hist_g[:, -1:]
                Yf = fill_targets(np.nan_to_num(wtr.tgt_g - g0), wtr.tgt_mask)
                st = Standardizer().fit(X)
                Pk = fit_predict("cat", cat[k], st.transform(X), Yf, st.transform(Xte), n_threads)
                P[ite] = np.clip(Pk + wte.hist_g[:, -1:], *CLIP)
            elif model == "full":
                ms, B, best, _ = fit_one(wtr, ds, "full", ("Age", "BMI", "sex_m"), True, 0, k, 40, 6,
                                         fixed_cfg=hyb[k], seeds=(0,))
                P[ite] = ens_predict(ms, B(wte, ds), cold=True)
            print(f"  {variant} {model} fold {k} ({time.time() - t0:.0f}s)", flush=True)
        np.savez_compressed(f, pred=P, sid=w.meta.sid.to_numpy().astype(str), meal_idx=w.meta.meal_idx.to_numpy())
        ok, p, y = horizon_errors(w, variant, P, 60)
        rm = float(np.sqrt(np.mean((p[ok] - y[ok]) ** 2)))
        log(f"F5-sens-{variant}-{model}", 5, "src/run_sensitivity.py", dict(variant=variant, model=model, **kw),
            "0", time.time() - t0, time.process_time() - c0, dict(rmse60=round(rm, 2), n_windows=len(w)),
            "fixed per-fold configs from primary analysis")
        print(f"{variant} {model}: RMSE60={rm:.2f} n={len(w)}", flush=True)
        preds[model] = P
    return w, preds


def summarise(variant, w, preds):
    rows, tests = [], []
    sids = w.meta.sid.to_numpy()
    for model, P in preds.items():
        for h in M.HORIZONS:
            ok, p, y = horizon_errors(w, variant, P, h)
            e = p[ok] - y[ok]
            # person bootstrap via the generic helper on a 1-column view
            Y1, P1, M1 = y[:, None].repeat(24, 1), p[:, None].repeat(24, 1), ok[:, None].repeat(24, 1)
            lo, hi = M.bootstrap_ci(Y1, np.nan_to_num(P1), M1, sids, h=60)
            rows.append(dict(variant=variant, model=model, horizon=h, n=int(ok.sum()), n_persons=len(set(sids[ok])),
                             rmse=float(np.sqrt(np.mean(e ** 2))), rmse_lo=lo, rmse_hi=hi, mae=float(np.mean(np.abs(e)))))
    if "full" in preds and len(preds) > 1:
        pp = {}
        for model, P in preds.items():
            ok, p, y = horizon_errors(w, variant, P, 60)
            pp[model] = pd.DataFrame({"sid": sids[ok], "e2": (p[ok] - y[ok]) ** 2}).groupby("sid").e2.mean() ** 0.5
        T = M.wilcoxon_holm(pp, "full"); T.insert(0, "variant", variant)
        tests.append(T)
    return rows, tests


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", nargs="*", default=list(VARIANTS))
    ap.add_argument("--models", nargs="*", default=["persist", "catboost", "full"])
    a = ap.parse_args()
    n_threads = set_threads()
    rows, tests = [], []
    for v in a.variants:
        w, preds = run_variant(v, a.models, n_threads)
        r, t = summarise(v, w, preds)
        rows += r; tests += t
        pd.DataFrame(rows).to_csv(OUT / "sensitivity.csv", index=False)
        if tests:
            pd.concat(tests).to_csv(OUT / "sensitivity_tests.csv", index=False)
    S = pd.DataFrame(rows)
    print(S[S.horizon == 60].round(2).to_string(index=False))


if __name__ == "__main__":
    main()
