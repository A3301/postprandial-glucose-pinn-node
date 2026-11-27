"""Phase 3 ARIMA / ARIMAX baselines.

ARIMA: per window, fit on the 37-point (180 min) history only; order chosen by AIC from
       {(1,1,0), (2,1,0), (1,1,1)}; forecast 24 steps.
ARIMAX: the meal carbohydrates are a known exogenous input at t0, but the history rarely contains a meal, so a
       per-window coefficient is not identifiable. Two-stage approximation: ARIMA forecast + a meal-response
       correction delta_h = a_h + b_h * carbs + c_h * fat + d_h * protein (per horizon step h) fitted by least squares
       on training-fold residuals (truth - ARIMA). Documented as ARIMA + learned exogenous meal effect.
"""
from __future__ import annotations

import sys
import time
import warnings
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dataset import load, scenario_s1  # noqa: E402
from exp import log, save_preds  # noqa: E402

ORDERS = [(1, 1, 0), (2, 1, 0), (1, 1, 1)]
CLIP = (40.0, 400.0)


def arima_one(h):
    from statsmodels.tsa.arima.model import ARIMA
    warnings.filterwarnings("ignore")
    best = (np.inf, None)
    for o in ORDERS:
        try:
            r = ARIMA(h.astype(float), order=o).fit()
            if r.aic < best[0]:
                best = (r.aic, r)
        except Exception:  # noqa: BLE001
            continue
    if best[1] is None:
        return np.repeat(h[-1], 24)
    return np.clip(best[1].forecast(24), *CLIP)


def arima_all(w, n_jobs=3):
    return np.asarray(Parallel(n_jobs=n_jobs)(delayed(arima_one)(h) for h in w.hist_g))


def exog(w):
    m = w.meta
    return np.column_stack([np.ones(len(m)), m.carbs.fillna(0), m.fat.fillna(0), m.protein.fillna(0)])


def fit_correction(w, P):
    X = exog(w)
    R = np.where(w.tgt_mask, w.tgt_g - P, np.nan)
    B = np.zeros((X.shape[1], 24))
    for j in range(24):
        ok = ~np.isnan(R[:, j])
        B[:, j] = np.linalg.lstsq(X[ok], R[ok, j], rcond=None)[0]
    return B


def main():
    w, wb = load("cgmacros"), load("bigideas")
    t0, c0 = time.time(), time.process_time()
    Pa = arima_all(w)
    Pab = arima_all(wb)
    t_arima = time.time() - t0
    Px = np.full_like(Pa, np.nan)
    for k in range(5):
        itr, ite = scenario_s1(w, k)
        B = fit_correction(w.subset(itr), Pa[itr])
        Px[ite] = np.clip(Pa[ite] + exog(w.subset(ite)) @ B, *CLIP)
    Pxb = np.clip(Pab + exog(wb) @ fit_correction(w, Pa), *CLIP)
    i = 60 // 5 - 1
    for name, P, ww, sc in (("arima", Pa, w, "S1"), ("arima", Pab, wb, "S3"), ("arimax", Px, w, "S1"), ("arimax", Pxb, wb, "S3")):
        save_preds(name, sc, P)
        rm = float(np.sqrt(np.mean(((P[:, i] - ww.tgt_g[:, i]) ** 2)[ww.tgt_mask[:, i]])))
        log(f"F3-{name}-{sc}", 3, "src/baselines/run_arima.py", dict(orders=ORDERS), "", time.time() - t0,
            time.process_time() - c0, dict(rmse60=round(rm, 2)), f"ARIMA fits {t_arima:.0f}s")
        print(f"{name} {sc}: RMSE60={rm:.2f}", flush=True)


if __name__ == "__main__":
    main()
