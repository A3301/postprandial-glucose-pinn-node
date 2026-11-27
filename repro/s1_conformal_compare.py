"""Post hoc (plan dışı), 2026-11-27: paired comparison of interval quality between the proposed model and the
comparators when every model is calibrated the same way (results/preds/<model>__S1_conformal_recal.npz,
written by repro/s1_conformal_recal.py). Statistic: pooled mean interval (Winkler) score and mean width,
difference proposed - comparator on the common windows, with a person-bootstrap 95 % CI (2000 resamples).
Output: results/reproduction/s1/conformal/paired_interval_scores.csv
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from dataset import load  # noqa: E402
from exp import PRED, log  # noqa: E402

OUT = ROOT / "results/reproduction/s1/conformal"
REF = "full"
COMP = ["catboost", "ctxmod", "neural_ode", "xgb", "lstm", "tcn", "transformer", "physio_pop", "ridge_cgm"]
METHODS = ["lopo_fold", "norm_fold"]
N_BOOT = 2000


def scores(Y, P, q, a):
    lo, hi = P - q, P + q
    return (hi - lo) + (2 / a) * (np.maximum(lo - Y, 0) + np.maximum(Y - hi, 0)), hi - lo


def main():
    t0, c0 = time.time(), time.process_time()
    w = load("cgmacros")
    Y, sids = w.tgt_g.astype(float), w.meta.sid.to_numpy()
    u, inv = np.unique(sids, return_inverse=True)
    rng = np.random.default_rng(20261127)
    idx = rng.integers(0, len(u), (N_BOOT, len(u)))
    load_m = lambda m: (np.load(PRED / f"{m}__S1.npz")["pred"].astype(float),  # noqa: E731
                        np.load(PRED / f"{m}__S1_conformal_recal.npz"))
    Pr, Qr = load_m(REF)
    rows = []
    for c in COMP:
        Pc, Qc = load_m(c)
        for meth in METHODS:
            for lvl, a in ((80, 0.2), (95, 0.05)):
                for h in (30, 60, 90, 120):
                    i = h // 5 - 1
                    qr, qc = Qr[f"q{lvl}_{meth}"][:, i], Qc[f"q{lvl}_{meth}"][:, i]
                    ok = w.tgt_mask[:, i] & ~np.isnan(qr) & ~np.isnan(qc)
                    wr, dr = scores(Y[ok, i], Pr[ok, i], qr[ok], a)
                    wc, dc = scores(Y[ok, i], Pc[ok, i], qc[ok], a)
                    ii = inv[ok]
                    cnt = np.bincount(ii, None, len(u))
                    out = dict(ref=REF, comparator=c, method=meth, level=lvl, horizon=h, n=int(ok.sum()))
                    for name, d in (("winkler", wr - wc), ("width", dr - dc)):
                        s = np.bincount(ii, d, len(u))
                        b = s[idx].sum(1) / cnt[idx].sum(1)
                        out.update({f"{name}_ref": float(np.mean(wr if name == "winkler" else dr)),
                                    f"{name}_comp": float(np.mean(wc if name == "winkler" else dc)),
                                    f"d_{name}": float(d.mean()), f"d_{name}_lo": float(np.percentile(b, 2.5)),
                                    f"d_{name}_hi": float(np.percentile(b, 97.5))})
                    rows.append(out)
    D = pd.DataFrame(rows)
    D.to_csv(OUT / "paired_interval_scores.csv", index=False, float_format="%.3f")
    x = D[(D.horizon == 60) & (D.method == "lopo_fold")]
    print(x[["comparator", "level", "winkler_ref", "winkler_comp", "d_winkler", "d_winkler_lo", "d_winkler_hi",
             "d_width", "d_width_lo", "d_width_hi"]].to_string(index=False, float_format=lambda v: f"{v:.1f}"))
    cb = x[x.comparator == "catboost"].set_index("level")
    log("R-conformal-paired-full-vs-comparators-S1", 5, "repro/s1_conformal_compare.py",
        dict(ref=REF, comparators=COMP, methods=METHODS, stat="pooled Winkler score / width, person bootstrap",
             plan="plan disi (post hoc)"), "-", time.time() - t0, time.process_time() - c0,
        {f"d_winkler{l}_60_vs_catboost": [round(cb.loc[l, k], 2) for k in ("d_winkler", "d_winkler_lo", "d_winkler_hi")]
         for l in cb.index}, "lopo_fold calibration; positive = proposed model worse")


if __name__ == "__main__":
    main()
