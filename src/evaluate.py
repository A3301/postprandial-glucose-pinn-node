"""Phase 5 evaluation: aggregates all prediction files in results/preds into tables (docs/analysis_plan.md §5-8).

Outputs in results/phase5/:
  s1_horizons.csv        per model x horizon: RMSE/MAE/MARD/Clarke/Parkes + person-bootstrap 95% CI of RMSE/MAE
  s1_secondary.csv       events (>180, <70), time lag, G2 (iAUC/peak)
  s1_tests.csv           primary endpoint: paired Wilcoxon (per-person RMSE@60) proposed vs each model, Holm
  s1_subgroups.csv       RMSE@60 by diabetes group
  s2_personalisation.csv eval-day windows (day >= 3): global, N=1..3 context, fine-tune, NFP, physio_pers
  s3_external.csv        BIG IDEAs (cold, and N=3 personalised on day >= 3)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dataset import ROOT, load  # noqa: E402
from exp import PRED  # noqa: E402
import metrics as M  # noqa: E402

OUT = ROOT / "results/phase5"
OUT.mkdir(parents=True, exist_ok=True)
PROPOSED = "full"
DATA_DRIVEN = ["ridge_cgm", "xgb", "catboost", "lstm", "tcn", "transformer", "arima", "arimax", "neural_ode"]
# Holm family of the primary endpoint (plan §5: proposed x each baseline). Ablations / HbA1c run are a
# separate descriptive family and never enter this correction.
BASELINES = ["persist", "linear", "arima", "arimax", "ridge_cgm", "xgb", "catboost", "lstm", "tcn", "transformer",
             "physio_pop", "ctxmod", "neural_ode"]
ABLATIONS = ["no_physloss", "no_corr", "no_hyper", "no_static", "no_activity", "hba1c"]
LABELS = {"persist": "Kalıcılık", "linear": "Doğrusal ekstrapolasyon", "arima": "ARIMA", "arimax": "ARIMAX",
          "ridge_cgm": "Ridge (yalnız CGM) [Saha]", "xgb": "XGBoost", "catboost": "CatBoost [Saha]",
          "lstm": "LSTM", "tcn": "TCN", "transformer": "Transformer (PatchTST)", "physio_pop": "Yalnız fizyolojik (popülasyon)",
          "physio_pers": "Yalnız fizyolojik (kişiye uydurulmuş)", "ctxmod": "Bağlam-modülasyonlu fizik-rehberli NODE [IoT-J 2026]",
          "neural_ode": "Sinirsel ODE (fizik terimsiz)", "full": "Önerilen: PINN + NODE + hiperağ",
          "no_physloss": "Ablasyon: fizik kaybı yok", "no_corr": "Ablasyon: sinirsel düzeltme yok",
          "no_hyper": "Ablasyon: hiperağ yok", "no_static": "Ablasyon: kişi özellikleri yok",
          "no_activity": "Ablasyon: aktivite yok", "hba1c": "Ek: HbA1c girdili (etiket riski)"}


def available(scenario):
    return sorted(p.name.split("__")[0] for p in PRED.glob(f"*__{scenario}.npz"))


def load_p(model, scenario):
    return np.load(PRED / f"{model}__{scenario}.npz")["pred"]


def horizon_rows(name, w, P, rows_mask=None, with_ci=True):
    Y, Mk = w.tgt_g, w.tgt_mask.copy()
    if rows_mask is not None:
        Mk &= rows_mask[:, None]
    Mk &= ~np.isnan(P)
    tab = M.horizon_table(Y, np.nan_to_num(P), Mk)
    tab.insert(0, "model", name)
    if with_ci:
        sids = w.meta.sid.to_numpy()
        ci = [M.bootstrap_ci(Y, np.nan_to_num(P), Mk, sids, h=h) for h in M.HORIZONS]
        tab["rmse_lo"], tab["rmse_hi"] = [c[0] for c in ci], [c[1] for c in ci]
        ci = [M.bootstrap_ci(Y, np.nan_to_num(P), Mk, sids, h=h, stat="mae") for h in M.HORIZONS]
        tab["mae_lo"], tab["mae_hi"] = [c[0] for c in ci], [c[1] for c in ci]
    return tab


def s1(w):
    models = available("S1")
    tabs, sec, pp, sub = [], [], {}, []
    for m in models:
        P = load_p(m, "S1")
        tabs.append(horizon_rows(m, w, P))
        Mk = w.tgt_mask & ~np.isnan(P)
        Pn = np.nan_to_num(P)
        sec.append(dict(model=m, **{f"hyper_{k}": v for k, v in M.events(w.tgt_g, Pn, Mk, 180, True).items()},
                        **{f"hypo_{k}": v for k, v in M.events(w.tgt_g, Pn, Mk, 70, False).items()},
                        lag_min=M.time_lag(w.tgt_g, Pn, Mk), **M.g2_metrics(w.tgt_g, Pn, Mk, w.hist_g[:, -1])))
        pp[m] = M.per_person_rmse(w.tgt_g, Pn, Mk, w.meta.sid.to_numpy(), h=60)
        for g in ["healthy", "prediabetes", "T2D"]:
            r = (w.meta.group == g).to_numpy()
            i = M.hidx(60); ok = Mk[:, i] & r
            sub.append(dict(model=m, group=g, n=int(ok.sum()), rmse60=float(np.sqrt(np.mean((Pn[ok, i] - w.tgt_g[ok, i]) ** 2)))))
    H = pd.concat(tabs); H.to_csv(OUT / "s1_horizons.csv", index=False)
    pd.DataFrame(sec).to_csv(OUT / "s1_secondary.csv", index=False)
    pd.DataFrame(sub).to_csv(OUT / "s1_subgroups.csv", index=False)
    conformal(w)
    if PROPOSED in pp:
        for fam, names, fn in (("baselines", BASELINES, "s1_tests.csv"), ("ablations", ABLATIONS, "s1_tests_ablations.csv")):
            sub_pp = {k: v for k, v in pp.items() if k == PROPOSED or k in names}
            if len(sub_pp) < 2:
                continue
            tests_with_ci(w, sub_pp, {k: load_p(k, "S1") for k in sub_pp}, None).assign(family=fam).to_csv(OUT / fn, index=False)
        # plan dışı 14 (reviewer round 1): ablations are single-seed, the full model is a 3-seed average. Repeat the
        # ablation family against the full model trained with seed 0 only (same per-fold configurations).
        ref0 = f"{PROPOSED}_seed0"
        if ref0 in pp:
            sub_pp = {k: v for k, v in pp.items() if k == ref0 or k in ABLATIONS}
            tests_with_ci(w, sub_pp, {k: load_p(k, "S1") for k in sub_pp}, None, ref=ref0).assign(
                family="ablations_seed_matched").to_csv(OUT / "s1_tests_ablations_seed0.csv", index=False)
        s1_secondary_horizons(w)
    return H


def s1_secondary_horizons(w):
    """Plan §6: the H1 test repeated at 90 and 120 min as secondary endpoints (baselines family, Holm per horizon)."""
    names = [m for m in available("S1") if m == PROPOSED or m in BASELINES]
    preds = {k: load_p(k, "S1") for k in names}
    out = []
    for h in (90, 120):
        pp = {k: M.per_person_rmse(w.tgt_g, np.nan_to_num(P), w.tgt_mask & ~np.isnan(P), w.meta.sid.to_numpy(), h=h)
              for k, P in preds.items()}
        out.append(tests_with_ci(w, pp, preds, None, h=h).rename(columns={f"diff_rmse{h}_lo": "diff_lo",
                                                                          f"diff_rmse{h}_hi": "diff_hi"}).assign(horizon=h))
    pd.concat(out).to_csv(OUT / "s1_tests_h90_h120.csv", index=False)


def conformal(w):
    """Empirical coverage and mean width of the split-conformal intervals (80 %, 95 %) in S1, per horizon."""
    rows = []
    for f in sorted(PRED.glob("*__S1_conformal.npz")):
        m = f.name.split("__")[0]
        C = np.load(f); P = load_p(m, "S1")
        for lvl, key in ((80, "q80"), (95, "q95")):
            Q = C[key]
            for h in M.HORIZONS:
                i = M.hidx(h); ok = w.tgt_mask[:, i] & ~np.isnan(P[:, i]) & ~np.isnan(Q[:, i])
                cov = np.abs(w.tgt_g[ok, i] - P[ok, i]) <= Q[ok, i]
                pc = pd.Series(cov).groupby(w.meta.sid.to_numpy()[ok]).mean()
                rows.append(dict(model=m, level=lvl, horizon=h, n=int(ok.sum()), coverage=float(cov.mean() * 100),
                                 width_mean=float(2 * Q[ok, i].mean()), person_cov_min=float(pc.min() * 100),
                                 person_cov_median=float(pc.median() * 100)))
    if rows:
        pd.DataFrame(rows).to_csv(OUT / "s1_conformal.csv", index=False)


def tests_with_ci(w, pp, preds, rows_mask, ref=None, h=60):
    """Paired Wilcoxon + Holm of per-person RMSE@h (ref vs each), plus person-bootstrap CI of the pooled RMSE
    difference ref - comparator on the windows where both predictions exist."""
    ref = ref or PROPOSED
    T = M.wilcoxon_holm(pp, ref)
    P0 = preds[ref]
    lo_, hi_ = [], []
    for c in T.comparator:
        Mk = w.tgt_mask & ~np.isnan(P0) & ~np.isnan(preds[c])
        if rows_mask is not None:
            Mk &= rows_mask[:, None]
        lo, hi = M.bootstrap_diff_ci(w.tgt_g, np.nan_to_num(P0), np.nan_to_num(preds[c]), Mk, w.meta.sid.to_numpy(), h)
        lo_.append(lo); hi_.append(hi)
    T[f"diff_rmse{h}_lo"], T[f"diff_rmse{h}_hi"] = lo_, hi_
    return T


def s2(w):
    ev = (w.meta.day >= 3).to_numpy()
    rows = []
    for m in available("S1"):
        rows.append(horizon_rows(f"{m} (global, N=0)", w, load_p(m, "S1"), ev, with_ci=True))
    for sc in ["S2_N1", "S2_N2", "S2_N3", "S2_ft", "S2_nfp_ctx3", "S2_nfp_online", "S2"]:
        for m in available(sc):
            rows.append(horizon_rows(f"{m} ({sc})", w, load_p(m, sc), ev, with_ci=True))
    T = pd.concat(rows); T.to_csv(OUT / "s2_personalisation.csv", index=False)
    # H2: proposed with N=3 context vs global (N=0), fine-tune, NFP (on every available base) and physio_pers
    ref = f"{PROPOSED}__S2_N3"
    if (PRED / f"{ref}.npz").exists():
        preds = {ref: load_p(PROPOSED, "S2_N3"), f"{PROPOSED}__global": load_p(PROPOSED, "S1")}
        for sc in ["S2_ft", "S2_nfp_ctx3"]:
            for m in available(sc):
                preds[f"{m}__{sc}"] = load_p(m, sc)
        for m in available("S2"):
            preds[f"{m}__S2"] = load_p(m, "S2")
        sids = w.meta.sid.to_numpy()
        pp = {k: M.per_person_rmse(w.tgt_g, np.nan_to_num(P), w.tgt_mask & ev[:, None] & ~np.isnan(P), sids, 60)
              for k, P in preds.items()}
        tests_with_ci(w, pp, preds, ev, ref=ref).to_csv(OUT / "s2_tests.csv", index=False)
    return T


def s3(wb):
    rows = []
    ev = (wb.meta.day >= 3).to_numpy()
    for m in available("S3"):
        rows.append(horizon_rows(f"{m} (S3)", wb, load_p(m, "S3")))
        rows.append(horizon_rows(f"{m} (S3, gün>=3)", wb, load_p(m, "S3"), ev))
    for m in available("S3p"):
        rows.append(horizon_rows(f"{m} (S3p, N=3, gün>=3)", wb, load_p(m, "S3p"), ev))
    T = pd.concat(rows); T.to_csv(OUT / "s3_external.csv", index=False)
    # H3: proposed vs physics-free equivalent and data-driven baselines (Wilcoxon + Holm + bootstrap CI)
    preds = {m: load_p(m, "S3") for m in available("S3") if m == PROPOSED or m in BASELINES}
    pp = {m: M.per_person_rmse(wb.tgt_g, np.nan_to_num(P), wb.tgt_mask & ~np.isnan(P), wb.meta.sid.to_numpy(), 60)
          for m, P in preds.items()}
    if PROPOSED in pp and len(pp) > 1:
        tests_with_ci(wb, pp, preds, None).to_csv(OUT / "s3_tests.csv", index=False)
    return T


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parts", nargs="*", default=["s1", "s2", "s3"])
    ap.add_argument("--proposed", default="full", help="reference model (only changed for pipeline smoke tests)")
    ap.add_argument("--out", default=None, help="output dir override (smoke tests)")
    a = ap.parse_args()
    global PROPOSED, OUT
    PROPOSED = a.proposed
    if a.out:
        OUT = Path(a.out); OUT.mkdir(parents=True, exist_ok=True)
    w = load("cgmacros")
    if "s1" in a.parts:
        H = s1(w)
        print(H[H.horizon == 60][["model", "n", "rmse", "rmse_lo", "rmse_hi", "mae", "mard", "clarke_AB", "parkes1_AB"]]
              .sort_values("rmse").round(2).to_string(index=False))
    if "s2" in a.parts:
        T = s2(w)
        print(T[T.horizon == 60][["model", "n", "rmse", "rmse_lo", "rmse_hi"]].round(2).to_string(index=False))
    if "s3" in a.parts:
        T = s3(load("bigideas"))
        print(T[T.horizon == 60][["model", "n", "rmse", "rmse_lo", "rmse_hi"]].round(2).to_string(index=False))


if __name__ == "__main__":
    main()
