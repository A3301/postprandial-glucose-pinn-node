"""Reproduction check (2026-11-27): merge the per-fold reproduction outputs into S1 prediction files and
compare every model with the published S1 table (results/published/phase5/s1_horizons.csv).

Outputs
  results/preds/<model>__S1.npz          ensemble predictions in the original format (pred [N,24], extra)
  results/preds/<model>__S1_seeds.npz    per-seed predictions [S,N,24] (+ inner-validation predictions per fold)
  results/preds/full__S1_params.csv      cold-start person parameters (seed mean) + per-seed wb
  results/reproduction/s1/compare_horizons.csv  published vs reproduced metrics per model and horizon
  results/reproduction/s1/hybrid_seed_variance.csv  per-fold seed SD (as logged for the neural baselines) and per-seed RMSE60
  results/reproduction/s1/val_rmse_check.csv    reproduced inner-validation RMSE (seed 0) vs the value logged at tuning
"""
from __future__ import annotations

import ast
import csv
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from dataset import load  # noqa: E402
from exp import PRED, log, save_preds  # noqa: E402
from metrics import horizon_table  # noqa: E402
from run_hybrid import conformal_q  # noqa: E402

RS = PRED / "repro_s1"
OUT = ROOT / "results/reproduction/s1"
HYB = ["full", "ctxmod", "neural_ode", "no_physloss", "no_corr", "no_hyper", "no_static", "no_activity", "hba1c"]
NN = ["lstm", "tcn", "transformer"]


def log_info(exp_id):
    with (ROOT / "experiments/log_published.csv").open(encoding="utf-8") as f:
        r = [x for x in csv.DictReader(f) if x["experiment_id"] == exp_id][0]
    return ast.literal_eval(r["notes"])


def merge(model, w):
    files = [RS / f"{model}_fold{k}.npz" for k in range(5)]
    if not all(f.exists() for f in files):
        return None
    S = np.load(files[0])["pred_seed"].shape[0]
    Ps = np.full((S,) + w.tgt_g.shape, np.nan, np.float32)
    extra = dict(repro=True, folds=[])
    val = {}
    Q = {a: np.full(w.tgt_g.shape, np.nan) for a in (0.2, 0.05)}
    for k, f in enumerate(files):
        z = np.load(f)
        Ps[:, z["ite"]] = z["pred_seed"]
        val[f"iva_{k}"] = z["iva"]; val[f"val_seed_{k}"] = z["val_seed"]
        extra["folds"].append(json.loads(str(z["meta"])))
        if model not in NN:   # split-conformal half-widths exactly as in run_hybrid.py (inner-val ensemble residuals)
            yv, mv = w.tgt_g[z["iva"]], w.tgt_mask[z["iva"]]
            res = np.where(mv, np.abs(z["val_seed"].mean(0) - yv), np.nan)
            for a in (0.2, 0.05):
                Q[a][z["ite"]] = conformal_q(res, a)[None, :]
    if model not in NN:
        np.savez_compressed(PRED / f"{model}__S1_conformal.npz", q80=Q[0.2], q95=Q[0.05])
    save_preds(model, "S1", Ps.mean(0), extra)
    np.savez_compressed(PRED / f"{model}__S1_seeds.npz", pred_seed=Ps, **val)
    i = 11
    ok = w.tgt_mask[:, i]
    r = float(np.sqrt(np.mean((Ps.mean(0)[ok, i] - w.tgt_g[ok, i]) ** 2)))
    fm = extra["folds"]
    log(f"R-{model}-S1", 4 if model not in NN else 3, "repro/s1_hybrid_fixed.py" if model not in NN else
        "repro/s1_baselines.py neural", dict(model=model, fixed_cfg_from="log_published", threads=fm[0].get("threads")),
        ",".join(map(str, fm[0].get("seeds", [0, 1, 2]))), sum(f.get("wall_s", 0) for f in fm),
        sum(f.get("cpu_s", 0) for f in fm), dict(rmse60=round(r, 2)), "reproduction, no re-tuning; merged 5 folds")
    return Ps


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    w = load("cgmacros")
    Y, M = w.tgt_g, w.tgt_mask
    preds, seeds = {}, {}
    for m in HYB + NN:
        Ps = merge(m, w)
        if Ps is not None:
            seeds[m] = Ps
            preds[m] = Ps.mean(0)
    if "full" in seeds:
        preds["full_seed0"] = seeds["full"][0]
        save_preds("full_seed0", "S1", seeds["full"][0], dict(repro=True, note="seed 0 member of the full ensemble"))
    for m in ("persist", "linear", "ridge_cgm", "xgb", "catboost", "arima", "arimax", "physio_pop"):
        f = PRED / f"{m}__S1.npz"
        if f.exists():
            preds[m] = np.load(f)["pred"]

    # ---- published vs reproduced, per model and horizon
    pub = pd.read_csv(ROOT / "results/published/phase5/s1_horizons.csv")
    pub_seed0 = pd.read_csv(ROOT / "results/published/phase5/s1_ablations_seed0_rmse.csv").set_index("model")
    rows = []
    for m, P in preds.items():
        t = horizon_table(Y, P, M)
        for _, r in t.iterrows():
            pr = pub[(pub.model == m) & (pub.horizon == r.horizon)]
            row = dict(model=m, horizon=int(r.horizon), n=int(r.n), rmse=r.rmse, mae=r.mae,
                       clarke_AB=r.clarke_AB, parkes1_AB=r.parkes1_AB)
            if len(pr):
                pr = pr.iloc[0]
                row.update(rmse_pub=pr.rmse, mae_pub=pr.mae, n_pub=int(pr.n), clarke_AB_pub=pr.clarke_AB,
                           parkes1_AB_pub=pr.parkes1_AB)
            elif m == "full_seed0" and r.horizon == 60:
                row.update(rmse_pub=float(pub_seed0.loc["full_seed0", "rmse60"]))
            rows.append(row)
    cmp_ = pd.DataFrame(rows)
    cmp_["d_rmse"] = cmp_.rmse - cmp_.rmse_pub
    cmp_["exact_2dp"] = cmp_.rmse.round(2) == cmp_.rmse_pub.round(2)
    cmp_.to_csv(OUT / "compare_horizons.csv", index=False)
    print(cmp_[cmp_.horizon == 60][["model", "n", "rmse", "rmse_pub", "d_rmse", "exact_2dp"]]
          .to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    # ---- hybrid seed variance (same definition as the neural baselines' seed_std in the log)
    sv = []
    for m, Ps in seeds.items():
        if Ps.shape[0] < 2:
            continue
        for k in range(5):
            z = np.load(RS / f"{m}_fold{k}.npz")
            ite = z["ite"]
            sd = float(np.std(Ps[:, ite], axis=0).mean())
            i = 11
            ok = M[ite, i]
            per_seed = [float(np.sqrt(np.mean((Ps[s, ite][ok, i] - Y[ite][ok, i]) ** 2))) for s in range(Ps.shape[0])]
            sv.append(dict(model=m, fold=k, seed_sd=round(sd, 3),
                           **{f"rmse60_seed{s}": round(v, 3) for s, v in enumerate(per_seed)}))
        i = 11
        ok = M[:, i]
        pooled = [float(np.sqrt(np.mean((Ps[s][ok, i] - Y[ok, i]) ** 2))) for s in range(Ps.shape[0])]
        sv.append(dict(model=m, fold="pooled", seed_sd=round(float(np.std(Ps, axis=0).mean()), 3),
                       **{f"rmse60_seed{s}": round(v, 3) for s, v in enumerate(pooled)}))
    if sv:
        pd.DataFrame(sv).to_csv(OUT / "hybrid_seed_variance.csv", index=False)

    # ---- inner-validation RMSE (seed 0) vs value logged during tuning (same cfg, same seed)
    vc = []
    for m in HYB:
        try:
            logged = {d["fold"]: d["val_rmse"] for d in log_info(f"F4-{m}-S1")}
        except IndexError:
            continue
        for k in range(5):
            f = RS / f"{m}_fold{k}.npz"
            if f.exists():
                vc.append(dict(model=m, fold=k, val_rmse_seed0=round(float(np.load(f)["val_rmse"][0]), 2),
                               val_rmse_logged=logged.get(k)))
    for a in NN:
        logged = {d["fold"]: d["epochs"] for d in log_info(f"F3-{a}-S1")}
        for k in range(5):
            f = RS / f"{a}_fold{k}.npz"
            if f.exists():
                vc.append(dict(model=a, fold=k, epochs=np.load(f)["epochs"].tolist(), epochs_logged=logged.get(k)))
    if vc:
        pd.DataFrame(vc).to_csv(OUT / "val_rmse_check.csv", index=False)

    # ---- error grids: Clarke, Parkes type 1 (published) and Parkes type 2 (new), zone percentages per horizon
    from methcomp import glucose as ega
    zr = []
    for m, P in preds.items():
        for h in (30, 60, 90, 120):
            i = h // 5 - 1
            ok = M[:, i] & ~np.isnan(P[:, i])
            y, p = Y[ok, i].astype(float), np.clip(P[ok, i], 0, None).astype(float)
            row = dict(model=m, horizon=h, n=int(ok.sum()))
            for name, z in (("clarke", ega.clarkezones(list(y), list(p), "mgdl")),
                            ("parkes1", ega.parkeszones(1, list(y), list(p), "mgdl")),
                            ("parkes2", ega.parkeszones(2, list(y), list(p), "mgdl"))):
                vc = pd.Series(z).value_counts(normalize=True) * 100
                for zz in "ABCDE":
                    row[f"{name}_{zz}"] = round(float(vc.get(zz, 0.0)), 2)
                row[f"{name}_AB"] = round(float(vc.get("A", 0.0) + vc.get("B", 0.0)), 2)
            zr.append(row)
    pd.DataFrame(zr).to_csv(OUT / "error_grids.csv", index=False)

    # ---- neural baselines: reproduced seed SD vs the seed_std recorded in the published log
    nr = []
    for a in NN:
        if a not in seeds:
            continue
        logged = {d["fold"]: d["seed_std"] for d in log_info(f"F3-{a}-S1")}
        for k in range(5):
            ite = np.load(RS / f"{a}_fold{k}.npz")["ite"]
            nr.append(dict(model=a, fold=k, seed_sd_repro=round(float(np.std(seeds[a][:, ite], 0).mean()), 2),
                           seed_sd_logged=logged.get(k)))
    if nr:
        pd.DataFrame(nr).to_csv(OUT / "nn_seed_sd_check.csv", index=False)

    # ---- person parameters of the full model (seed mean, cold start) with wb
    if "full" in seeds:
        parts = []
        for k in range(5):
            z = np.load(RS / f"full_fold{k}.npz")
            d = {key[4:]: z[key].mean(0) for key in z.files if key.startswith("par_")}
            df = pd.DataFrame(d)
            df.insert(0, "sid", w.meta.sid.to_numpy()[z["ite"]]); df.insert(1, "row", z["ite"]); df.insert(2, "fold", k)
            for s, wb in enumerate(z["wb"]):
                df[f"wb_seed{s}"] = wb
            parts.append(df)
        pd.concat(parts).sort_values("row").to_csv(PRED / "full__S1_params.csv", index=False)


if __name__ == "__main__":
    main()
