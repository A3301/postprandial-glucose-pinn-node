"""Reproduction driver (2026-11-27): S1 comparators with the configurations recorded in the published log.

Subcommands (all S1 only; BIG IDEAs is not loaded):
  tabular            persist, linear, ridge_cgm, xgb, catboost: refit of the recorded best per-fold config on all
                     training persons (src/baselines/run_tabular.py logic) -> results/preds/<model>__S1.npz
  neural ARCH FOLD   lstm / tcn / transformer: recorded config, seeds 0,1,2 (run_neural.train) ->
                     results/preds/repro_s1/<arch>_fold<k>.npz with per-seed test predictions and epochs
  arima              ARIMA and two-stage ARIMAX (run_arima.py S1 part) -> results/preds/arima__S1.npz, arimax__S1.npz
  physio             physiology-only population fit per fold and per-person refit (run_physio.py S1/S2 part)
"""
from __future__ import annotations

import ast
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "src/baselines"))
from dataset import Standardizer, inner_split, load, scenario_s1, tabular  # noqa: E402
from exp import PRED, log, save_preds, set_threads  # noqa: E402

OUT = PRED / "repro_s1"


def log_row(exp_id):
    with (ROOT / "experiments/log_published.csv").open(encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["experiment_id"] == exp_id]
    if len(rows) != 1:
        raise SystemExit(f"expected one row {exp_id}, found {len(rows)}")
    return rows[0]


def rmse60(P, w):
    i = 11
    ok = w.tgt_mask[:, i] & ~np.isnan(P[:, i])
    return float(np.sqrt(np.mean((P[ok, i] - w.tgt_g[ok, i]) ** 2)))


def cmd_tabular():
    import run_tabular as rt
    n_thr = set_threads()
    w = load("cgmacros")
    kinds = {"ridge_cgm": ("ridge", dict(cgm_only=True)), "xgb": ("xgb", {}), "catboost": ("cat", {})}
    for model in ("persist", "linear", "ridge_cgm", "xgb", "catboost"):
        t0, c0 = time.time(), time.process_time()
        P = np.full_like(w.tgt_g, np.nan)
        cfgs = None
        if model in kinds:
            notes = log_row(f"F3-{model}-S1")["notes"]
            cfgs = [c for _, c in ast.literal_eval(notes.split(":", 1)[1].strip())]
        for k in range(5):
            itr, ite = scenario_s1(w, k)
            wtr, wte = w.subset(itr), w.subset(ite)
            if model == "persist":
                P[ite] = rt.persistence(wte)
            elif model == "linear":
                P[ite] = rt.linear_extrap(wte)
            else:
                kind, kw = kinds[model]
                Xall = tabular(wtr, **kw)
                g0 = wtr.hist_g[:, -1:]
                Yfill = rt.fill_targets(np.nan_to_num(wtr.tgt_g - g0), wtr.tgt_mask)
                st = Standardizer().fit(Xall)
                Pd = rt.fit_predict(kind, cfgs[k], st.transform(Xall), Yfill, st.transform(tabular(wte, **kw)), n_thr)
                P[ite] = np.clip(Pd + wte.hist_g[:, -1:], *rt.CLIP)
        save_preds(model, "S1", P, dict(repro=True, cfgs=cfgs, threads=n_thr))
        r = rmse60(P, w)
        log(f"R-{model}-S1", 3, "repro/s1_baselines.py tabular", dict(model=model, fixed_cfg_from="log_published"),
            0, time.time() - t0, time.process_time() - c0, dict(rmse60=round(r, 2)), "reproduction, no re-tuning")
        print(f"{model:10s} S1 RMSE60={r:.2f} ({time.time() - t0:.0f}s)", flush=True)


def cmd_neural(arch, k):
    import torch
    import run_neural as rn
    n_thr = set_threads()
    info = ast.literal_eval(log_row(f"F3-{arch}-S1")["notes"])
    rec = [d for d in info if d["fold"] == k][0]
    w = load("cgmacros")
    t0, c0 = time.time(), time.process_time()
    itr, ite = scenario_s1(w, k)
    wtr, wte = w.subset(itr), w.subset(ite)
    sids = wtr.meta.sid.to_numpy()
    tr_s, va_s = inner_split(sorted(set(sids)), seed=0)
    wi, wv = wtr.subset(np.flatnonzero(np.isin(sids, tr_s))), wtr.subset(np.flatnonzero(np.isin(sids, va_s)))
    prep = rn.Prep().fit(wi, True, ("Age", "BMI", "sex_m"))
    tr, va, te = prep.transform(wi), prep.transform(wv), prep.transform(wte)
    preds, vpreds, eps = [], [], []
    for s in rn.SEEDS:
        model, vl, ep = rn.train(arch, rec["cfg"], tr, va, seed=s)
        preds.append(rn.predict(model, te, prep, wte)); vpreds.append(rn.predict(model, va, prep, wv)); eps.append(ep)
    OUT.mkdir(parents=True, exist_ok=True)
    iva = np.asarray(itr)[np.flatnonzero(np.isin(sids, va_s))]
    np.savez_compressed(OUT / f"{arch}_fold{k}.npz", ite=np.asarray(ite), iva=iva,
                        pred_seed=np.stack(preds).astype(np.float32), val_seed=np.stack(vpreds).astype(np.float32),
                        epochs=np.array(eps),
                        meta=json.dumps(dict(arch=arch, fold=k, cfg=rec["cfg"], epochs_published=rec["epochs"],
                                             threads=n_thr, torch=torch.__version__,
                                             wall_s=round(time.time() - t0, 1), cpu_s=round(time.process_time() - c0, 1))))
    ens = np.mean(preds, 0)
    i = 11
    ok = wte.tgt_mask[:, i]
    print(f"{arch} fold {k}: epochs {eps} (published {rec['epochs']}) fold RMSE60 "
          f"{np.sqrt(np.mean((ens[ok, i] - wte.tgt_g[ok, i]) ** 2)):.2f} ({time.time() - t0:.0f}s)", flush=True)


def cmd_arima():
    import run_arima as ra
    w = load("cgmacros")
    t0, c0 = time.time(), time.process_time()
    Pa = ra.arima_all(w)
    Px = np.full_like(Pa, np.nan)
    for k in range(5):
        itr, ite = scenario_s1(w, k)
        B = ra.fit_correction(w.subset(itr), Pa[itr])
        Px[ite] = np.clip(Pa[ite] + ra.exog(w.subset(ite)) @ B, *ra.CLIP)
    for name, P in (("arima", Pa), ("arimax", Px)):
        save_preds(name, "S1", P, dict(repro=True))
        r = rmse60(P, w)
        log(f"R-{name}-S1", 3, "repro/s1_baselines.py arima", dict(orders=ra.ORDERS), "", time.time() - t0,
            time.process_time() - c0, dict(rmse60=round(r, 2)), "reproduction")
        print(f"{name} S1 RMSE60={r:.2f}", flush=True)


def cmd_physio():
    import torch
    import run_physio as rp
    set_threads()
    w = load("cgmacros")
    d = rp.tensors(w, "cgmacros")
    t0, c0 = time.time(), time.process_time()
    P1 = np.full_like(w.tgt_g, np.nan); P2 = np.full_like(w.tgt_g, np.nan)
    fit_info = []
    for k in range(5):
        itr, ite = scenario_s1(w, k)
        model, tr_rmse = rp.fit_pop(rp.sub(d, itr))
        P1[ite] = rp.predict(model, rp.sub(d, ite))
        rp.personalise(model, w, d, ite, P2)
        fit_info.append(dict(fold=k, train_rmse=round(tr_rmse, 2),
                             params={kk: round(float(rp.squash(kk, model.raw[kk])), 6) for kk in rp.PARAMS},
                             wb=round(float(torch.sigmoid(model.wb)), 3)))
        print(f"physio fold {k}: train RMSE {tr_rmse:.2f}", flush=True)
    save_preds("physio_pop", "S1", P1, dict(fit=fit_info, repro=True))
    save_preds("physio_pers", "S2", P2, dict(repro=True))
    r = rmse60(P1, w)
    log("R-physio-S1", 3, "repro/s1_baselines.py physio", {}, 0, time.time() - t0, time.process_time() - c0,
        dict(rmse60=round(r, 2)), str(fit_info)[:1500])
    print(f"physio_pop S1 RMSE60={r:.2f}", flush=True)


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "tabular":
        cmd_tabular()
    elif cmd == "neural":
        cmd_neural(sys.argv[2], int(sys.argv[3]))
    elif cmd == "arima":
        cmd_arima()
    elif cmd == "physio":
        cmd_physio()
    else:
        raise SystemExit(__doc__)
