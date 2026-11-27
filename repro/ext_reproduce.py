"""Reproduction driver (2026-11-27): external validations S3 (train all CGMacros -> BIG IDEAs) and S4 (train all
CGMacros Libre windows -> ShanghaiT2DM) with the configurations recorded in the published experiment log
(experiments/log_published.csv; no re-tuning). Training code is the unmodified src/ code; this driver only
replaces the configuration search by the recorded configuration and keeps what the original run did not save:
per-seed test predictions and the inner-validation predictions (the persons used for early stopping), which the
published interval method calibrates on.

  python repro/ext_reproduce.py s3 hybrid VARIANT | s3 neural ARCH | s3 tabular | s3 physio | s3 arima
  python repro/ext_reproduce.py s4 hybrid VARIANT | s4 lstm | s4 tabular | s4 physio

Outputs
  S3: results/preds/<model>__S3.npz (original format, read by src/evaluate.py --parts s3)
  S4: results/preds/s4/<model>.npz (original format, read by src/run_s4.py --eval)
  both: results/preds/repro_ext/<s3|s4>_<model>.npz with pred_seed [S, n_test, 24] and, where the model has an
        inner validation split, iva (row indices into the training window set) and val_seed [S, n_val, 24].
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
from dataset import Standardizer, inner_split, load, tabular  # noqa: E402
from exp import PRED, log, save_preds, set_threads  # noqa: E402

OUT = PRED / "repro_ext"
S3_STATIC = ("sex_m",)
S3_KW = dict(use_activity=False, static_cols=S3_STATIC)
KINDS = {"ridge_cgm": ("ridge", dict(cgm_only=True)), "xgb": ("xgb", {}), "catboost": ("cat", {})}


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


def s4_rmse60(ws, P):
    from run_s4 import horizon_errors
    ok, p, y = horizon_errors(ws, P, 60)
    return float(np.sqrt(np.mean((p[ok] - y[ok]) ** 2)))


def save_ext(sc, model, pred_seed, meta, iva=None, val_seed=None):
    OUT.mkdir(parents=True, exist_ok=True)
    extra = {} if iva is None else dict(iva=np.asarray(iva), val_seed=np.asarray(val_seed, np.float32))
    np.savez_compressed(OUT / f"{sc}_{model}.npz", pred_seed=np.asarray(pred_seed, np.float32), **extra,
                        meta=json.dumps(meta, default=str))


def save_s4(model, P, ws, info):
    from run_s4 import OUTP
    OUTP.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUTP / f"{model}.npz", pred=P, sid=ws.meta.sid.to_numpy().astype(str),
                        meal_idx=ws.meta.meal_idx.to_numpy(), extra=json.dumps(info, default=str))


def inner_rows(w, seed=0):
    sids = w.meta.sid.to_numpy()
    tr_s, va_s = inner_split(sorted(set(sids)), seed=seed)
    return np.flatnonzero(np.isin(sids, tr_s)), np.flatnonzero(np.isin(sids, va_s))


def data(sc):
    if sc == "s3":
        return load("cgmacros"), load("bigideas")
    from run_s4 import no_wearables
    return no_wearables(load("cgmacros", sensor="libre")), no_wearables(load("shanghai", sensor="libre"))


# ----------------------------------------------------------------------------- hybrids
def hybrid(sc, v):
    import torch
    from model_hybrid import predict
    from run_hybrid import fit_one
    n_thr = set_threads()
    t0, c0 = time.time(), time.process_time()
    w, wt = data(sc)
    if sc == "s3":
        exp_id = f"F4-{v}-S3"
        cfg = json.loads(log_row(exp_id)["notes"])
        static, k, use_hr, ds_t = (S3_STATIC if v != "no_static" else ()), 9, v != "no_activity", "bigideas"
    else:
        from run_s4 import K_SEED, STATIC
        exp_id = f"S4-{v}"
        cfg = json.loads(log_row(exp_id)["notes"])["cfg"]
        static, k, use_hr, ds_t = STATIC, K_SEED, False, "shanghai"
    models, B, best, _ = fit_one(w, "cgmacros", v, static, False, 0, k, 40, 6, fixed_cfg=cfg, seeds=(0, 1, 2),
                                 use_hr=use_hr)
    Tt = B(wt, ds_t)
    ps = np.stack([predict(m, Tt, cold=True) for m in models])
    _, iva = inner_rows(w)
    Tv = B(w.subset(iva), "cgmacros")
    vs = np.stack([predict(m, Tv, cold=True) for m in models])
    meta = dict(sc=sc, model=v, cfg=cfg, threads=n_thr, torch=torch.__version__, val_rmse_mean=round(best[0], 2),
                wall_s=round(time.time() - t0, 1), cpu_s=round(time.process_time() - c0, 1))
    save_ext(sc, v, ps, meta, iva, vs)
    finish(sc, v, ps.mean(0), w, wt, meta, t0, c0, exp_id)


# ----------------------------------------------------------------------------- neural baselines
def neural(sc, arch):
    import torch
    import run_neural as rn
    n_thr = set_threads()
    t0, c0 = time.time(), time.process_time()
    w, wt = data(sc)
    if sc == "s3":
        exp_id = f"F3-{arch}-S3"
        rec = ast.literal_eval(log_row(exp_id)["notes"])[0]
        static = S3_STATIC
    else:
        from run_s4 import STATIC
        exp_id = f"S4-{arch}"
        rec = json.loads(log_row(exp_id)["notes"])
        static = STATIC
    itr, iva = inner_rows(w)
    wi, wv = w.subset(itr), w.subset(iva)
    prep = rn.Prep().fit(wi, False, static)
    tr, va, te = prep.transform(wi), prep.transform(wv), prep.transform(wt)
    preds, vpreds, eps = [], [], []
    for s in rn.SEEDS:
        model, _, ep = rn.train(arch, rec["cfg"], tr, va, seed=s)
        preds.append(rn.predict(model, te, prep, wt)); vpreds.append(rn.predict(model, va, prep, wv)); eps.append(ep)
    meta = dict(sc=sc, model=arch, cfg=rec["cfg"], epochs=eps, epochs_published=rec["epochs"], threads=n_thr,
                torch=torch.__version__, wall_s=round(time.time() - t0, 1), cpu_s=round(time.process_time() - c0, 1))
    save_ext(sc, arch, np.stack(preds), meta, iva, np.stack(vpreds))
    finish(sc, arch, np.mean(preds, 0), w, wt, meta, t0, c0, exp_id)


# ----------------------------------------------------------------------------- tabular baselines
def tabular_all(sc):
    import run_tabular as rt
    n_thr = set_threads()
    w, wt = data(sc)
    if sc == "s4":
        import run_s4 as rs4
    for model in ("persist", "linear", "ridge_cgm", "xgb", "catboost"):
        t0, c0 = time.time(), time.process_time()
        exp_id = f"F3-{model}-S3" if sc == "s3" else f"S4-{model}"
        meta = dict(sc=sc, model=model, threads=n_thr)
        if model == "persist":
            P = rt.persistence(wt) if sc == "s3" else np.repeat(wt.hist_g[:, -1:], 24, axis=1)
            save_ext(sc, model, P[None], meta)
        elif model == "linear":
            P = rt.linear_extrap(wt)
            save_ext(sc, model, P[None], meta)
        else:
            kind, kw = KINDS[model]
            if sc == "s3":
                notes = log_row(exp_id)["notes"]
                cfg = ast.literal_eval(notes.split(" ", 3)[3])
                fkw = {**kw, **S3_KW} if model != "ridge_cgm" else kw
                feats = lambda ww: tabular(ww, **fkw)  # noqa: E731
            else:
                cfg = json.loads(log_row(exp_id)["notes"])["cfg"]
                feats = lambda ww: rs4.tab_features(ww, model == "ridge_cgm")  # noqa: E731
            Xall = feats(w)
            g0 = w.hist_g[:, -1:]
            Yfill = rt.fill_targets(np.nan_to_num(w.tgt_g - g0), w.tgt_mask)
            itr, iva = inner_rows(w, seed=rt.SEED)
            btr, bva = np.isin(np.arange(len(w)), itr), np.isin(np.arange(len(w)), iva)   # boolean, as run_learner
            st = Standardizer().fit(Xall[btr])          # selected configuration on the inner split (as in tuning)
            Pv = np.clip(rt.fit_predict(kind, cfg, st.transform(Xall[btr]), Yfill[btr], st.transform(Xall[bva]),
                                        n_thr) + g0[bva], *rt.CLIP)
            meta.update(cfg=cfg, val_rmse=round(rt.masked_rmse(w.tgt_g[iva], Pv, w.tgt_mask[iva]), 2))
            st = Standardizer().fit(Xall)                # final refit on all training persons (as published)
            P = np.clip(rt.fit_predict(kind, cfg, st.transform(Xall), Yfill, st.transform(feats(wt)), n_thr)
                        + wt.hist_g[:, -1:], *rt.CLIP)
            save_ext(sc, model, P[None], meta, iva, Pv[None])
        meta.update(wall_s=round(time.time() - t0, 1))
        finish(sc, model, P, w, wt, meta, t0, c0, exp_id)


# ----------------------------------------------------------------------------- physiology-only, ARIMA
def physio(sc):
    import run_physio as rp
    set_threads()
    t0, c0 = time.time(), time.process_time()
    w, wt = data(sc)
    model, tr_rmse = rp.fit_pop(rp.tensors(w, "cgmacros"))
    P = rp.predict(model, rp.tensors(wt, "bigideas" if sc == "s3" else "shanghai"))
    meta = dict(sc=sc, model="physio_pop", train_rmse=round(tr_rmse, 2))
    save_ext(sc, "physio_pop", P[None], meta)
    finish(sc, "physio_pop", P, w, wt, meta, t0, c0, "F3-physio" if sc == "s3" else "S4-physio_pop")


def arima_s3():
    import run_arima as ra
    t0, c0 = time.time(), time.process_time()
    w, wb = data("s3")
    Pa = np.load(PRED / "arima__S1.npz")["pred"]        # arima_all(CGMacros), reproduced bit-exactly in S1
    Pab = ra.arima_all(wb)
    Pxb = np.clip(Pab + ra.exog(wb) @ ra.fit_correction(w, Pa), *ra.CLIP)
    for name, P in (("arima", Pab), ("arimax", Pxb)):
        save_ext("s3", name, P[None], dict(sc="s3", model=name))
        finish("s3", name, P, w, wb, dict(model=name), t0, c0, f"F3-{name}-S3")


def finish(sc, model, P, w, wt, meta, t0, c0, exp_id):
    if sc == "s3":
        save_preds(model, "S3", P, dict(repro=True, **{k: v for k, v in meta.items() if k != "model"}))
        r = rmse60(P, wt)
        pub = json.loads(log_row(exp_id)["metrics"].replace("'", '"'))
        pub = pub.get("rmse60", pub.get("S3"))
        key = "rmse60"
    else:
        save_s4(model, P, wt, meta)
        r = s4_rmse60(wt, P)
        pub = json.loads(log_row(exp_id)["metrics"])["rmse60_all_windows"]
        key = "rmse60_all_windows"
    log(f"R-{model}-{sc.upper()}", 3 if model not in ("full", "ctxmod", "neural_ode") else 4,
        f"repro/ext_reproduce.py {sc}", dict(model=model, fixed_cfg_from="log_published"),
        "0,1,2" if model in ("full", "ctxmod", "neural_ode", "lstm", "tcn", "transformer") else "0",
        time.time() - t0, time.process_time() - c0, {key: round(r, 2), f"{key}_published": pub},
        "reproduction, no re-tuning")
    print(f"{sc} {model}: {key} {r:.2f} (published {pub}) ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    sc, cmd = sys.argv[1], sys.argv[2]
    if cmd == "hybrid":
        hybrid(sc, sys.argv[3])
    elif cmd in ("neural", "lstm"):
        neural(sc, sys.argv[3] if cmd == "neural" else "lstm")
    elif cmd == "tabular":
        tabular_all(sc)
    elif cmd == "physio":
        physio(sc)
    elif cmd == "arima" and sc == "s3":
        arima_s3()
    else:
        raise SystemExit(__doc__)
