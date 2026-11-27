"""Reproduction driver (2026-11-27): S1 hybrid models with the per-fold configurations recorded in the
published experiment log (no re-tuning), saving everything the original run did not keep.

For one (variant, fold) it trains the recorded configuration with the requested seeds using the unmodified
src/run_hybrid.py:fit_one / src/model_hybrid.py code, and saves to results/preds/repro_s1/<name>_fold<k>.npz:
  ite            global row indices (eligible CGMacros windows) of the outer test persons
  pred_seed      [S, n_test, 24] cold-start test predictions per seed (clipped as in predict())
  iva            global row indices of the inner-validation persons
  val_seed       [S, n_val, 24] cold-start inner-validation predictions per seed
  val_rmse, epochs  per seed (val RMSE over all 24 points, as used for early stopping)
  s2_N{1,2,3}    ensemble predictions with N context days (rows with day >= 3 only, NaN elsewhere)
  par_<name>     [S, n_test] cold-start person parameters per seed (Gb is the effective blended value)
  wb             [S] sigmoid(w_b), the weight of the model basal value in the Gb blend
Model weights per seed: results/models/repro_s1/<name>_fold<k>_seed<s>.pt
Config source: experiments/log_published.csv, row F4-<cfg_from>-S1 (notes field).
"""
from __future__ import annotations

import argparse
import ast
import csv
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from dataset import inner_split, load, scenario_s1  # noqa: E402
from exp import set_threads  # noqa: E402
from model_hybrid import person_parameters, predict  # noqa: E402
from run_hybrid import fit_one  # noqa: E402

OUT = ROOT / "results/preds/repro_s1"
MOD = ROOT / "results/models/repro_s1"


def recorded_cfgs(cfg_from: str) -> dict[int, dict]:
    with (ROOT / "experiments/log_published.csv").open(encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["experiment_id"] == f"F4-{cfg_from}-S1"]
    if len(rows) != 1:
        raise SystemExit(f"expected one log row for F4-{cfg_from}-S1, found {len(rows)}")
    info = ast.literal_eval(rows[0]["notes"])
    return {d["fold"]: d["cfg"] for d in info}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", required=True)
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--seeds", nargs="*", type=int, default=[0, 1, 2])
    ap.add_argument("--cfg-from", default=None, help="variant whose recorded configs are used (default: own)")
    ap.add_argument("--max-epochs", type=int, default=40)
    ap.add_argument("--patience", type=int, default=6)
    ap.add_argument("--tag", default="", help="suffix for output names (diagnostic runs)")
    args = ap.parse_args()
    v, k = args.variant, args.fold
    cfg_from = args.cfg_from or v
    name = f"{v}{args.tag}"
    cfg = recorded_cfgs(cfg_from)[k]
    n_thr = set_threads()
    OUT.mkdir(parents=True, exist_ok=True); MOD.mkdir(parents=True, exist_ok=True)

    static = ("Age", "BMI", "sex_m")
    if v == "no_static":
        static = ()
    if v == "hba1c":
        static = ("Age", "BMI", "sex_m", "hba1c")
    use_act = v != "no_activity"

    t0, c0 = time.time(), time.process_time()
    w = load("cgmacros")
    itr, ite = scenario_s1(w, k)
    wtr, wte = w.subset(itr), w.subset(ite)
    models, B, best, res = fit_one(wtr, "cgmacros", v, static, use_act, 0, k, args.max_epochs, args.patience,
                                   fixed_cfg=cfg, seeds=tuple(args.seeds))
    # inner-validation rows (same split as fit_one)
    sids = wtr.meta.sid.to_numpy()
    _, va_s = inner_split(sorted(set(sids)), seed=0)
    iva_local = np.flatnonzero(np.isin(sids, va_s))
    wv = wtr.subset(iva_local)
    Tv, Tte = B(wv, "cgmacros"), B(wte, "cgmacros")
    out = dict(ite=np.asarray(ite), iva=np.asarray(itr)[iva_local])
    out["pred_seed"] = np.stack([predict(m, Tte, cold=True) for m in models]).astype(np.float32)
    out["val_seed"] = np.stack([predict(m, Tv, cold=True) for m in models]).astype(np.float32)
    vm = wv.tgt_mask
    out["val_rmse"] = np.array([np.sqrt(np.mean(((p - wv.tgt_g) ** 2)[vm])) for p in out["val_seed"]])
    ev_rows = wte.meta.day.to_numpy() >= 3
    for n in (1, 2, 3):
        Tn = B(wte, "cgmacros", n_days=n)
        p = np.mean([predict(m, Tn, cold=False) for m in models], 0)
        p[~ev_rows] = np.nan
        out[f"s2_N{n}"] = p.astype(np.float32)
    pars = [person_parameters(m, Tte, cold=True) for m in models]
    for key in pars[0]:
        out[f"par_{key}"] = np.stack([p[key] for p in pars]).astype(np.float32)
    out["wb"] = np.array([float(torch.sigmoid(m.wb)) for m in models])
    np.savez_compressed(OUT / f"{name}_fold{k}.npz", **out,
                        meta=json.dumps(dict(variant=v, fold=k, seeds=args.seeds, cfg=cfg, cfg_from=cfg_from,
                                             threads=n_thr, torch=torch.__version__,
                                             wall_s=round(time.time() - t0, 1),
                                             cpu_s=round(time.process_time() - c0, 1))))
    for s, m in zip(args.seeds, models):
        torch.save(m.state_dict(), MOD / f"{name}_fold{k}_seed{s}.pt")
    i = 11
    ens = out["pred_seed"].mean(0)
    ok = wte.tgt_mask[:, i]
    rm = float(np.sqrt(np.mean((ens[ok, i] - wte.tgt_g[ok, i]) ** 2)))
    print(f"{name} fold {k}: val_rmse/seed {np.round(out['val_rmse'], 2).tolist()} wb {np.round(out['wb'], 3).tolist()} "
          f"fold RMSE60 {rm:.2f} ({time.time() - t0:.0f}s, threads {n_thr})", flush=True)


if __name__ == "__main__":
    main()
