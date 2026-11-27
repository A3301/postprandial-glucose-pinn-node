"""Post hoc (plan dışı 20), 2026-11-27: prediction intervals in the external validations S3 (BIG IDEAs) and
S4 (ShanghaiT2DM), from the re-trained external models (repro/ext_reproduce.py). No retraining here.

Scores are absolute residuals per horizon. In S4 the horizon is measured from the anchor Libre reading exactly as in
src/run_s4.py (horizon_errors). Calibration sets for a window of external person p:

  lopo_ext   accepted method (as lopo_fold in S1): the other persons of the same external cohort / S4 population.
             The model is fixed and never saw any of them; exact split-conformal under person exchangeability
             within the cohort. Requires labelled data from the new cohort (local recalibration).
  inner_val  transported, published method: the CGMacros inner-validation persons of the external model (used for
             early stopping and, originally, configuration selection). No data from the new cohort.
  dev_oof    transported, honest in CGMacros: pooled out-of-fold S1 residuals of the same model type (all 45
             CGMacros persons, repro S1 predictions). Feature set differs from the external model (S3: sex only,
             no activity; S4: Libre sensor, no HR); approximate. No data from the new cohort.

Usage: python repro/ext_conformal.py [s3] [s4]
Outputs (results/reproduction/external/conformal/): coverage_summary_<s3|s4>.csv,
paired_interval_scores_<s3|s4>.csv;
results/preds/repro_ext/<s3|s4>_<model>_conformal.npz (half-widths per method/level, [N, 4] for 30/60/90/120 min).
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
from dataset import load  # noqa: E402
from exp import PRED, log  # noqa: E402
from s1_conformal_recal import boot_cov, cq  # noqa: E402

OUT = ROOT / "results/reproduction/external/conformal"
EXT = PRED / "repro_ext"
H = (30, 60, 90, 120)
ALPHAS = {80: 0.2, 95: 0.05}
S3_MODELS = ["full", "ctxmod", "neural_ode", "catboost", "xgb", "ridge_cgm", "lstm", "tcn", "transformer",
             "physio_pop", "arimax", "persist"]
S4_MODELS = ["full", "ctxmod", "neural_ode", "catboost", "xgb", "ridge_cgm", "lstm", "physio_pop", "persist"]
COMP = ["catboost", "ctxmod", "neural_ode", "xgb", "lstm", "physio_pop", "ridge_cgm"]
N_BOOT = 2000


def s1_residuals():
    """Pooled absolute OOF residuals of the S1 reproduction, per model, [N, 24] (dev_oof calibration)."""
    w = load("cgmacros")
    out = {}
    for m in set(S3_MODELS + S4_MODELS):
        f = PRED / f"{m}__S1.npz"
        if f.exists():
            P = np.load(f)["pred"].astype(float)
            out[m] = np.where(w.tgt_mask & ~np.isnan(P), np.abs(w.tgt_g - P), np.nan)
    return out


def residual_table(sc, model, wt, wtrain):
    """Test residuals [N, 4] and inner-validation residuals [n_val, 4] (None if the model has no inner split)."""
    if sc == "s3":
        P = np.load(PRED / f"{model}__S3.npz")["pred"].astype(float)
        cols = [h // 5 - 1 for h in H]
        R = np.where(wt.tgt_mask[:, cols] & ~np.isnan(P[:, cols]), np.abs(wt.tgt_g[:, cols] - P[:, cols]), np.nan)
    else:
        from run_s4 import horizon_errors
        P = np.load(PRED / "s4" / f"{model}.npz")["pred"].astype(float)
        R = np.full((len(wt), len(H)), np.nan)
        for j, h in enumerate(H):
            ok, p, y = horizon_errors(wt, P, h)
            R[ok, j] = np.abs(y[ok] - p[ok])
    z = np.load(EXT / f"{sc}_{model}.npz")
    Rv = None
    if "iva" in z.files:
        wv = wtrain.subset(z["iva"])
        Pv = z["val_seed"].mean(0).astype(float)
        if sc == "s3":
            cols = [h // 5 - 1 for h in H]
            Rv = np.where(wv.tgt_mask[:, cols], np.abs(wv.tgt_g[:, cols] - Pv[:, cols]), np.nan)
        else:
            from run_s4 import horizon_errors
            Rv = np.full((len(wv), len(H)), np.nan)
            for j, h in enumerate(H):
                ok, p, y = horizon_errors(wv, Pv, h)
                Rv[ok, j] = np.abs(y[ok] - p[ok])
    return R, Rv


def calibrate(R, Rv, Rdev, person, sel):
    """Half-widths [N, 4] per method and level for the windows in `sel` (one population)."""
    Q = {}
    rows = np.flatnonzero(sel)
    for lvl, a in ALPHAS.items():
        q = np.full(R.shape, np.nan)
        for p in np.unique(person[rows]):
            r_p = rows[person[rows] == p]
            cal = rows[person[rows] != p]
            for j in range(len(H)):
                q[r_p, j] = cq(R[cal, j], a)
        Q[f"q{lvl}_lopo_ext"] = q
        if Rv is not None:
            Q[f"q{lvl}_inner_val"] = np.where(sel[:, None], [cq(Rv[:, j], a) for j in range(len(H))], np.nan)
        if Rdev is not None:
            cols = [h // 5 - 1 for h in H]
            Q[f"q{lvl}_dev_oof"] = np.where(sel[:, None], [cq(Rdev[:, c], a) for c in cols], np.nan)
    return Q


def evaluate(sc, pop, model, R, Q, person, group, rng):
    rows = []
    for key, q in Q.items():
        lvl, meth = int(key[1:3]), key[4:]
        a = ALPHAS[lvl]
        for j, h in enumerate(H):
            ok = ~np.isnan(R[:, j]) & ~np.isnan(q[:, j])
            if not ok.any():
                continue
            r, hw = R[ok, j], q[ok, j]
            cov = r <= hw
            wink = 2 * hw + (2 / a) * np.maximum(r - hw, 0)
            pc = pd.Series(cov).groupby(person[ok]).mean() * 100
            lo, hi = boot_cov(cov, person[ok], rng)
            row = dict(scenario=sc, population=pop, model=model, method=meth, level=lvl, horizon=h,
                       n=int(ok.sum()), n_persons=len(pc), coverage=cov.mean() * 100, cov_lo=lo, cov_hi=hi,
                       person_cov_mean=pc.mean(), person_cov_min=pc.min(), person_cov_p10=pc.quantile(0.1),
                       persons_below=int((pc < lvl - 10).sum()), width_mean=float(np.mean(2 * hw)),
                       width_median=float(np.median(2 * hw)), winkler=float(np.mean(wink)))
            if group is not None:
                for g in sorted(set(group[ok])):
                    row[f"cov_{g}"] = cov[group[ok] == g].mean() * 100
            rows.append(row)
    return rows


def paired(sc, pop, R, Q, person, models, rng):
    """full - comparator: pooled Winkler score and width, lopo_ext, person bootstrap on common windows."""
    out = []
    for c in COMP:
        if c not in models:
            continue
        for lvl, a in ALPHAS.items():
            for j, h in enumerate(H):
                qr, qc = Q["full"][f"q{lvl}_lopo_ext"][:, j], Q[c][f"q{lvl}_lopo_ext"][:, j]
                rr, rc = R["full"][:, j], R[c][:, j]
                ok = ~np.isnan(qr) & ~np.isnan(qc) & ~np.isnan(rr) & ~np.isnan(rc)
                if not ok.any():
                    continue
                wr = 2 * qr[ok] + (2 / a) * np.maximum(rr[ok] - qr[ok], 0)
                wc = 2 * qc[ok] + (2 / a) * np.maximum(rc[ok] - qc[ok], 0)
                pu, inv = np.unique(person[ok], return_inverse=True)
                idx = rng.integers(0, len(pu), (N_BOOT, len(pu)))
                cnt = np.bincount(inv, None, len(pu))
                row = dict(scenario=sc, population=pop, ref="full", comparator=c, level=lvl, horizon=h,
                           n=int(ok.sum()), n_persons=len(pu))
                for name, d in (("winkler", wr - wc), ("width", 2 * (qr[ok] - qc[ok]))):
                    s = np.bincount(inv, d, len(pu))
                    b = s[idx].sum(1) / cnt[idx].sum(1)
                    row.update({f"d_{name}": float(d.mean()), f"d_{name}_lo": float(np.percentile(b, 2.5)),
                                f"d_{name}_hi": float(np.percentile(b, 97.5))})
                row.update(winkler_ref=float(wr.mean()), winkler_comp=float(wc.mean()))
                out.append(row)
    return out


def main():
    t0, c0 = time.time(), time.process_time()
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20261127)
    dev = s1_residuals()
    rows, prs = [], []
    from run_s4 import no_wearables, populations
    todo = sys.argv[1:] or ["s3", "s4"]
    for sc, models in (("s3", S3_MODELS), ("s4", S4_MODELS)):
        if sc not in todo:
            continue
        if sc == "s3":
            wt, wtrain = load("bigideas"), load("cgmacros")
            person, group = wt.meta.sid.to_numpy(), wt.meta.group.to_numpy()
            pops = {"S3": np.ones(len(wt), bool)}
        else:
            wt = load("shanghai", sensor="libre")
            wtrain = no_wearables(load("cgmacros", sensor="libre"))
            person, group = wt.meta.person.to_numpy().astype(str), None
            pops = populations(wt)
        models = [m for m in models if (EXT / f"{sc}_{m}.npz").exists()]
        Rs, Rvs = {}, {}
        for m in models:
            Rs[m], Rvs[m] = residual_table(sc, m, wt, wtrain)
        for pop, sel in pops.items():
            Qs = {}
            for m in models:
                Qs[m] = calibrate(Rs[m], Rvs[m], dev.get(m), person, sel)
                rows += evaluate(sc, pop, m, Rs[m], Qs[m], person, group, rng)
                if pop in ("S3", "S4"):
                    np.savez_compressed(EXT / f"{sc}_{m}_conformal.npz",
                                        **{k: v.astype(np.float32) for k, v in Qs[m].items()})
            if "full" in models:
                prs += paired(sc, pop, {m: np.where(sel[:, None], Rs[m], np.nan) for m in models}, Qs, person,
                              models, rng)
        print(f"{sc}: {len(models)} models ({time.time() - t0:.0f}s)", flush=True)
    S = pd.DataFrame(rows)
    D = pd.DataFrame(prs)
    tag = "_".join(todo)
    S.to_csv(OUT / f"coverage_summary_{tag}.csv", index=False, float_format="%.3f")
    D.to_csv(OUT / f"paired_interval_scores_{tag}.csv", index=False, float_format="%.3f")
    x = S[(S.horizon == 60) & (S.model == "full")]
    for (sc, pop), g in x.groupby(["scenario", "population"]):
        met = {f"{r.method}_cov{r.level}_60": round(r.coverage, 2) for r in g.itertuples()}
        met |= {f"{r.method}_width{r.level}_60": round(r.width_mean, 2) for r in g.itertuples()}
        log(f"R-conformal-full-{pop}", 5, "repro/ext_conformal.py",
            dict(scenario=sc, population=pop, methods=sorted(set(g.method)), plan="plan disi 20 (post hoc)"), "-",
            time.time() - t0, time.process_time() - c0, met, "external interval calibration from re-trained models")
    show = S[(S.horizon == 60) & S.model.isin(["full", "catboost", "neural_ode", "ctxmod"])]
    print(show[["population", "model", "method", "level", "n_persons", "coverage", "cov_lo", "cov_hi",
                "person_cov_min", "persons_below", "width_mean", "winkler"]]
          .to_string(index=False, float_format=lambda v: f"{v:.1f}"))
    d60 = D[(D.horizon == 60)]
    print(d60[["population", "comparator", "level", "d_winkler", "d_winkler_lo", "d_winkler_hi", "d_width",
               "d_width_lo", "d_width_hi"]].to_string(index=False, float_format=lambda v: f"{v:.1f}"))


if __name__ == "__main__":
    main()
