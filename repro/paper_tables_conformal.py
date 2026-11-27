"""Tables of Online Resource 1 (deviation 20), 2026-11-27: collects the numbers for the article from the saved
outputs of repro/s1_conformal_recal.py, s1_conformal_compare.py, ext_conformal.py, conformal_adaptive.py and the
re-run predictions. Nothing is re-estimated here except the Parkes type 2 zones in S4 and the S3/S4 hybrid seed
spread, which are computed from saved predictions.

Output: results/reproduction/tables/*.csv and key_numbers.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from dataset import load  # noqa: E402
from exp import PRED  # noqa: E402

OUT = ROOT / "results/reproduction/tables"
R1 = ROOT / "results/reproduction/s1"
RE = ROOT / "results/reproduction/external"
LAB = {"full": "Proposed", "neural_ode": "Physics-free neural ODE", "ctxmod": "Context-modulated NODE",
       "catboost": "CatBoost", "xgb": "XGBoost", "lstm": "LSTM", "tcn": "TCN", "transformer": "Transformer",
       "physio_pop": "Physiology only", "ridge_cgm": "Ridge (CGM only)", "persist": "Persistence",
       "linear": "Linear extrapolation", "arima": "ARIMA", "arimax": "ARIMAX",
       "no_physloss": "w/o physics losses", "no_corr": "w/o neural correction", "no_hyper": "w/o hypernetwork",
       "no_static": "w/o static features", "no_activity": "w/o HR/activity", "hba1c": "HbA1c-input sensitivity analysis"}
K = {}


def table_s4():
    """S1, cold start, all windows: original (inner-validation) vs independent (lopo_fold) calibration."""
    w = load("cgmacros")
    sid = w.meta.sid.to_numpy()
    rows = []
    spec = [("full", h) for h in (30, 60, 90, 120)]
    spec += [(m, 60) for m in ("neural_ode", "ctxmod", "catboost", "xgb", "lstm", "physio_pop", "no_physloss",
                               "no_corr", "no_hyper", "no_static", "no_activity", "hba1c")]
    cs = pd.read_csv(R1 / "conformal/coverage_summary.csv")
    for lvl, a in ((80, 0.2), (95, 0.05)):
        for m, h in spec:
            P = np.load(PRED / f"{m}__S1.npz")["pred"].astype(float)
            Q = np.load(PRED / f"{m}__S1_conformal_recal.npz")
            i = h // 5 - 1
            row = dict(model=LAB[m], key=m, level=lvl, horizon=h)
            for meth in ("inner_val", "lopo_fold"):
                k = f"q{lvl}_{meth}"
                if k not in Q.files:
                    continue
                q = Q[k][:, i]
                ok = w.tgt_mask[:, i] & ~np.isnan(P[:, i]) & ~np.isnan(q)
                r = np.abs(w.tgt_g[ok, i] - P[ok, i])
                cov = r <= q[ok]
                pc = pd.Series(cov).groupby(sid[ok]).mean() * 100
                tag = "orig" if meth == "inner_val" else "ind"
                row.update({"n": int(ok.sum()), f"cov_{tag}": cov.mean() * 100, f"width_{tag}": float(np.mean(2 * q[ok])),
                            f"pmin_{tag}": pc.min(), f"pmed_{tag}": pc.median(),
                            f"score_{tag}": float(np.mean(2 * q[ok] + (2 / a) * np.maximum(r - q[ok], 0)))})
            c = cs[(cs.model == m) & (cs.method == "lopo_fold") & (cs.level == lvl) & (cs.horizon == h)].iloc[0]
            row.update(cov_ind_lo=c.cov_lo, cov_ind_hi=c.cov_hi, below_ind=int(c.persons_below))
            rows.append(row)
    T = pd.DataFrame(rows)
    T.to_csv(OUT / "table_S4_intervals_S1.csv", index=False, float_format="%.3f")
    f = T[(T.key == "full") & (T.horizon == 60)].set_index("level")
    K["S1_full_60"] = {str(l): {k: round(float(v), 2) for k, v in f.loc[l].items() if isinstance(v, (int, float, np.floating, np.integer))}
                       for l in f.index}


def table_s4a():
    S = pd.read_csv(RE / "adaptive/summary.csv")
    D = pd.read_csv(RE / "adaptive/paired.csv")
    rows = []
    names = {"s1": "S1 CGMacros", "s3": "S3 BIG IDEAs", "s4": "S4 ShanghaiT2DM, primary", "s4all": "S4 ShanghaiT2DM, all windows"}
    for sc in ("s1", "s3", "s4", "s4all"):
        for m in ("full", "catboost"):
            for lvl in (80, 95):
                a = S[(S.scenario == sc) & (S.model == m) & (S.level == lvl) & (S.horizon == 60)].set_index("method")
                d = D[(D.scenario == sc) & (D.a == f"{m}:input_person_K20") & (D.b == f"{m}:const") & (D.level == lvl)
                      & (D.horizon == 60)].iloc[0]
                c0, c1 = a.loc["const"], a.loc["input_person_K20"]
                rows.append(dict(cohort=names[sc], model=LAB[m], level=lvl, n=int(c0.n), persons=int(c0.n_persons),
                                 persons5=int(c0.persons5), cov_fixed=c0.coverage, cov_pers=c1.coverage,
                                 width_fixed=c0.width_mean, width_pers=c1.width_mean, score_fixed=c0.winkler,
                                 score_pers=c1.winkler, d=d.d, d_lo=d.d_lo, d_hi=d.d_hi,
                                 below_fixed=int(c0.persons5_below), below_pers=int(c1.persons5_below)))
    T = pd.DataFrame(rows)
    T.to_csv(OUT / "table_S4a_personalised.csv", index=False, float_format="%.3f")
    # sensitivity to the shrinkage constant K (proposed model, 60 min)
    sens = S[(S.model == "full") & (S.horizon == 60) & S.method.str.startswith("input_person")]
    sens.pivot_table(index=["scenario", "method"], columns="level", values="winkler").to_csv(
        OUT / "table_S4a_K_sensitivity.csv", float_format="%.2f")
    C = pd.read_csv(RE / "adaptive/conditional.csv")
    c = C[(C.scenario == "s1") & (C.model == "full") & (C.level == 80) & C.method.isin(["const", "input_person_K20"])]
    c.to_csv(OUT / "table_S4a_conditional_S1.csv", index=False, float_format="%.2f")


def table_s4b():
    rows = []
    for sc in ("s3", "s4"):
        S = pd.read_csv(RE / f"conformal/coverage_summary_{sc}.csv")
        for pop in sorted(S.population.unique(), key=["S3", "S4", "S4-ins", "S4-all"].index):
            for m in ("full", "catboost"):
                for lvl in (80, 95):
                    a = S[(S.population == pop) & (S.model == m) & (S.level == lvl) & (S.horizon == 60)].set_index("method")
                    row = dict(population=pop, model=LAB[m], level=lvl, n=int(a.loc["lopo_ext", "n"]),
                               persons=int(a.loc["lopo_ext", "n_persons"]))
                    for meth in ("lopo_ext", "inner_val", "dev_oof"):
                        row.update({f"cov_{meth}": a.loc[meth, "coverage"], f"lo_{meth}": a.loc[meth, "cov_lo"],
                                    f"hi_{meth}": a.loc[meth, "cov_hi"], f"width_{meth}": a.loc[meth, "width_mean"]})
                    rows.append(row)
    pd.DataFrame(rows).to_csv(OUT / "table_S4b_external.csv", index=False, float_format="%.3f")


def table_s4c():
    """Interval score at 60 min under identical independent calibration, all cohorts, and proposed - comparator."""
    s1 = pd.read_csv(R1 / "conformal/coverage_summary.csv")
    s1 = s1[(s1.method == "lopo_fold") & (s1.horizon == 60)].assign(population="S1")
    p1 = pd.read_csv(R1 / "conformal/paired_interval_scores.csv")
    p1 = p1[(p1.method == "lopo_fold") & (p1.horizon == 60)].assign(population="S1")
    ext, pex = [], []
    for sc in ("s3", "s4"):
        e = pd.read_csv(RE / f"conformal/coverage_summary_{sc}.csv")
        ext.append(e[(e.method == "lopo_ext") & (e.horizon == 60)])
        p = pd.read_csv(RE / f"conformal/paired_interval_scores_{sc}.csv")
        pex.append(p[p.horizon == 60])
    S = pd.concat([s1, *ext])
    P = pd.concat([p1.rename(columns={"d_winkler_lo": "d_winkler_lo"}), *pex])
    models = ["full", "neural_ode", "ctxmod", "catboost", "xgb", "lstm", "physio_pop"]
    rows = []
    for m in models:
        for lvl in (80, 95):
            row = dict(model=LAB[m], level=lvl)
            for pop in ("S1", "S3", "S4", "S4-all"):
                x = S[(S.population == pop) & (S.model == m) & (S.level == lvl)]
                row[f"score_{pop}"] = float(x.winkler.iloc[0]) if len(x) else np.nan
                y = P[(P.population == pop) & (P.comparator == m) & (P.level == lvl)]
                if len(y):
                    row.update({f"d_{pop}": float(y.d_winkler.iloc[0]), f"lo_{pop}": float(y.d_winkler_lo.iloc[0]),
                                f"hi_{pop}": float(y.d_winkler_hi.iloc[0])})
            rows.append(row)
    pd.DataFrame(rows).to_csv(OUT / "table_S4c_interval_scores.csv", index=False, float_format="%.3f")


def table_s13():
    """Re-run vs published RMSE at 60 min, S1, S3, S4 (primary), and hybrid seed spread."""
    c1 = pd.read_csv(R1 / "compare_horizons.csv")
    c1 = c1[c1.horizon == 60].set_index("model")
    a3 = pd.read_csv(ROOT / "results/phase5/s3_external.csv")
    b3 = pd.read_csv(ROOT / "results/published/phase5/s3_external.csv")
    m3 = a3.merge(b3, on=["model", "horizon"], suffixes=("", "_pub"))
    m3 = m3[(m3.horizon == 60) & m3.model.str.endswith("(S3)")]
    m3.index = m3.model.str.replace(" (S3)", "", regex=False)
    c4 = pd.read_csv(ROOT / "results/s4/compare_published.csv")
    c4 = c4[(c4.horizon == 60) & (c4.population == "S4")].set_index("model")
    rows = []
    for m in ["full", "neural_ode", "ctxmod", "catboost", "xgb", "lstm", "tcn", "transformer", "physio_pop",
              "ridge_cgm", "arimax", "arima", "persist", "linear", "no_physloss", "no_corr", "no_hyper", "no_static",
              "no_activity", "hba1c"]:
        row = dict(model=LAB[m], key=m)
        if m in c1.index and not np.isnan(c1.loc[m, "rmse_pub"]):
            row.update(s1_pub=c1.loc[m, "rmse_pub"], s1_rerun=c1.loc[m, "rmse"])
        if m in m3.index:
            row.update(s3_pub=m3.loc[m, "rmse_pub"], s3_rerun=m3.loc[m, "rmse"])
        if m in c4.index:
            row.update(s4_pub=c4.loc[m, "rmse_pub"], s4_rerun=c4.loc[m, "rmse"])
        rows.append(row)
    T = pd.DataFrame(rows)
    T.to_csv(OUT / "table_S17_reproduction.csv", index=False, float_format="%.3f")
    # hybrid seed spread: S1 from the S1 re-run; S3/S4 from the external re-run
    sv = pd.read_csv(R1 / "hybrid_seed_variance.csv")
    sv = sv[sv.fold == "pooled"].assign(scenario="S1")
    out = [sv[["scenario", "model", "seed_sd", "rmse60_seed0", "rmse60_seed1", "rmse60_seed2"]]]
    wb = load("bigideas")
    ws = load("shanghai", sensor="libre")
    from run_s4 import horizon_errors, populations
    prim = populations(ws)["S4"]
    for sc, ww in (("S3", wb), ("S4", ws)):
        for m in ("full", "ctxmod", "neural_ode", "lstm", "tcn", "transformer"):
            f = PRED / "repro_ext" / f"{sc.lower()}_{m}.npz"
            if not f.exists():
                continue
            Ps = np.load(f)["pred_seed"].astype(float)
            if Ps.shape[0] < 2:
                continue
            r = dict(scenario=sc, model=m)
            if sc == "S3":
                r["seed_sd"] = float(np.nanmean(np.std(Ps, 0)))
                ok = ww.tgt_mask[:, 11]
                for s in range(Ps.shape[0]):
                    r[f"rmse60_seed{s}"] = float(np.sqrt(np.mean((Ps[s][ok, 11] - ww.tgt_g[ok, 11]) ** 2)))
            else:
                r["seed_sd"] = float(np.nanmean(np.std(Ps[:, prim], 0)))
                for s in range(Ps.shape[0]):
                    ok, p, y = horizon_errors(ww, Ps[s], 60)
                    ok &= prim
                    r[f"rmse60_seed{s}"] = float(np.sqrt(np.mean((p[ok] - y[ok]) ** 2)))
            out.append(pd.DataFrame([r]))
    pd.concat(out).to_csv(OUT / "table_S18_seed_spread.csv", index=False, float_format="%.3f")


def table_s14():
    """Parkes error grid, type 2, 60 min: S1 (from the S1 re-run) and S4 primary population (computed here)."""
    from methcomp import glucose as ega
    g1 = pd.read_csv(R1 / "error_grids.csv")
    g1 = g1[g1.horizon.astype(str) == "60"].assign(population="S1")
    ws = load("shanghai", sensor="libre")
    from run_s4 import horizon_errors, populations
    prim = populations(ws)["S4"]
    rows = []
    for m in ("full", "neural_ode", "ctxmod", "catboost", "xgb", "lstm", "ridge_cgm", "physio_pop", "persist", "linear"):
        f = PRED / "s4" / f"{m}.npz"
        if not f.exists():
            continue
        ok, p, y = horizon_errors(ws, np.load(f)["pred"].astype(float), 60)
        ok &= prim & ~np.isnan(p)
        row = dict(model=m, horizon=60, n=int(ok.sum()), population="S4")
        for name, typ in (("parkes1", 1), ("parkes2", 2)):
            z = pd.Series(ega.parkeszones(typ, list(y[ok].astype(float)), list(np.clip(p[ok], 0, None).astype(float)),
                                          "mgdl")).value_counts(normalize=True) * 100
            for zz in "ABCDE":
                row[f"{name}_{zz}"] = round(float(z.get(zz, 0.0)), 2)
            row[f"{name}_AB"] = round(float(z.get("A", 0.0) + z.get("B", 0.0)), 2)
        rows.append(row)
    cols = ["population", "model", "n"] + [f"parkes{t}_{z}" for t in (1, 2) for z in ("A", "B", "C", "D", "E", "AB")]
    T = pd.concat([g1[[c for c in cols if c in g1.columns]], pd.DataFrame(rows)[cols]])
    T = T[T.model.isin(["full", "neural_ode", "ctxmod", "catboost", "xgb", "lstm", "ridge_cgm", "physio_pop",
                        "persist", "linear", "tcn", "transformer", "arimax"])]
    T.assign(label=T.model.map(LAB)).to_csv(OUT / "table_S19_parkes.csv", index=False, float_format="%.2f")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    table_s4(); table_s4a(); table_s4b(); table_s4c(); table_s13(); table_s14()
    (OUT / "key_numbers.json").write_text(json.dumps(K, indent=1, default=float), encoding="utf-8")
    for f in sorted(OUT.glob("*.csv")):
        print(f.name, len(pd.read_csv(f)))
