"""Phase 0 exploratory data analysis for CGMacros (main) and BIG IDEAs (external validation).

Outputs
  results/eda/*.csv          per-subject and summary tables
  results/eda/summary.json   headline numbers used in docs/faz_0_rapor.md
  figures/eda/*.png          figures
Reads only data/raw (CGMacros CSVs) and data/interim/bigideas (Parquet summaries).
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import psutil  # noqa: E402

SEED = 0
ROOT = Path(__file__).resolve().parents[1]
CG = ROOT / "data/raw/cgmacros_1.0.0/extracted/cgmacros-a-scientific-dataset-for-personalized-nutrition-and-diet-monitoring-1.0.0/CGMacros_dateshifted365/CGMacros"
BI_RAW = ROOT / "data/raw/big-ideas-glycemic-wearable_1.1.3/extracted/big-ideas-lab-glycemic-variability-and-wearable-device-data-1.1.3"
BI = ROOT / "data/interim/bigideas"
RES = ROOT / "results/eda"
FIG = ROOT / "figures/eda"
RES.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"figure.dpi": 120, "savefig.bbox": "tight", "font.size": 9})

MACROS = ["Calories", "Carbs", "Protein", "Fat", "Fiber"]


def ada_group(a1c: float) -> str:
    """ADA HbA1c thresholds (%): <5.7 normal, 5.7-6.4 prediabetes, >=6.5 T2D."""
    if pd.isna(a1c):
        return "unknown"
    return "healthy" if a1c < 5.7 else ("prediabetes" if a1c < 6.5 else "T2D")


def native_interval(s: pd.Series) -> float:
    """Median spacing (min) between slope changes of a 1-min series => native sampling period."""
    v = s.to_numpy(dtype=float)
    d2 = np.abs(np.diff(v, n=2))
    knots = np.flatnonzero(d2 > 1e-6)
    return float(np.median(np.diff(knots))) if len(knots) > 2 else np.nan


def gaps(ts: pd.Series, thr_min: float) -> tuple[int, float]:
    d = ts.sort_values().diff().dt.total_seconds().div(60)
    big = d[d > thr_min]
    return int(len(big)), float(big.sum())


# ----------------------------------------------------------------------------- CGMacros
def load_cgmacros() -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
    subj = {}
    for f in sorted(CG.glob("CGMacros-*/CGMacros-*.csv")):
        d = pd.read_csv(f)
        d.columns = [c.strip() for c in d.columns]
        d["Timestamp"] = pd.to_datetime(d["Timestamp"])
        d["Meal Type"] = (d["Meal Type"].str.strip().str.lower()
                          .replace({"snacks": "snack", "snack 1": "snack"}))
        subj[f.stem[-3:]] = d.drop(columns=[c for c in d.columns if c.startswith("Unnamed")])
    bio = pd.read_csv(CG / "bio.csv")
    bio.columns = [c.strip() for c in bio.columns]
    bio["sid"] = bio["subject"].astype(int).map("{:03d}".format)
    bio["group"] = bio["A1c PDL (Lab)"].map(ada_group)
    return subj, bio


def eda_cgmacros(subj, bio, out):
    rows, meals, pairs = [], [], []
    for sid, d in subj.items():
        ts = d["Timestamp"]
        g_n, g_min = gaps(ts, 1.5)
        lib, dex = d["Libre GL"], d["Dexcom GL"]
        dex_runs = dex.isna().astype(int).groupby(dex.notna().cumsum()).sum()
        rows.append(dict(
            sid=sid, minutes=len(d), days=(ts.max() - ts.min()).total_seconds() / 86400,
            ts_gaps_gt1min=g_n, ts_gap_minutes=g_min,
            libre_missing_pct=100 * lib.isna().mean(), dexcom_missing_pct=100 * dex.isna().mean(),
            dexcom_longest_missing_min=int(dex_runs.max()) if len(dex_runs) else 0,
            hr_missing_pct=100 * d["HR"].isna().mean(),
            activity_cols="|".join(c for c in ("Calories (Activity)", "METs", "Intensity", "Steps") if c in d),
            has_amount_consumed="Amount Consumed" in d,
            cal_act_missing_pct=100 * d["Calories (Activity)"].isna().mean() if "Calories (Activity)" in d else np.nan,
            libre_native_min=native_interval(lib.interpolate(limit_area="inside").dropna()),
            dexcom_native_min=native_interval(dex.interpolate(limit_area="inside").dropna()),
            libre_mean=lib.mean(), dexcom_mean=dex.mean(), n_meals=int(d["Meal Type"].notna().sum()),
        ))
        if "Amount Consumed" not in d:
            d["Amount Consumed"] = np.nan
        m = d.loc[d["Meal Type"].notna(), ["Timestamp", "Meal Type", *MACROS, "Amount Consumed"]].copy()
        m.insert(0, "sid", sid)
        meals.append(m)
        dt = m["Timestamp"].diff().dt.total_seconds().div(60)
        pairs.append(pd.DataFrame({"sid": sid, "minutes_since_prev_meal": dt.dropna()}))
        # Two-sensor agreement on the 5-min grid where both are present
        both = d.set_index("Timestamp")[["Libre GL", "Dexcom GL"]].resample("5min").first().dropna()
        out.setdefault("_pairs", []).append(both.assign(sid=sid))
    per = pd.DataFrame(rows).merge(bio[["sid", "Age", "Gender", "BMI", "A1c PDL (Lab)",
                                        "Fasting GLU - PDL (Lab)", "group"]], on="sid", how="left")
    meals = pd.concat(meals, ignore_index=True)
    gap_df = pd.concat(pairs, ignore_index=True)
    per.to_csv(RES / "cgmacros_per_subject.csv", index=False)
    meals.to_csv(RES / "cgmacros_meals.csv", index=False)

    both = pd.concat(out.pop("_pairs"))
    diff = both["Libre GL"] - both["Dexcom GL"]
    mard = (diff.abs() / both["Dexcom GL"]).mean() * 100
    r = both[["Libre GL", "Dexcom GL"]].corr().iloc[0, 1]
    per_sub_bias = both.assign(diff=diff).groupby("sid")["diff"].mean()

    out["cgmacros"] = dict(
        n_subjects=len(per), subject_ids_missing=sorted(set(f"{i:03d}" for i in range(1, 50)) - set(per.sid)),
        days_total=round(per.days.sum(), 1), days_median=round(per.days.median(), 2),
        days_min=round(per.days.min(), 2), days_max=round(per.days.max(), 2),
        groups=per.group.value_counts().to_dict(),
        gender=per.Gender.value_counts().to_dict(),
        age_median=float(per.Age.median()), bmi_median=round(float(per.BMI.median()), 1),
        libre_native_min_median=float(per.libre_native_min.median()),
        dexcom_native_min_median=float(per.dexcom_native_min.median()),
        libre_missing_pct_median=round(per.libre_missing_pct.median(), 2),
        dexcom_missing_pct_median=round(per.dexcom_missing_pct.median(), 2),
        dexcom_missing_pct_max=round(per.dexcom_missing_pct.max(), 2),
        hr_missing_pct_median=round(per.hr_missing_pct.median(), 2),
        hr_missing_pct_max=round(per.hr_missing_pct.max(), 2),
        activity_column_sets=per.activity_cols.value_counts().to_dict(),
        subjects_without_amount_consumed=per.loc[~per.has_amount_consumed, "sid"].tolist(),
        cal_act_missing_pct_median=round(float(per.cal_act_missing_pct.median()), 2),
        subjects_with_timestamp_gaps=per.loc[per.ts_gaps_gt1min > 0, ["sid", "ts_gaps_gt1min", "ts_gap_minutes"]]
        .to_dict("records"),
        n_meals=len(meals), meals_per_subject_median=float(per.n_meals.median()),
        meal_types=meals["Meal Type"].value_counts().to_dict(),
        macros_describe=meals[MACROS].describe().round(1).to_dict(),
        meals_with_zero_carbs=int((meals.Carbs == 0).sum()),
        amount_consumed_missing=int(meals["Amount Consumed"].isna().sum()),
        meals_within_30min_of_prev=int((gap_df.minutes_since_prev_meal <= 30).sum()),
        meals_within_60min_of_prev=int((gap_df.minutes_since_prev_meal <= 60).sum()),
        sensor_pairs_5min=len(both), libre_minus_dexcom_bias=round(float(diff.mean()), 2),
        libre_minus_dexcom_sd=round(float(diff.std()), 2), mard_libre_vs_dexcom_pct=round(float(mard), 2),
        pearson_r=round(float(r), 3),
        per_subject_bias_range=[round(float(per_sub_bias.min()), 1), round(float(per_sub_bias.max()), 1)],
    )

    # --- figures
    fig, ax = plt.subplots(1, 5, figsize=(15, 2.8))
    for a, c in zip(ax, MACROS):
        a.hist(meals[c].dropna(), bins=40, color="#4C72B0")
        a.set_title(f"{c} ({'kcal' if c == 'Calories' else 'g'})")
    fig.suptitle(f"CGMacros meal macros (n={len(meals)} meals, {len(per)} subjects)")
    fig.savefig(FIG / "cgmacros_macro_hist.png"); plt.close(fig)

    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    mean_ = (both["Libre GL"] + both["Dexcom GL"]) / 2
    ax[0].scatter(both["Dexcom GL"], both["Libre GL"], s=1, alpha=0.15)
    ax[0].plot([40, 400], [40, 400], "k--", lw=0.8)
    ax[0].set(xlabel="Dexcom G6 (mg/dL)", ylabel="Libre Pro (mg/dL)", title=f"r={r:.3f}, MARD={mard:.1f}%")
    ax[1].scatter(mean_, diff, s=1, alpha=0.15)
    for y, ls in [(diff.mean(), "-"), (diff.mean() + 1.96 * diff.std(), "--"), (diff.mean() - 1.96 * diff.std(), "--")]:
        ax[1].axhline(y, color="r", ls=ls, lw=0.8)
    ax[1].set(xlabel="Mean of sensors (mg/dL)", ylabel="Libre - Dexcom (mg/dL)", title="Bland-Altman")
    fig.savefig(FIG / "cgmacros_libre_vs_dexcom.png"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 3))
    o = per.sort_values("dexcom_missing_pct")
    ax.bar(o.sid, o.dexcom_missing_pct, label="Dexcom missing %")
    ax.bar(o.sid, o.hr_missing_pct, alpha=0.5, label="HR missing %")
    ax.set(ylabel="% of minutes", title="CGMacros missingness per subject"); ax.legend()
    ax.tick_params(axis="x", rotation=90, labelsize=6)
    fig.savefig(FIG / "cgmacros_missing.png"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(5, 3))
    ax.hist(gap_df.minutes_since_prev_meal.clip(upper=600), bins=60)
    ax.axvline(30, color="r", ls="--", lw=0.8)
    ax.set(xlabel="Minutes since previous meal (clipped at 600)", ylabel="count",
           title="CGMacros inter-meal interval")
    fig.savefig(FIG / "cgmacros_intermeal.png"); plt.close(fig)

    # sample days: one subject per group, day 3
    rng = np.random.default_rng(SEED)
    fig, axes = plt.subplots(3, 1, figsize=(11, 8), sharex=False)
    for a, grp in zip(axes, ["healthy", "prediabetes", "T2D"]):
        cands = per.loc[per.group == grp, "sid"].tolist()
        if not cands:
            continue
        sid = cands[rng.integers(len(cands))]
        d = subj[sid]
        day0 = d.Timestamp.dt.normalize().min() + pd.Timedelta(days=3)
        w = d[(d.Timestamp >= day0) & (d.Timestamp < day0 + pd.Timedelta(days=1))]
        a.plot(w.Timestamp, w["Libre GL"], label="Libre")
        a.plot(w.Timestamp, w["Dexcom GL"], label="Dexcom")
        for _, mm in w[w["Meal Type"].notna()].iterrows():
            a.axvline(mm.Timestamp, color="k", lw=0.7, ls=":")
            a.text(mm.Timestamp, a.get_ylim()[1], f"{mm['Meal Type']}\n{mm.Carbs:.0f}g C",
                   fontsize=7, va="top")
        a2 = a.twinx(); a2.plot(w.Timestamp, w.HR, color="grey", alpha=0.35, lw=0.6); a2.set_ylabel("HR")
        a.set(ylabel="mg/dL", title=f"CGMacros {sid} ({grp}), day 4")
        a.legend(loc="upper left", fontsize=7)
    fig.tight_layout(); fig.savefig(FIG / "cgmacros_sample_days.png"); plt.close(fig)

    # mean postprandial curve by group (Libre, -60..+180 min, uncorrected for overlapping meals)
    curves = []
    for sid, d in subj.items():
        s = d.set_index("Timestamp")["Libre GL"]
        for t0 in d.loc[d["Meal Type"].notna(), "Timestamp"]:
            w = s.loc[t0 - pd.Timedelta(minutes=60): t0 + pd.Timedelta(minutes=180)]
            if len(w) < 200:
                continue
            rel = ((w.index - t0).total_seconds() / 60).astype(int)
            curves.append(pd.DataFrame({"sid": sid, "t": rel, "g": w.values - s.asof(t0)}))
    cur = pd.concat(curves).merge(per[["sid", "group"]], on="sid")
    fig, ax = plt.subplots(figsize=(6, 3.5))
    for grp, gdf in cur.groupby("group"):
        m = gdf.groupby("t").g.mean()
        ax.plot(m.index, m.values, label=f"{grp} (n_subj={gdf.sid.nunique()})")
    ax.axvline(0, color="k", lw=0.6)
    ax.set(xlabel="Minutes from meal start", ylabel="Δ glucose from meal start (mg/dL)",
           title="CGMacros mean postprandial Libre response (descriptive)")
    ax.legend(fontsize=7)
    fig.savefig(FIG / "cgmacros_postprandial_by_group.png"); plt.close(fig)
    return per


# ----------------------------------------------------------------------------- BIG IDEAs
def eda_bigideas(out):
    demo = pd.read_csv(BI_RAW / "Demographics.csv")
    demo["sid"] = demo["ID"].astype(int).map("{:03d}".format)
    demo["group"] = demo["HbA1c"].map(ada_group)
    rows, meals_all = [], []
    for sdir in sorted(p for p in BI.iterdir() if p.is_dir()):
        sid = sdir.name
        g = pd.read_parquet(sdir / "dexcom.parquet")
        food = pd.read_parquet(sdir / "food_log.parquet")
        acc = pd.read_parquet(sdir / "acc_1min.parquet", columns=["minute"])
        hr = pd.read_parquet(sdir / "hr_1min.parquet", columns=["minute"])
        g_n, g_min = gaps(g.timestamp, 15)
        dt = g.timestamp.diff().dt.total_seconds().div(60)
        # meal events = food items sharing time_begin (merged within 0 min); macros summed
        fb = food.dropna(subset=["time_begin"])
        ev = fb.groupby("time_begin")[["calorie", "total_carb", "dietary_fiber", "sugar", "protein", "total_fat"]] \
            .sum(min_count=1).reset_index()
        ev.insert(0, "sid", sid)
        meals_all.append(ev)
        overlap_start = max(g.timestamp.min(), acc.minute.min())
        overlap_end = min(g.timestamp.max(), acc.minute.max())
        rows.append(dict(
            sid=sid, cgm_days=(g.timestamp.max() - g.timestamp.min()).total_seconds() / 86400,
            cgm_n=len(g), cgm_interval_median_min=float(dt.median()),
            cgm_gaps_gt15min=g_n, cgm_gap_hours=g_min / 60,
            cgm_low_high_text=int(g.glucose.isna().sum()),
            e4_days=(acc.minute.max() - acc.minute.min()).total_seconds() / 86400,
            e4_minutes_with_data=len(acc), hr_minutes=len(hr),
            cgm_e4_overlap_days=max(0.0, (overlap_end - overlap_start).total_seconds() / 86400),
            cgm_start=g.timestamp.min(), e4_start=acc.minute.min(),
            food_items=len(food), meal_events=len(ev), glucose_mean=g.glucose.mean(),
        ))
    per = pd.DataFrame(rows).merge(demo[["sid", "Gender", "HbA1c", "group"]], on="sid", how="left")
    meals = pd.concat(meals_all, ignore_index=True)
    per.to_csv(RES / "bigideas_per_subject.csv", index=False)
    meals.to_csv(RES / "bigideas_meal_events.csv", index=False)
    gaps_meal = meals.sort_values(["sid", "time_begin"]).groupby("sid").time_begin.diff().dt.total_seconds().div(60)
    out["bigideas"] = dict(
        n_subjects=len(per), groups=per.group.value_counts().to_dict(),
        gender=per.Gender.value_counts().to_dict(),
        cgm_days_total=round(per.cgm_days.sum(), 1), cgm_days_median=round(per.cgm_days.median(), 2),
        cgm_interval_median_min=float(per.cgm_interval_median_min.median()),
        cgm_gap_hours_total=round(per.cgm_gap_hours.sum(), 1),
        cgm_low_high_text_total=int(per.cgm_low_high_text.sum()),
        e4_days_median=round(per.e4_days.median(), 2),
        cgm_e4_start_offset_hours=((per.e4_start - per.cgm_start).dt.total_seconds() / 3600).round(2).tolist(),
        food_items_total=int(per.food_items.sum()), meal_events_total=len(meals),
        meal_events_per_subject_median=float(per.meal_events.median()),
        meal_events_within_30min_of_prev=int((gaps_meal <= 30).sum()),
        carbs_describe=meals.total_carb.describe().round(1).to_dict(),
        meal_events_missing_carbs=int(meals.total_carb.isna().sum()),
    )

    fig, ax = plt.subplots(1, 4, figsize=(13, 2.8))
    for a, c in zip(ax, ["calorie", "total_carb", "protein", "total_fat"]):
        a.hist(meals[c].dropna(), bins=40, color="#DD8452"); a.set_title(c)
    fig.suptitle(f"BIG IDEAs meal events (n={len(meals)}, {len(per)} subjects)")
    fig.savefig(FIG / "bigideas_macro_hist.png"); plt.close(fig)

    sid = per.sort_values("cgm_days", ascending=False).sid.iloc[0]
    sdir = BI / sid
    g = pd.read_parquet(sdir / "dexcom.parquet")
    acc = pd.read_parquet(sdir / "acc_1min.parquet")
    hr = pd.read_parquet(sdir / "hr_1min.parquet")
    ev = meals[meals.sid == sid]
    day0 = g.timestamp.dt.normalize().min() + pd.Timedelta(days=3)
    sel = lambda df, c: df[(df[c] >= day0) & (df[c] < day0 + pd.Timedelta(days=1))]  # noqa: E731
    fig, ax = plt.subplots(3, 1, figsize=(11, 6), sharex=True)
    gg = sel(g, "timestamp"); ax[0].plot(gg.timestamp, gg.glucose); ax[0].set_ylabel("Dexcom mg/dL")
    for _, m in sel(ev, "time_begin").iterrows():
        ax[0].axvline(m.time_begin, color="k", ls=":", lw=0.7)
        ax[0].text(m.time_begin, ax[0].get_ylim()[1], f"{m.total_carb:.0f}g C", fontsize=7, va="top")
    aa = sel(acc, "minute"); ax[1].plot(aa.minute, aa.acc_enmo_mean, lw=0.6); ax[1].set_ylabel("ENMO (g)")
    hh = sel(hr, "minute"); ax[2].plot(hh.minute, hh.hr_mean, lw=0.6, color="grey"); ax[2].set_ylabel("HR")
    ax[0].set_title(f"BIG IDEAs {sid}, day 4")
    fig.savefig(FIG / "bigideas_sample_day.png"); plt.close(fig)
    return per


def main():
    t0, c0 = time.time(), time.process_time()
    out = {}
    subj, bio = load_cgmacros()
    eda_cgmacros(subj, bio, out)
    eda_bigideas(out)
    vm = psutil.virtual_memory()
    out["machine"] = dict(ram_total_gb=round(vm.total / 2**30, 2), ram_available_gb=round(vm.available / 2**30, 2),
                          eda_peak_rss_gb=round(psutil.Process().memory_info().peak_wset / 2**30, 2)
                          if hasattr(psutil.Process().memory_info(), "peak_wset") else None,
                          cpu_count=psutil.cpu_count(), eda_wall_s=round(time.time() - t0, 1),
                          eda_cpu_s=round(time.process_time() - c0, 1))
    (RES / "summary.json").write_text(json.dumps(out, indent=1, default=str), encoding="utf-8")
    print(json.dumps(out, indent=1, default=str))


if __name__ == "__main__":
    main()
