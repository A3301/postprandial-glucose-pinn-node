"""Reproduction driver (2026-11-27): run only the CGMacros part of src/prep_phase2.py:main().

The code below is the CGMacros block of prep_phase2.main() verbatim, with two output changes so that the
published artefacts are not overwritten: folds go to configs/folds_cgmacros_repro.json and the summary to
results/phase2/prep_summary_cgmacros_repro.json. Both are then compared with the published versions.
BIG IDEAs is not processed (not needed for S1).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from prep_phase2 import (CONTEXT_DAYS, MIN_HIST_OBS, OUT, RES, SEED, build_windows, load_cgmacros,  # noqa: E402
                       merge_meals, qc_meals)

import numpy as np  # noqa: E402


def main():
    grid, meals, bio, nat = load_cgmacros()
    nat.to_csv(RES / "cgmacros_native_extraction.csv", index=False)
    meals = qc_meals(meals)
    meals.to_parquet(OUT / "cgmacros_meals_raw.parquet", index=False)
    mm = pd.concat([merge_meals(g).assign(sid=s) for s, g in meals.groupby("sid")], ignore_index=True)
    mm.to_parquet(OUT / "cgmacros_meals.parquet", index=False)
    grid.to_parquet(OUT / "cgmacros_grid.parquet", index=False)
    meta, arrs = build_windows(grid, mm, "cgmacros")
    meta = meta.merge(bio[["sid", "group", "Age", "Gender", "BMI", "A1c PDL (Lab)", "Fasting GLU - PDL (Lab)"]]
                      .rename(columns={"A1c PDL (Lab)": "hba1c", "Fasting GLU - PDL (Lab)": "fpg"}), on="sid", how="left")
    meta["is_eval_day"] = meta.day >= CONTEXT_DAYS
    meta.to_parquet(OUT / "cgmacros_windows.parquet", index=False)
    np.savez_compressed(OUT / "cgmacros_windows.npz", **arrs)

    persons = bio[bio.sid.isin(grid.sid.unique())][["sid", "group"]].reset_index(drop=True)
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    folds = {}
    for k, (_, te) in enumerate(sgkf.split(persons, persons.group, groups=persons.sid)):
        for s in persons.sid.iloc[te]:
            folds[s] = k
    (ROOT / "configs/folds_cgmacros_repro.json").write_text(json.dumps(folds, indent=1))
    fold_tab = persons.assign(fold=persons.sid.map(folds)).groupby(["fold", "group"]).size().unstack(fill_value=0)

    summary = dict(
        native_dexcom_readings=int(nat.dex_n.sum()), native_libre_readings=int(nat.lib_n.sum()),
        dexcom_blocks_resolved_pct=round(100 * nat.dex_resolved.sum() / nat.dex_blocks.sum(), 2),
        libre_blocks_resolved_pct=round(100 * nat.lib_resolved.sum() / nat.lib_blocks.sum(), 2),
        meals_raw=len(meals), meals_qc_energy_mismatch=int(meals.qc_energy_mismatch.sum()),
        meals_qc_extreme=int(meals.qc_extreme.sum()), meals_fiber_gt_carbs=int(meals.qc_fiber_gt_carbs.sum()),
        meals_merged=len(mm), merged_groups_with_2plus=int((mm.n_merged > 1).sum()),
        windows=len(meta), eligible=int(meta.eligible.sum()),
        excluded_future_meal_120=int(meta.future_meal_within_120.sum()), excluded_qc=int(meta.qc_bad.sum()),
        excluded_history=int((~(meta.obs_at_t0 & meta.hist_complete & (meta.hist_obs_frac >= MIN_HIST_OBS))).sum()),
        eligible_eval_days=int((meta.eligible & meta.is_eval_day).sum()),
        eligible_per_person_median=float(meta[meta.eligible].groupby("sid").size().median()),
        eligible_by_group=meta[meta.eligible].groupby("group").size().to_dict(),
        eligible_libre_t0=int((meta.eligible & meta.alt_obs_at_t0).sum()),
        folds=fold_tab.to_dict(),
    )
    (RES / "prep_summary_cgmacros_repro.json").write_text(json.dumps(summary, indent=1, default=str), encoding="utf-8")

    # ---- compare with the published artefacts
    pub = json.loads((ROOT / "results/published/phase2/prep_summary.json").read_text(encoding="utf-8"))["cgmacros"]
    cur = json.loads(json.dumps(summary, default=str))
    diffs = {k: (pub.get(k), cur.get(k)) for k in set(pub) | set(cur) if pub.get(k) != cur.get(k)}
    folds_pub = json.loads((ROOT / "configs/folds_cgmacros.json").read_text())
    print("summary differences vs published:", json.dumps(diffs, default=str) if diffs else "none")
    print("folds identical to published:", folds_pub == folds)
    print("eligible windows:", summary["eligible"], summary["eligible_by_group"])


if __name__ == "__main__":
    main()
