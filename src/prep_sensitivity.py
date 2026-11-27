"""Sensitivity-analysis window sets (docs/analysis_plan.md §8.4): CGMacros meal-merge rule 0 min (no merging) and
60 min, built from the already prepared grid and QC'd raw meals (data/processed/cgmacros_grid.parquet,
cgmacros_meals_raw.parquet) with the unchanged window/eligibility code of prep_phase2.py.
Outputs: data/processed/cgmacros_m{0,60}_{meals,windows}.parquet, cgmacros_m{0,60}_windows.npz.
Folds are NOT rewritten (configs/folds_cgmacros.json is person-level and stays the same).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import prep_phase2 as P  # noqa: E402

import numpy as np  # noqa: E402


def main():
    grid = pd.read_parquet(P.OUT / "cgmacros_grid.parquet")
    raw = pd.read_parquet(P.OUT / "cgmacros_meals_raw.parquet")
    person_cols = ["sid", "group", "Age", "Gender", "BMI", "hba1c", "fpg"]
    persons = pd.read_parquet(P.OUT / "cgmacros_windows.parquet")[person_cols].drop_duplicates("sid")
    out = {}
    for mm_min in (0, 60):
        P.MERGE_MIN = mm_min
        tag = f"cgmacros_m{mm_min}"
        mm = pd.concat([P.merge_meals(g).assign(sid=s) for s, g in raw.groupby("sid")], ignore_index=True)
        mm.to_parquet(P.OUT / f"{tag}_meals.parquet", index=False)
        meta, arrs = P.build_windows(grid, mm, "cgmacros")
        meta = meta.merge(persons, on="sid", how="left")
        meta["is_eval_day"] = meta.day >= P.CONTEXT_DAYS
        meta.to_parquet(P.OUT / f"{tag}_windows.parquet", index=False)
        np.savez_compressed(P.OUT / f"{tag}_windows.npz", **arrs)
        out[tag] = dict(meals_merged=len(mm), windows=len(meta), eligible=int(meta.eligible.sum()),
                        excluded_future_meal_120=int(meta.future_meal_within_120.sum()))
        print(tag, out[tag], flush=True)
    (P.RES / "prep_sensitivity_summary.json").write_text(json.dumps(out, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
