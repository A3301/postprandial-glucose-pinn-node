"""Post hoc count (reviewer round 1, H1.1): eligible windows whose merged eating event contains meal entries logged
after the forecast origin t0 (merge rule: entries within 30 min of the event's first entry; src/prep_phase2.py).

Output: results/phase6/merge_after_t0.csv
"""
from __future__ import annotations

import glob
import os
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
MERGE_MIN = 30


def count(win: pd.DataFrame, raw: pd.DataFrame, cohort: str) -> dict:
    e = win[win.eligible]
    later_than_anchor = later_than_t0 = 0
    for _, r in e.iterrows():
        rr = raw[raw.sid == r.sid]
        later = rr[(rr.t_meal > r.t_meal) & (rr.t_meal <= r.t_meal + pd.Timedelta(minutes=MERGE_MIN))]
        later_than_anchor += int(len(later) > 0)
        later_than_t0 += int((later.t_meal > r.t0).any())
    return dict(cohort=cohort, eligible_windows=len(e), with_entries_after_anchor=later_than_anchor,
                with_entries_after_t0=later_than_t0, pct_after_t0=round(100 * later_than_t0 / len(e), 1))


def main():
    out = []
    w = pd.read_parquet(ROOT / "data/processed/cgmacros_windows.parquet")
    raw = pd.read_parquet(ROOT / "data/processed/cgmacros_meals_raw.parquet")
    raw["t_meal"] = pd.to_datetime(raw.t_meal)
    out.append(count(w, raw, "CGMacros"))
    b = pd.read_parquet(ROOT / "data/processed/bigideas_windows.parquet")
    rows = []
    for d in sorted(glob.glob(str(ROOT / "data/interim/bigideas/[0-9]*"))):
        f = pd.read_parquet(os.path.join(d, "food_log.parquet")).dropna(subset=["time_begin"])
        rows.append(pd.DataFrame({"sid": os.path.basename(d), "t_meal": pd.to_datetime(f.time_begin)}))
    out.append(count(b, pd.concat(rows), "BIG IDEAs"))
    df = pd.DataFrame(out)
    (ROOT / "results/phase6").mkdir(parents=True, exist_ok=True)
    df.to_csv(ROOT / "results/phase6/merge_after_t0.csv", index=False)
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
