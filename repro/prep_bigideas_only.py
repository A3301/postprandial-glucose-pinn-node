"""Reproduction driver (2026-11-27): run only the BIG IDEAs block of src/prep_phase2.py:main() (verbatim),
writing data/processed/bigideas_* as the original does and the summary to
results/phase2/prep_summary_bigideas_repro.json (the published summary is not overwritten).
Then compares the summary with results/published/phase2/prep_summary.json["bigideas"] and the window arrays /
metadata with the archived processed copy in the transfer package (02_S17/data/processed), if given.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from prep_phase2 import CONTEXT_DAYS, OUT, RES, build_windows, load_bigideas, merge_meals, qc_meals  # noqa: E402


def main(archived: Path | None):
    bgrid, bmeals, demo = load_bigideas()
    bmeals = qc_meals(bmeals)
    bm = pd.concat([merge_meals(g).assign(sid=s) for s, g in bmeals.groupby("sid")], ignore_index=True)
    bm.to_parquet(OUT / "bigideas_meals.parquet", index=False)
    bgrid.to_parquet(OUT / "bigideas_grid.parquet", index=False)
    bmeta, barrs = build_windows(bgrid, bm, "bigideas")
    bmeta = bmeta.merge(demo[["sid", "group", "Gender", "HbA1c"]].rename(columns={"HbA1c": "hba1c"}), on="sid", how="left")
    bmeta["is_eval_day"] = bmeta.day >= CONTEXT_DAYS
    bmeta.to_parquet(OUT / "bigideas_windows.parquet", index=False)
    np.savez_compressed(OUT / "bigideas_windows.npz", **barrs)
    summary = dict(
        food_items=len(bmeals), meals_qc_energy_mismatch=int(bmeals.qc_energy_mismatch.sum()),
        meals_qc_extreme=int(bmeals.qc_extreme.sum()), meals_merged=len(bm), windows=len(bmeta),
        eligible=int(bmeta.eligible.sum()), excluded_future_meal_120=int(bmeta.future_meal_within_120.sum()),
        eligible_by_group=bmeta[bmeta.eligible].groupby("group").size().to_dict(),
        hr_missing_in_eligible_hist_pct=round(100 * float(np.isnan(barrs["hist_hr"][bmeta.eligible.to_numpy()]).mean()), 2),
    )
    (RES / "prep_summary_bigideas_repro.json").write_text(json.dumps(summary, indent=1, default=str), encoding="utf-8")
    pub = json.loads((ROOT / "results/published/phase2/prep_summary.json").read_text(encoding="utf-8"))["bigideas"]
    cur = json.loads(json.dumps(summary, default=str))
    diffs = {k: (pub.get(k), cur.get(k)) for k in set(pub) | set(cur) if pub.get(k) != cur.get(k)}
    print("summary differences vs published:", json.dumps(diffs, default=str) if diffs else "none")
    if archived is not None:
        a = np.load(archived / "bigideas_windows.npz")
        same = {k: bool(np.array_equal(a[k], barrs[k], equal_nan=True)) for k in a.files}
        print("arrays identical to archived copy:", same, "extra keys:", sorted(set(barrs) - set(a.files)))
        m = pd.read_parquet(archived / "bigideas_windows.parquet")
        print("metadata identical to archived copy:", m.equals(bmeta) if list(m.columns) == list(bmeta.columns)
              else f"columns differ: {sorted(set(m.columns) ^ set(bmeta.columns))}")


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else None)
