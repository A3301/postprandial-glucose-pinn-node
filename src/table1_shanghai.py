"""Table 1 columns for ShanghaiT2DM (Paper 1, S4 populations) with the definitions of results/phase6/table1_cohorts.csv:
median (IQR); age, BMI, HbA1c per person; g0 = glucose at t0; rise = max observed target - g0 (120 min);
carbs/kcal per window. Libre windows (native readings). Output: results/s4/table1_shanghai.csv
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dataset import ROOT, load  # noqa: E402
from run_s4 import populations  # noqa: E402


def miqr(x):
    x = pd.Series(x).dropna()
    return f"{x.median():.1f} ({x.quantile(.25):.1f}-{x.quantile(.75):.1f})" if len(x) else ""


def main():
    w = load("shanghai", sensor="libre")
    m = w.meta.copy()
    m["g0"] = w.hist_g[:, -1]
    with np.errstate(all="ignore"):
        m["rise"] = np.nanmax(np.where(w.tgt_mask, w.tgt_g, np.nan), 1) - m.g0
    rows = []
    for name, sel in populations(w).items():
        d = m[sel]
        per = d.groupby("person").first()
        days = d.groupby("person").day.max() + 1
        rows.append(dict(cohort="shanghai", group=name, persons=d.person.nunique(), windows=len(d), age=miqr(per.Age),
                         female_pct=round(100 * (per.Gender == "F").mean(), 1), bmi=miqr(per.BMI), hba1c=miqr(per.hba1c),
                         g0=miqr(d.g0), carbs=miqr(d.carbs), kcal=miqr(d.kcal), rise=miqr(d.rise),
                         win_per_person=miqr(d.groupby("person").size()), days=miqr(days)))
    T = pd.DataFrame(rows)
    out = ROOT / "results/s4/table1_shanghai.csv"
    T.to_csv(out, index=False)
    print(T.to_string(index=False))


if __name__ == "__main__":
    main()
