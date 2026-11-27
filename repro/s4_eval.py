"""Reproduction check (2026-11-27): src/run_s4.py evaluate() on the re-trained S4 predictions (results/preds/s4),
then comparison with results_published/s4. The H4 replication step is skipped (the re-trained hybrids' person
parameters were not saved by repro/ext_reproduce.py)."""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import run_s4  # noqa: E402

run_s4.h4 = lambda ws: None

if __name__ == "__main__":
    run_s4.evaluate()
    a = pd.read_csv(ROOT / "results/s4/s4_results.csv")
    b = pd.read_csv(ROOT / "results_published/s4/s4_results.csv")
    m = a.merge(b, on=["population", "model", "horizon"], suffixes=("", "_pub"))
    m["d_rmse"] = m.rmse - m.rmse_pub
    m.to_csv(ROOT / "results/s4/compare_published.csv", index=False)
    print(m[m.horizon == 60][["population", "model", "n_windows", "n_windows_pub", "rmse", "rmse_pub", "d_rmse"]]
          .round(2).to_string(index=False))
    t = pd.read_csv(ROOT / "results/s4/s4_tests.csv")
    tp = pd.read_csv(ROOT / "results_published/s4/s4_tests.csv")
    k = ["population", "horizon", "comparator"]
    mt = t.merge(tp, on=k, suffixes=("", "_pub"))
    print(mt[mt.horizon == 60][k + ["ref_better_in", "ref_better_in_pub", "p_holm", "p_holm_pub", "diff_lo", "diff_hi",
                                   "diff_lo_pub", "diff_hi_pub"]].round(3).to_string(index=False))
