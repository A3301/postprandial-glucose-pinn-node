"""Plan dışı 14 (reviewer round 1, H1.6): seed-matched ablation family.

The ablations were trained with seed 0 only, while the proposed model is a 3-seed average. This compares every ablation
with the full model trained with seed 0 and the same per-fold configurations (`run_hybrid.py --variant full --cfg-from
full --n-seeds 1 --tag seed0`). Same tests as the original ablation family: per-person Wilcoxon on RMSE@60 with Holm,
plus person-bootstrap CI of the pooled RMSE difference (reference - comparator).

Output: results/phase5/s1_tests_ablations_seed0.csv and s1_ablations_seed0_rmse.csv
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dataset import load  # noqa: E402
import metrics as M  # noqa: E402
from evaluate import ABLATIONS, OUT, load_p, tests_with_ci  # noqa: E402

REF = "full_seed0"


def main():
    w = load("cgmacros")
    names = [REF, "full"] + ABLATIONS
    preds = {k: load_p(k, "S1") for k in names}
    pp = {k: M.per_person_rmse(w.tgt_g, np.nan_to_num(P), w.tgt_mask & ~np.isnan(P), w.meta.sid.to_numpy(), h=60)
          for k, P in preds.items()}
    i = M.hidx(60)
    rows = []
    for k, P in preds.items():
        ok = w.tgt_mask[:, i] & ~np.isnan(P[:, i])
        rows.append(dict(model=k, n=int(ok.sum()), rmse60=float(np.sqrt(np.mean((P[ok, i] - w.tgt_g[ok, i]) ** 2)))))
    pd.DataFrame(rows).to_csv(OUT / "s1_ablations_seed0_rmse.csv", index=False)
    sub = {k: v for k, v in pp.items() if k == REF or k in ABLATIONS}
    T = tests_with_ci(w, sub, preds, None, ref=REF).assign(family="ablations_seed_matched")
    T.to_csv(OUT / "s1_tests_ablations_seed0.csv", index=False)
    # descriptive: 3-seed average vs seed 0 of the same model (ensembling effect)
    E = tests_with_ci(w, {"full": pp["full"], REF: pp[REF]}, preds, None, ref="full").assign(family="ensemble_vs_seed0")
    E.to_csv(OUT / "s1_full_ensemble_vs_seed0.csv", index=False)
    print(pd.DataFrame(rows).to_string(index=False))
    print(T.to_string(index=False))
    print(E.to_string(index=False))


if __name__ == "__main__":
    main()
