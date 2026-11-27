"""Discretisation check of the physiological simulator: RK4 with DT = 2.5 min (used) vs DT = 1 min (planned),
default (population-initial) parameters, all eligible CGMacros windows (inputs only: history + meals; no targets).
Output: results/phase4/dt_check.json (mean / p95 / p99 / max absolute difference of the 24-point forecast, mg/dL).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import physio  # noqa: E402
from dataset import ROOT, load  # noqa: E402


def run(dt, w, ev, evm):
    physio.DT = dt
    P = {k: torch.full((len(w),), float(v)) for k, v in physio.DEFAULTS.items()}
    sim = physio.PhysioSim(kappa=0.2)
    hg = torch.tensor(np.nan_to_num(w.hist_g)); hm = torch.tensor(~np.isnan(w.hist_g))
    with torch.no_grad():
        return sim(P, hg, hm, torch.tensor(ev), torch.tensor(evm)).numpy()


def main():
    torch.set_num_threads(1)
    w = load("cgmacros")
    ev, evm = physio.meal_events(w.meta, "cgmacros", ROOT)
    a, b = run(2.5, w, ev, evm), run(1.0, w, ev, evm)
    d = np.abs(a - b)
    out = dict(n_windows=len(w), dt_used=2.5, dt_ref=1.0, mean=float(d.mean()), p95=float(np.percentile(d, 95)),
               p99=float(np.percentile(d, 99)), max=float(d.max()),
               mean_at_60=float(d[:, 11].mean()), params="physio.DEFAULTS")
    (ROOT / "results/phase4").mkdir(parents=True, exist_ok=True)
    (ROOT / "results/phase4/dt_check.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
