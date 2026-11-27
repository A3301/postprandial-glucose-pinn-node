"""H4: person parameters estimated by the hybrid model (S1, person in the test fold, cold start, no HbA1c input)
vs clinical markers. Spearman rho (HbA1c, fasting glucose, fasting insulin) and Kruskal-Wallis across diabetes
groups; Holm over all parameter x test combinations (docs/analysis_plan.md H4).

Window-level parameters (Gb varies per window through the history blend) are summarised per person by the median.
Output: results/phase5/h4_spearman_kw.csv, results/phase5/h4_person_params.csv, figures/paper/fig_h4_params.png/pdf
`--plot-only` redraws the figure from the two saved CSVs without recomputing or rewriting them.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import kruskal, spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dataset import ROOT  # noqa: E402
from exp import PRED  # noqa: E402
from physio import PERSON_PARAMS  # noqa: E402

OUT = ROOT / "results/phase5"
FIG = ROOT / "figures/paper"
CLIN = {"hba1c": "A1c PDL (Lab)", "fpg": "Fasting GLU - PDL (Lab)", "insulin": "Insulin "}


def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); m = len(p)
    adj = np.empty(m); run = 0.0
    for k, i in enumerate(o):
        run = max(run, min(1.0, (m - k) * p[i])); adj[i] = run
    return adj


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="full")
    a = ap.parse_args()
    P = pd.read_csv(PRED / f"{a.model}__S1_params.csv", dtype={"sid": str})
    # H4 concerns person-specific parameters only (global ones are identical for everybody)
    params = [c for c in P.columns if c in PERSON_PARAMS]
    per = P.groupby("sid")[params].median()
    bio = pd.read_csv(next((ROOT / "data/raw").rglob("CGMacros/bio.csv")))
    bio["sid"] = bio.subject.astype(int).map(lambda x: f"{x:03d}")
    bio = bio.set_index("sid")[list(CLIN.values())].rename(columns={v: k for k, v in CLIN.items()})
    meta = pd.read_parquet(ROOT / "data/processed/cgmacros_windows.parquet")
    grp = meta.drop_duplicates("sid").set_index("sid").group
    D = per.join(bio).join(grp)
    for c in CLIN:
        D[c] = pd.to_numeric(D[c], errors="coerce")
    D.to_csv(OUT / "h4_person_params.csv")
    rows = []
    for p in params:
        for c in CLIN:
            ok = D[[p, c]].dropna()
            r, pv = spearmanr(ok[p], ok[c])
            rows.append(dict(param=p, test="spearman", clinical=c, n=len(ok), stat=float(r), p=float(pv)))
        g = [D.loc[D.group == k, p].dropna() for k in ["healthy", "prediabetes", "T2D"]]
        h, pv = kruskal(*g)
        rows.append(dict(param=p, test="kruskal", clinical="group", n=int(sum(len(x) for x in g)), stat=float(h),
                         p=float(pv), medians=" / ".join(f"{x.median():.4g}" for x in g)))
    R = pd.DataFrame(rows)
    R["p_holm"] = holm(R.p)
    R.to_csv(OUT / f"h4_spearman_kw{'' if a.model == 'full' else '_' + a.model}.csv", index=False)
    print(R.round(4).to_string(index=False))
    plot_h4(D, R, params, a.model)


# ---------------------------------------------------------------------------------------------------------------
# Figure (Supplementary Fig. S1). Presentation only: the plotted values are D (= results/phase5/h4_person_params.csv)
# and the panel statistics are R (= results/phase5/h4_spearman_kw.csv); nothing here changes the statistics.
# Revised for reviewer note K-4 (hakem_sureci/gorsel_ve_dil_hakem_incelemesi.md, row S1): panel letters, parameter
# symbols with units (manuscript/supplement.md Table S1), log-scale panels named, one shared HbA1c axis label,
# group markers in addition to colour, Holm p with a subscript. Regenerate without touching the CSVs:
#   python src/h4_params.py --plot-only
# ---------------------------------------------------------------------------------------------------------------
# param -> (short meaning from Table S1, y-axis label with unit, display scale of the tick labels)
PARAM_LABEL = {
    "Gb": ("Basal glucose", r"$G_b$ (mg/dL)", 1.0),
    "p1": ("Glucose effectiveness", r"$p_1$ (min$^{-1}$)", 1.0),
    "p2": ("Insulin-action rate constant", r"$p_2$ (min$^{-1}$)", 1.0),
    "sigma": ("Latent insulin response gain", r"$\sigma$ (10$^{-6}$ min$^{-2}$ per mg/dL)", 1e-6),
    "kabs": ("Gut absorption rate", r"$k_{\mathrm{abs}}$ (min$^{-1}$)", 1.0),
    # "appearance scale" as in manuscript Sec. 3.5 (Table S1: glucose appearance per g carbohydrate; the unit is on
    # the y axis). The longer Table S1 wording ran past the panel and reached the canvas edge.
    "f_ra": ("Glucose appearance scale", r"$f_{Ra}$ (mg/dL per g)", 1.0),
}
LOG_PARAMS = ("p1", "p2", "sigma", "kabs")          # log-scaled in the model (Table S1) and on the y axis
# group -> (legend label, colour, marker). The groups are ordered (healthy < prediabetes < T2D), so they get one
# teal hue from light to dark plus a distinct marker each. None of these colours is a model colour of the main
# figures (src/figures.py STYLE: vermillion = proposed, blue = CatBoost, orange = context-modulated NODE, ...), so a
# diabetes group cannot be read as a model. Ramp checks: OKLCH lightness 0.74 / 0.58 / 0.38 (adjacent steps differ
# by >= 0.16), lightest step contrast 2.2:1 on white.
GROUP_STYLE = {"healthy": ("Healthy", "#66BDB4", "o"),
               "prediabetes": ("Prediabetes", "#2B8A84", "s"),
               "T2D": ("T2D", "#164A4E", "^")}


def _log_ticks(lo, hi):
    """At least three round tick values inside [lo, hi] for a log axis (coarsest mantissa set that gives three)."""
    t = []
    for subs in [(1,), (1, 2, 5), (1, 2, 3, 5), (1, 1.5, 2, 3, 4, 6), (1, 1.5, 2, 2.5, 3, 4, 5, 6, 8)]:
        t = sorted(m * 10.0 ** e for e in range(int(np.floor(np.log10(lo))) - 1, int(np.ceil(np.log10(hi))) + 1)
                   for m in subs if lo <= m * 10.0 ** e <= hi)
        if len(t) >= 3:
            break
    return t


def _minus(s):
    return s.replace("-", "−")


def plot_h4(D, R, params, model="full"):
    """Supplementary Fig. S1: each person parameter vs HbA1c, by diabetes group (values and statistics as given)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator
    rc = {"font.size": 8.5, "axes.titlesize": 8.5, "axes.labelsize": 8.5, "xtick.labelsize": 8, "ytick.labelsize": 8,
          "legend.fontsize": 8.5, "axes.spines.top": False, "axes.spines.right": False,
          "pdf.fonttype": 42, "ps.fonttype": 42}          # TrueType fonts embedded in the PDF
    ncol = 2
    nrow = (len(params) + ncol - 1) // ncol
    with plt.rc_context(rc):
        # 6.3 in = 16 cm, the width at which manuscript/tools/build_docx.py embeds figures (fonts at final size)
        fig, ax = plt.subplots(nrow, ncol, figsize=(6.3, 2.25 * nrow + 0.6), sharex=True, squeeze=False,
                               layout="constrained")
        titles = []
        for j, p in enumerate(params):
            x = ax.flat[j]
            for k, (lab, cc, mk) in GROUP_STYLE.items():
                s = D[D.group == k]
                x.scatter(s.hba1c, s[p], s=24, c=cc, marker=mk, alpha=.9, edgecolors="white", linewidths=.4,
                          label=f"{lab} (n = {len(s)})")
            meaning, ylab, scale = PARAM_LABEL.get(p, (p, p, 1.0))
            r = R[(R.param == p) & (R.clinical == "hba1c")].iloc[0]
            # Spearman rho vs HbA1c and its Holm-adjusted p (24-test family), formatted as before (.2f / .3f)
            titles.append(x.set_title(rf"$\mathbf{{{chr(ord('a') + j)}}}$  {meaning}" + "\n"
                                      + _minus(rf"$\rho$ = {r.stat:.2f},  $p_{{\mathrm{{Holm}}}}$ = {r.p_holm:.3f}"),
                                      loc="left", linespacing=1.5))
            x.set_ylabel(ylab)
            if p in LOG_PARAMS:
                x.set_yscale("log")
                lo, hi = x.get_ylim()
                x.yaxis.set_major_locator(FixedLocator(_log_ticks(lo, hi)))
                x.yaxis.set_minor_locator(NullLocator())
                x.set_ylim(lo, hi)
                x.set_title("log scale", loc="right", fontsize=7.5, style="italic", color="0.35")
            x.yaxis.set_major_formatter(FuncFormatter(lambda v, _, sc=scale: _minus(f"{v / sc:g}")))
            x.tick_params(labelbottom=True)
            x.grid(axis="both", color="0.92", linewidth=.5)
            x.set_axisbelow(True)
        for x in ax.flat[len(params):]:
            x.axis("off")
        fig.align_titles()
        fig.supxlabel("HbA1c (%)", fontsize=8.5)
        h, lab = ax.flat[0].get_legend_handles_labels()
        fig.legend(h, lab, loc="outside upper center", ncol=len(GROUP_STYLE), frameon=False, handletextpad=.3,
                   columnspacing=1.6)
        # every panel title must end inside its own axes width (the longest, panel f, used to reach the canvas edge)
        fig.canvas.draw()
        for t in titles:
            over = t.get_window_extent().x1 - t.axes.get_window_extent().x1
            if over > 0:
                raise SystemExit(f"panel title runs {over:.0f} px past its axes: {t.get_text()!r}")
        FIG.mkdir(parents=True, exist_ok=True)
        for ext in ("png", "pdf"):
            fig.savefig(FIG / f"fig_h4_params{'' if model == 'full' else '_' + model}.{ext}", dpi=300)
        plt.close(fig)


def plot_only(model="full"):
    """Redraw Fig. S1 from the saved CSVs only (no statistics recomputed, no CSV written)."""
    if model != "full":
        # h4_person_params.csv is written without a model suffix, so it only matches the 'full' model's statistics
        raise SystemExit("--plot-only supports --model full only (h4_person_params.csv has no model suffix)")
    D = pd.read_csv(OUT / "h4_person_params.csv", dtype={"sid": str}).set_index("sid")
    R = pd.read_csv(OUT / "h4_spearman_kw.csv")
    params = [p for p in R.param.drop_duplicates() if p in D.columns]
    plot_h4(D, R, params, model)


if __name__ == "__main__":
    if "--plot-only" in sys.argv:
        sys.argv.remove("--plot-only")
        ap = argparse.ArgumentParser()
        ap.add_argument("--model", default="full")
        plot_only(ap.parse_args().model)
    else:
        main()
