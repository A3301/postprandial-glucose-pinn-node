"""Publication figures from results/phase5 and results/s4 tables and prediction files (Phase 6 item 3).

File (figures/paper/)        Manuscript   Content
fig2_s1_horizons             Fig. 2       S1 RMSE per horizon with person-bootstrap 95 % CI, selected models
fig3_error_grids_60min       Fig. 3       Clarke and Parkes (type 1) error grids at 60 min: proposed vs CatBoost
fig7_example_meals           Fig. 4       one pre-specified example meal per diabetes group (median proposed-model error)
fig6_ablations               Fig. 5       S1 RMSE@60 of the proposed model (three seeds, seed 0) and its single-seed ablations
fig4_personalisation_curve   Fig. 6       N = 0..3 learning curve (eval windows day >= 3) + N = 3 comparators
fig5_s3_external             Fig. 7       BIG IDEAs (S3) RMSE@60, cold start, with CI
fig8_s4_external             Fig. 8       ShanghaiT2DM (S4) RMSE by horizon in the three pre-specified populations

Visual style: one fixed model style
map (STYLE) in every figure, point + CI instead of truncated bars, N = 3 comparators shown only at N = 3, panel letters,
legends outside the data. Only the presentation changed; every plotted value is read from the same result files and
prediction files as before. Figures are drawn at 6.3 in = 16 cm, the width at which manuscript/tools/build_docx.py
embeds them, so the 8-10 pt font sizes are final sizes. Output: 300 dpi PNG + vector PDF (TrueType fonts embedded).
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dataset import ROOT, load  # noqa: E402
from exp import PRED  # noqa: E402

R = ROOT / "results/phase5"
FIG = ROOT / "figures/paper"
FIG.mkdir(parents=True, exist_ok=True)
W = 6.3                                    # figure width in inches (16 cm)
HORIZONS = [30, 60, 90, 120]

# ---------------------------------------------------------------------------------------------------------------
# Fixed model style map: one colour, marker and line style per model, identical in every figure.
# Colours: Okabe-Ito colour-blind-safe palette. Yellow (#F0E442) is not used (low contrast on white).
# The proposed model is always vermillion, solid line, filled circle. Line style encodes the model family:
# solid = proposed; dashed = gradient boosting; dash-dot = deep sequence models; short dashes = other neural ODEs;
# dash-dot-dot = physiology only; dotted = simple baselines. Models without a dedicated hue (further baselines and
# the ablation variants, which never appear together with them) are dark grey and identified by marker and label.
# ---------------------------------------------------------------------------------------------------------------
VERMILLION, BLUE, SKY, GREEN = "#D55E00", "#0072B2", "#56B4E9", "#009E73"
PURPLE, ORANGE, BLACK, GREY, DARK = "#CC79A7", "#E69F00", "#000000", "#999999", "#555555"
DASH, DASHDOT, SHORT, DASHDOTDOT, DOT = (0, (5, 2)), (0, (5, 1.5, 1, 1.5)), (0, (2.5, 1.2)), \
    (0, (5, 1.2, 1, 1.2, 1, 1.2)), (0, (1, 1.5))
STYLE = {
    "full":        dict(c=VERMILLION, m="o", ls="-",        label="Proposed"),
    "catboost":    dict(c=BLUE,       m="s", ls=DASH,       label="CatBoost"),
    "xgb":         dict(c=SKY,        m="D", ls=DASH,       label="XGBoost"),
    "lstm":        dict(c=GREEN,      m="^", ls=DASHDOT,    label="LSTM"),
    "transformer": dict(c=DARK,       m="<", ls=DASHDOT,    label="Transformer"),
    "tcn":         dict(c=DARK,       m=">", ls=DASHDOT,    label="TCN"),
    "neural_ode":  dict(c=PURPLE,     m="v", ls=SHORT,      label="Physics-free neural ODE"),
    "ctxmod":      dict(c=ORANGE,     m="P", ls=SHORT,      label="Context-modulated NODE"),
    "physio_pop":  dict(c=BLACK,      m="X", ls=DASHDOTDOT, label="Physiology only"),
    "ridge_cgm":   dict(c=DARK,       m="h", ls=DOT,        label="Ridge (CGM only)"),
    "persist":     dict(c=GREY,       m="x", ls=DOT,        label="Persistence"),
    # variants of the proposed model (ablations, sensitivity analysis) and per-person comparators
    "full_seed0":  dict(c=VERMILLION, m="o", ls="-",   hollow=True, label="Proposed, seed 0 only"),
    "no_physloss": dict(c=DARK,       m="s", ls=DASH,               label="Without physics losses"),
    "no_corr":     dict(c=DARK,       m="s", ls=DASH,               label="Without neural correction"),
    "no_hyper":    dict(c=DARK,       m="s", ls=DASH,               label="Without hypernetwork"),
    "no_static":   dict(c=DARK,       m="s", ls=DASH,               label="Without static features"),
    "no_activity": dict(c=DARK,       m="s", ls=DASH,               label="Without HR/activity"),
    "hba1c":       dict(c=DARK,       m="d", ls=DOT,   hollow=True, label="HbA1c input (sensitivity analysis)"),
    "physio_pers": dict(c=BLACK,      m="X", ls="-",   hollow=True, label="Physiology only, per-person fit"),
}
MAIN = ["full", "catboost", "xgb", "lstm", "neural_ode", "ctxmod", "physio_pop", "persist"]   # Fig. 2 and Fig. 8

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8.5, "axes.titlesize": 8.5, "axes.labelsize": 8.5,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8, "legend.frameon": False,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "axes.titlelocation": "left", "mathtext.fontset": "dejavusans",
    "pdf.fonttype": 42, "ps.fonttype": 42,               # TrueType fonts embedded in the PDF
})


def save(fig, name):
    if fig.get_layout_engine() is None:
        fig.tight_layout()
    fig.savefig(FIG / f"{name}.png", dpi=300)
    fig.savefig(FIG / f"{name}.pdf", metadata={"CreationDate": None})   # no timestamp: identical re-runs, same hash
    plt.close(fig)


def _letter(k: int) -> str:
    return rf"$\mathbf{{{'abcdefgh'[k]}}}$   "


def _errbar(ax, x, y, lo, hi, m, *, horizontal=False, line=True, hollow=None, label=None, **kw):
    """Point estimate with person-bootstrap 95 % CI in the model's fixed style."""
    s = STYLE[m]
    main = m == "full"
    hollow = s.get("hollow", False) if hollow is None else hollow
    x, y, lo, hi = (np.asarray(v, dtype=float) for v in (x, y, lo, hi))
    v = x if horizontal else y
    err = {("xerr" if horizontal else "yerr"): [v - lo, hi - v]}
    return ax.errorbar(x, y, **err, color=s["c"], marker=s["m"], ls=s["ls"] if line else "none",
                       lw=1.6 if main else 0.9, ms=5 if main else 4.2, mfc="white" if hollow else s["c"],
                       mec=s["c"], mew=1.0, elinewidth=1.0 if main else 0.7, capsize=1.6, capthick=0.7,
                       zorder=5 if main else 3, label=s["label"] if label is None else label, **kw)


def _horizon_panel(ax, T, models, step):
    """RMSE by horizon. Every model is evaluated at the same four horizons (30/60/90/120 min); the points of the
    different models are shifted horizontally by `step` minutes each (jitter) only so that the CIs do not overlap.
    The shift has no meaning; the grey bands mark the common horizons (stated in the figure caption)."""
    k = len(models)
    half = (k - 1) / 2 * step + step
    for h in HORIZONS:
        ax.axvspan(h - half, h + half, color="0.94", lw=0, zorder=0)
    for j, m in enumerate(models):
        d = T[T.model == m].sort_values("horizon")
        _errbar(ax, d.horizon + (j - (k - 1) / 2) * step, d.rmse, d.rmse_lo, d.rmse_hi, m)
    ax.set_xticks(HORIZONS)
    ax.set_xlim(HORIZONS[0] - half - 4, HORIZONS[-1] + half + 4)
    ax.grid(axis="y", color="0.9", lw=0.5)
    ax.set_axisbelow(True)


def fig2():
    """Fig. 2: S1 RMSE by horizon (results/phase5/s1_horizons.csv)."""
    H = pd.read_csv(R / "s1_horizons.csv")
    sel = [m for m in MAIN if m in set(H.model)]
    fig, ax = plt.subplots(figsize=(W, 3.7), layout="constrained")
    _horizon_panel(ax, H, sel, step=1.6)
    ax.set_xlabel("Horizon after meal (min)")
    ax.set_ylabel("RMSE (mg/dL)")
    h, lab = ax.get_legend_handles_labels()
    fig.legend(h, lab, loc="outside lower center", ncol=4, handlelength=2.6, columnspacing=1.4)
    save(fig, "fig2_s1_horizons")


def _tidy_error_grid(a, lim, parkes):
    """Restyle a methcomp error grid: small semi-transparent points, thin zone lines, zone letters inside the panel."""
    pts = a.collections[0]
    pts.set_sizes([5])
    pts.set_alpha(0.35)
    pts.set_linewidth(0)
    pts.set_zorder(3)
    # Two reference values are exactly 400 mg/dL (Clarke axis limit; no pair lies outside 0-400, M-021).
    # Unclipped markers keep these points fully visible on the panel edge.
    pts.set_clip_on(False)
    for ln in a.lines:
        ln.set_linewidth(0.6)
        ln.set_color("#555555")
        ln.set_zorder(2)
    if parkes:
        # methcomp places the Parkes zone letters outside the axes (x or y = 600); put them inside the zones
        for t in list(a.texts):
            t.remove()
        for x, y, z in ((20, 525, "E"), (85, 525, "D"), (185, 525, "C"), (330, 525, "B"), (480, 525, "A"),
                        (530, 340, "B"), (530, 195, "C"), (530, 70, "D")):
            a.text(x, y, z, ha="center", va="center", fontsize=8, color="#777777", zorder=4)
    else:
        for t in a.texts:
            t.set_fontsize(8)
            t.set_fontweight("normal")
            t.set_color("#777777")
    ticks = np.arange(0, lim + 1, 100)
    a.set_xticks(ticks)
    a.set_yticks(ticks)
    a.set_xlim(0, lim)
    a.set_ylim(0, lim)
    for sp in a.spines.values():
        sp.set_visible(True)
        sp.set_linewidth(0.6)


def fig3(w):
    """Fig. 3: Clarke and Parkes (type 1) error grids at 60 min, S1 (1,336 pairs per panel)."""
    from methcomp import clarke, clarkezones, parkes, parkeszones
    grids = (("Clarke", clarke, lambda a, b: clarkezones(a, b, "mgdl"), 400),
             ("Parkes (type 1)", lambda *a, **k: parkes(1, *a, **k), lambda a, b: parkeszones(1, a, b, "mgdl"), 550))
    fig, ax = plt.subplots(2, 2, figsize=(W, 6.75), layout="constrained")
    for c, m in enumerate(["full", "catboost"]):
        P = np.load(PRED / f"{m}__S1.npz")["pred"]
        ok = w.tgt_mask[:, 11] & ~np.isnan(P[:, 11])
        y, p = w.tgt_g[ok, 11], P[ok, 11]
        for r, (gname, draw, zf, lim) in enumerate(grids):
            a = ax[r, c]
            z = np.asarray(zf(list(y), list(np.clip(p, 0, None))))   # same zone call as metrics.zones
            pct = [100 * np.mean(z == L) for L in "ABCDE"]
            draw(y, p, units="mg/dl", ax=a, percentage=False, square=True, color_points=STYLE[m]["c"],
                 color_grid="#555555", color_gridlabels="#777777", x_label="Reference glucose (mg/dL)", y_label="")
            _tidy_error_grid(a, lim, parkes=r == 1)
            # compact zone summary (percent of the panel's pairs in zones A-E)
            a.set_title(_letter(2 * r + c) + "  ".join(f"{L} {v:.1f}" for L, v in zip("ABCDE", pct)) + " %")
            if c == 0:
                a.set_ylabel(r"$\mathbf{" + gname.replace(" ", r"\ ") + "}$\nPredicted glucose (mg/dL)")
            if r == 0:
                a.annotate(STYLE[m]["label"], xy=(0.5, 1), xycoords="axes fraction", xytext=(0, 17),
                           textcoords="offset points", ha="center", va="bottom", fontsize=9.5, fontweight="bold")
    save(fig, "fig3_error_grids_60min")


def fig4():
    """Fig. 6: personalisation learning curve (results/phase5/s2_personalisation.csv, 60 min, windows on day >= 3).
    Fine-tuning, NFP and the per-person physiology fit exist only for N = 3 days of context, so they are drawn as
    N = 3 points (with CI) in a separate group, not as lines over N. CatBoost uses no context, so its error does not
    depend on N and it is drawn as a labelled horizontal reference line."""
    T = pd.read_csv(R / "s2_personalisation.csv")
    T = T[T.horizon == 60]
    get = lambda name: T[T.model == name].iloc[0] if (T.model == name).any() else None  # noqa: E731
    fig, ax = plt.subplots(figsize=(W, 4.1), layout="constrained")
    curves = ["full", "neural_ode", "no_physloss", "hba1c"]
    off = np.linspace(-0.105, 0.105, len(curves))       # horizontal jitter only, all curves are measured at N = 0..3
    for j, m in enumerate(curves):
        rows = [get(f"{m} (global, N=0)")] + [get(f"{m} (S2_N{n})") for n in (1, 2, 3)]
        if any(r is None for r in rows):
            continue
        _errbar(ax, np.arange(4) + off[j], [r.rmse for r in rows], [r.rmse_lo for r in rows],
                [r.rmse_hi for r in rows], m)
    cb = get("catboost (global, N=0)")
    if cb is not None:
        ax.axhline(cb.rmse, color=BLUE, ls=DASH, lw=0.9, zorder=1, label="CatBoost without context (independent of N)")
    # Fine-tuning gets its own marker (hollow star): the hollow circle already means "Proposed, seed 0 only" in Fig. 5.
    refs = [("full (S2_ft)", "full", "Proposed + per-person fine-tuning, N = 3", ("*", 7.5)),
            ("catboost (S2_nfp_ctx3)", "catboost", "NFP on CatBoost, N = 3", None),
            ("physio_pers (S2)", "physio_pers", "Physiology only, per-person fit, N = 3", None)]
    xr = 3.65 + 0.3 * np.arange(len(refs))
    ax.axvline(3.38, color="0.7", lw=0.6, zorder=0)
    for x, (key, m, lab, mk) in zip(xr, refs):
        r = get(key)
        if r is not None:
            eb = _errbar(ax, [x], [r.rmse], [r.rmse_lo], [r.rmse_hi], m, line=False, hollow=True, label=lab)
            if mk is not None:                       # marker override; the legend handle copies it from this line
                eb.lines[0].set_marker(mk[0])
                eb.lines[0].set_markersize(mk[1])
    ax.text(xr.mean(), 0.99, "Other methods\nat N = 3", transform=ax.get_xaxis_transform(), ha="center", va="top",
            fontsize=8, color="0.3")
    ax.set_xticks(range(4))
    ax.set_xlim(-0.3, xr[-1] + 0.3)
    ax.set_xlabel("Context days N (first N days of each person)")
    ax.set_ylabel("RMSE at 60 min (mg/dL)")
    ax.grid(axis="y", color="0.9", lw=0.5)
    ax.set_axisbelow(True)
    h, lab = ax.get_legend_handles_labels()
    order = [STYLE[m]["label"] for m in curves] + [x for x in lab if x not in {STYLE[m]["label"] for m in curves}]
    h = [h[lab.index(x)] for x in order if x in lab]
    lab = [x for x in order if x in lab]
    fig.legend(h, lab, loc="outside lower center", ncol=2, handlelength=2.6, columnspacing=1.6)   # column 1: curves
    save(fig, "fig4_personalisation_curve")


def _dot_axis(ax, labels, bold=("Proposed",)):
    ax.set_yticks(range(len(labels)), labels)
    for t in ax.get_yticklabels():
        if t.get_text() in bold:
            t.set_fontweight("bold")
    ax.invert_yaxis()
    ax.set_ylim(len(labels) - 0.4, -0.6)
    ax.grid(axis="x", color="0.9", lw=0.5)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)


def fig5():
    """Fig. 7: S3 external validation (BIG IDEAs, trained on CGMacros, cold start), RMSE at 60 min with
    person-bootstrap 95 % CI (results/phase5/s3_external.csv); same point + CI style as Fig. 5."""
    T = pd.read_csv(R / "s3_external.csv")
    T = T[(T.horizon == 60) & T.model.str.endswith("(S3)")].copy()
    T["m"] = T.model.str.replace(" (S3)", "", regex=False)
    T = T[T.m.isin(["full", "neural_ode", "ctxmod", "lstm", "xgb", "catboost", "transformer", "tcn", "physio_pop",
                    "ridge_cgm", "persist"])]
    T = T.sort_values("rmse").reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(W, 3.2), layout="constrained")
    for i, r in T.iterrows():
        _errbar(ax, [r.rmse], [i], [r.rmse_lo], [r.rmse_hi], r.m, horizontal=True, line=False)
    _dot_axis(ax, [STYLE[m]["label"] for m in T.m])
    ax.set_xlabel("RMSE at 60 min (mg/dL)")
    save(fig, "fig5_s3_external")


def fig6(w=None):
    """Fig. 5: ablations, S1, RMSE at 60 min with person-bootstrap 95 % CI. Plan dışı 14 (deviation 14): the
    ablations use one seed (seed 0), so the seed-matched full model (seed 0, same per-fold configurations;
    results/preds/full_seed0__S1.npz, CI from evaluate.horizon_rows) is shown next to the three-seed proposed model.
    Points with CIs on a data-scaled axis replace the earlier bars that started at 30 mg/dL. The CIs describe single
    models; the paired tests are in Supplementary Table S9."""
    order = ["full", "full_seed0", "no_physloss", "no_corr", "no_hyper", "no_static", "no_activity", "hba1c"]
    H = pd.read_csv(R / "s1_horizons.csv")
    H = H[(H.horizon == 60) & H.model.isin(order)]
    if w is not None and (PRED / "full_seed0__S1.npz").exists() and "full_seed0" not in set(H.model):
        from evaluate import horizon_rows
        r = horizon_rows("full_seed0", w, np.load(PRED / "full_seed0__S1.npz")["pred"])
        H = pd.concat([H, r[r.horizon == 60]])
    H = H.set_index("model").reindex([m for m in order if m in set(H.model)])
    lab = {"full": "Proposed, three seeds", "full_seed0": "Proposed, seed 0 (seed-matched)"}
    kind = {"full": "Proposed, three-seed average", "full_seed0": "Proposed, seed 0",
            "hba1c": "Sensitivity analysis, seed 0"}
    fig, ax = plt.subplots(figsize=(W, 3.2), layout="constrained")
    seen = set()
    for i, m in enumerate(H.index):
        r = H.loc[m]
        k = kind.get(m, "Ablation, seed 0")
        _errbar(ax, [r.rmse], [i], [r.rmse_lo], [r.rmse_hi], m, horizontal=True, line=False,
                label=k if k not in seen else "_nolegend_")
        seen.add(k)
    if "full_seed0" in H.index:
        ax.axvline(H.loc["full_seed0", "rmse"], color=VERMILLION, ls=DOT, lw=0.8, zorder=1,
                   label="Seed-matched reference value (proposed, seed 0)")
    _dot_axis(ax, [lab.get(m, STYLE[m]["label"]) for m in H.index], bold=tuple(lab.values()))
    for yb in (1.5, len(H) - 1.5):                     # proposed | ablations | sensitivity analysis
        ax.axhline(yb, color="0.8", lw=0.6, zorder=0)
    ax.set_xlabel("RMSE at 60 min (mg/dL)")
    h, lb = ax.get_legend_handles_labels()
    order = list(kind.values())[:2] + ["Ablation, seed 0", "Sensitivity analysis, seed 0"] + \
        [x for x in lb if x.startswith("Seed-matched")]
    fig.legend([h[lb.index(x)] for x in order if x in lb], [x for x in order if x in lb], loc="outside lower center",
               ncol=2, handlelength=1.8, columnspacing=2.0)
    save(fig, "fig6_ablations")


# Windows chosen by the Fig. 4 rule on the forecasts of the original (published) run: person id and meal start t0.
# The re-trained models (2026-11-27 reproduction) are not bit-identical, and the median-error rule applied to their
# forecasts picks other windows (fig7_rule); the published windows are kept so that only the interval changes.
FIG4_PUBLISHED = {"healthy": ("019", "2020-10-06 18:45:00"), "prediabetes": ("009", "2020-09-24 19:30:00"),
                  "T2D": ("028", "2023-12-06 12:40:00")}


def fig7_rule(w):
    """Fig. 4 with the selection rule re-applied to the re-trained forecasts (alternative, not in the manuscript)."""
    fig7(w, pin=False, name="fig7_example_meals_rule_on_rerun")


def fig7(w, pin=True, name="fig7_example_meals"):
    """Fig. 4: example meal curves (plan Phase 5 item 5). Selection is fixed in advance, not by eye: per diabetes group,
    among windows with all 24 targets observed and carbs >= 30 g, the window whose proposed-model |error| at 60 min
    is the group median (lower median). Shows the S1 (new-person) forecasts and the proposed model's 80 % conformal
    interval, which is pointwise (per horizon), not a simultaneous band for the whole curve. Meal macronutrients and
    the person's estimated parameters (per-person medians, results/phase5/h4_person_params.csv) are printed for the
    caption instead of being drawn in the panel titles.
    Deviation 20 (2026-11-27): the interval is the split-conformal interval calibrated on the other test
    persons of the same outer fold (repro/s1_conformal_recal.py, method lopo_fold), which replaced the calibration on
    the inner-validation persons (those persons were also used for early stopping and configuration selection)."""
    P = {m: np.load(PRED / f"{m}__S1.npz")["pred"] for m in ("full", "catboost", "physio_pop")}
    q80 = np.load(PRED / "full__S1_conformal_recal.npz")["q80_lopo_fold"]
    par = pd.read_csv(R / "h4_person_params.csv", dtype={"sid": str}).set_index("sid")
    err = np.abs(P["full"][:, 11] - w.tgt_g[:, 11])
    ok = w.tgt_mask.all(1) & (w.meta.carbs.to_numpy() >= 30) & ~np.isnan(err)
    th, tt = np.arange(-180, 1, 5), np.arange(5, 121, 5)
    groups = {"healthy": "Healthy", "prediabetes": "Prediabetes", "T2D": "Type 2 diabetes"}
    fig, ax = plt.subplots(1, 3, figsize=(W, 3.1), sharey=True, layout="constrained")
    for k, (a, g) in enumerate(zip(ax, groups)):
        idx = np.where(ok & (w.meta.group.to_numpy() == g))[0]
        i = idx[np.argsort(err[idx], kind="stable")[(len(idx) - 1) // 2]]
        if pin:
            sid_, t0_ = FIG4_PUBLISHED[g]
            hit = idx[(w.meta.sid.to_numpy()[idx] == sid_) & (w.meta.t0.to_numpy()[idx] == np.datetime64(t0_))]
            assert len(hit) == 1, (g, hit)
            i = hit[0]
        r = w.meta.iloc[i]
        a.plot(th, w.hist_g[i], color="#8C8C8C", lw=1.0, label="CGM before the meal")
        a.fill_between(tt, P["full"][i] - q80[i], P["full"][i] + q80[i], color=VERMILLION, alpha=0.15, lw=0,
                       label="Proposed, 80 % pointwise conformal interval")
        for m in ("full", "catboost", "physio_pop"):
            s = STYLE[m]
            a.plot(tt, P[m][i], color=s["c"], ls=s["ls"], lw=1.6 if m == "full" else 1.1, label=s["label"],
                   zorder=4 if m == "full" else 3)
        a.plot(tt, w.tgt_g[i], "o", ms=2.4, color=BLACK, label="Observed CGM after the meal", zorder=6)
        a.axvline(0, color="0.6", lw=0.6, zorder=1)
        a.set_title(_letter(k) + f"{groups[g]}\n{r.carbs:.0f} g carbohydrate", linespacing=1.4)
        # history spans -180 ... 0 min, forecast 5 ... 120 min: the axis starts at -180 (labelled) so that the
        # full history window is visible; no left margin, which also keeps the -180/-120 labels apart at 8 pt
        a.set_xticks([-180, -120, -60, 0, 60, 120])
        a.set_xlim(-180, 126)
        a.grid(axis="y", color="0.9", lw=0.5)
        a.set_axisbelow(True)
        pp = par.loc[r.sid]
        print(f"Fig. 4 panel {'abc'[k]}: {g}, person {r.sid}, {r.carbs:.0f} g carbs, {r.fat:.0f} g fat, "
              f"{r.protein:.0f} g protein; Gb {pp.Gb:.0f} mg/dL, p1 {pp.p1:.3f}/min, kabs {pp.kabs:.3f}/min")
    ax[0].set_ylabel("Glucose (mg/dL)")
    ax[1].set_xlabel("Time from meal (min)")
    h, lab = ax[0].get_legend_handles_labels()
    order = [lab.index(x) for x in ("CGM before the meal", "Observed CGM after the meal", "Physiology only",
                                    "Proposed", "Proposed, 80 % pointwise conformal interval", "CatBoost")]
    fig.legend([h[j] for j in order], [lab[j] for j in order], loc="outside lower center", ncol=2,
               handlelength=2.6, columnspacing=2.5)
    save(fig, name)


def fig8():
    """Fig. 8: S4 (ShanghaiT2DM, cold start), RMSE by horizon in the three pre-specified populations
    (results/s4/s4_results.csv). Person and window counts in the panel titles are those of the 60-min horizon."""
    T = pd.read_csv(ROOT / "results/s4/s4_results.csv")
    sel = [m for m in MAIN if m in set(T.model)]
    pops = [("S4", "No insulin (primary)"), ("S4-ins", "Insulin-treated"), ("S4-all", "All windows")]
    fig, ax = plt.subplots(1, 3, figsize=(W, 3.9), sharey=True, layout="constrained")
    for k, (a, (pop, title)) in enumerate(zip(ax, pops)):
        _horizon_panel(a, T[T.population == pop], sel, step=1.6)
        n = T[(T.population == pop) & (T.horizon == 60)].iloc[0]
        a.set_title(_letter(k) + f"{title}\n{int(n.n_persons)} persons\n{int(n.n_windows):,} windows at 60 min",
                    linespacing=1.4)
    ax[0].set_ylabel("RMSE (mg/dL)")
    ax[1].set_xlabel("Horizon after meal (min)")
    h, lab = ax[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="outside lower center", ncol=4, handlelength=2.6, columnspacing=1.4)
    save(fig, "fig8_s4_external")


def main():
    if len(sys.argv) > 1:                      # e.g. python src/figures.py fig8
        w = None
        for name in sys.argv[1:]:
            fn = globals()[name]
            if name in ("fig3", "fig6", "fig7", "fig7_rule"):  # these need the CGMacros windows
                w = load("cgmacros") if w is None else w
                fn(w)
            else:
                fn()
        return
    w = load("cgmacros")
    fig2(); fig3(w); fig4(); fig5(); fig6(w); fig7(w); fig8()
    print("figures written to", FIG)


if __name__ == "__main__":
    main()
