"""Regenerate the vector figures (Figures 2-6) of the v1.2.0 manuscript.

Every plotted number is read from archived outputs in this repository; nothing
is re-estimated. Run from any directory:

    python manuscript/generate_figures_v120.py [--outdir DIR]

Inputs (relative to methods/multi-source-regression/):
    stage5_eval/pnpla3_resistance_and_cycle_mc.csv                 Figure 2
    stage5_eval/v120_out/v120_cpu_diagnostics_and_a2.json          Figures 3, 6
    stage5_top_tier/outputs/ext_a_neural_audit_results.json        Figure 3
    stage5_eval/unblinded_out/sap_unblinded_analysis.json          Figure 4
    stage5_eval/unblinded_out/sap_eval_crosscheck/sap_report.json  Figure 4B
    stage5_top_tier/outputs/ext_b_sirbench_results.json            Figure 5

Figure 1 is native TikZ inside main.tex. fig3_estimand_and_4intervals.png is the
v4 raster artwork kept for reviewer notebook 03; this script does not touch it.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
E = ROOT / "stage5_eval"
U = E / "unblinded_out"
X = ROOT / "stage5_top_tier" / "outputs"

# Okabe-Ito colour-blind-safe palette plus neutral inks shared with Figure 1.
OI = dict(orange="#E69F00", sky="#56B4E9", green="#009E73", blue="#0072B2",
          vermillion="#D55E00", purple="#CC79A7", grey="#999999")
NAVY, SLATE, INK, LIGHT = "#1B365D", "#4A5568", "#1A202C", "#EEF1F5"

plt.rcParams.update({
    "pdf.fonttype": 42, "ps.fonttype": 42,
    "font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans"],
    "mathtext.fontset": "dejavusans",
    "font.size": 7.5, "axes.titlesize": 8, "axes.titleweight": "bold",
    "axes.titlelocation": "left", "axes.labelsize": 7.3,
    "xtick.labelsize": 6.8, "ytick.labelsize": 6.8, "legend.fontsize": 6.6,
    "axes.linewidth": 0.6, "axes.edgecolor": SLATE, "axes.labelcolor": INK,
    "xtick.color": SLATE, "ytick.color": SLATE, "ytick.labelcolor": INK,
    "xtick.labelcolor": INK, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.alpha": 0.25, "grid.linewidth": 0.5,
    "legend.frameon": False, "lines.linewidth": 1.1,
    "errorbar.capsize": 2.0, "figure.constrained_layout.w_pad": 0.03,
})
WIDTH = 6.6  # inches = \textwidth of the manuscript (168 mm)
META = {"Creator": "generate_figures_v120.py", "CreationDate": None}


def read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def save(fig, outdir: Path, name: str) -> None:
    fig.savefig(outdir / name, metadata=META)
    plt.close(fig)
    print("wrote", outdir / name)


def value_axis(ax, ys, labels, colors):
    """Print values as right-hand tick labels, so the layout engine reserves room."""
    right = ax.twinx()
    right.set_ylim(ax.get_ylim())
    right.set_yticks(ys, [lab.replace("-", "\u2212") for lab in labels])  # true minus signs
    right.tick_params(axis="y", length=0, pad=2.5, labelsize=6.6)
    for tick, colour in zip(right.get_yticklabels(), colors):
        tick.set_color(colour)
    for spine in right.spines.values():
        spine.set_visible(False)
    right.grid(False)
    return right


def interval(ax, x, y, lo, hi, colour, marker="o", size=3.6, horizontal=True):
    err = [[x - lo], [hi - x]] if horizontal else [[y - lo], [hi - y]]
    kw = {"xerr": err} if horizontal else {"yerr": err}
    ax.errorbar(x, y, fmt=marker, ms=size, color=colour, elinewidth=1.0, zorder=3, **kw)


# --------------------------------------------------------------------------- Figure 2
def figure2(outdir: Path) -> None:
    """Gate 1: equal-budget bridging of the disconnected all-dosed PNPLA3 graph."""
    mc = pd.read_csv(E / "pnpla3_resistance_and_cycle_mc.csv", keep_default_na=False)
    mc = mc[mc.bridge_total_obs == 18]
    designs = list(dict.fromkeys(mc.design))          # file order: minimal bridges first
    first = {d: mc[mc.design == d].iloc[0] for d in designs}

    fig = plt.figure(figsize=(WIDTH, 2.75), layout="constrained")
    fig.get_layout_engine().set(wspace=0.08)
    ax_a, ax_b = fig.subplots(1, 2, sharey=True, gridspec_kw={"width_ratios": [1.55, 1.0]})
    rows = list(range(len(designs)))[::-1]

    # A. source-offset MAE by design and interaction scale (horizontal grouped bars)
    levels = [(0.0, OI["sky"]), (3.0, OI["blue"]), (6.0, NAVY)]
    h = 0.25
    for k, (s, colour) in enumerate(levels):
        x = [mc[(mc.design == d) & (mc.sigma_int_pp == s)].source_offset_mae_pp.item()
             for d in designs]
        ax_a.barh([r + (1 - k) * h for r in rows], x, h, color=colour, zorder=3,
                  label=rf"$\sigma_{{\mathrm{{int}}}}={s:g}$ pp")
    labels = [f"{d.split('_q')[0].replace('_', ' ')}\n"
              f"$q={int(first[d].q_cycle_rank)}$, $h_e={float(first[d].bridge_mean_leverage_h):.2f}$"
              for d in designs]
    ax_a.set_yticks(rows, labels, fontsize=6.9)
    ax_a.set_ylim(-0.6, len(designs) - 0.4)
    ax_a.set_xlabel("Source-offset MAE (pp)")
    ax_a.set_xlim(0, 1.05 * mc.source_offset_mae_pp.max())
    ax_a.set_title("A  Offset error under interaction misspecification")
    ax_a.legend(loc="lower right", handlelength=1.0, borderaxespad=0.2,
                title="interaction scale", title_fontsize=6.6)
    ax_a.grid(axis="y", visible=False)

    # B. bridge residual alarm at sigma_int = 6 pp
    res = [float(mc[(mc.design == d) & (mc.sigma_int_pp == 6.0)]
                 .bridge_cell_mean_abs_resid_pp.item()) for d in designs]
    blind = [float(first[d].bridge_mean_leverage_h) == 1.0 for d in designs]
    colours = [OI["vermillion"] if b else OI["green"] for b in blind]
    ax_b.barh(rows, res, 0.52, color=colours, zorder=3)
    ax_b.tick_params(axis="y", labelleft=False, length=0)
    ax_b.set_xlim(0, 1.12 * max(res))
    ax_b.set_xlabel("|Bridge residual| (pp)")
    ax_b.set_title(r"B  Residual alarm, $\sigma_{\mathrm{int}}=6$ pp")
    ax_b.grid(axis="y", visible=False)
    value_axis(ax_b, rows, [f"{r:.4f}\nblind" if b else f"{r:.2f}" for r, b in zip(res, blind)],
               colours)
    save(fig, outdir, "fig2_gate1_pnpla3_bridging.pdf")


# --------------------------------------------------------------------------- Figure 3
def figure3(outdir: Path) -> None:
    """Gate 2: incremental overlap-removal shift B_matched on a fixed test set."""
    v120 = read(E / "v120_out" / "v120_cpu_diagnostics_and_a2.json")["ridge_20seed_t19"]
    neural = read(X / "ext_a_neural_audit_results.json")
    entries = []
    for key, lab in [("Family_Macro_MAE", "Family-Macro"), ("Row_Weighted_MAE", "Row-Weighted"),
                     ("MedAE", "MedAE")]:
        f = v120[key]
        entries.append((f"Ridge B2$-$B1, {lab}", f["B_matched_mean"], f["ci95_lo"],
                        f["ci95_hi"], OI["orange"]))
    for name, metric, lab in [("M1_minus_B4", "macro", "Family-Macro"),
                              ("M1_minus_B4", "row_w", "Row-Weighted"),
                              ("M1_minus_B4", "medae", "MedAE"),
                              ("M1_minus_B3", "medae", "MedAE")]:
        v = neural[name][metric]["B_matched"]
        lo, hi = v["ci95"]
        colour = OI["blue"] if (lo > 0 or hi < 0) else OI["grey"]
        entries.append((f"{name.replace('_minus_', '$-$')}, {lab}", v["mean"], lo, hi, colour))

    with plt.rc_context({"font.size": 8.0, "axes.labelsize": 7.9, "xtick.labelsize": 7.4,
                         "ytick.labelsize": 7.4, "legend.fontsize": 7.1}):
        fig = plt.figure(figsize=(0.85 * WIDTH, 2.75), layout="constrained")
        ax = fig.add_subplot()
        # Ridge rows on top, a gap, then the neural rows.
        ys = [7.6, 6.6, 5.6] + [3.0, 2.0, 1.0, 0.0]
        for y, (_, m, lo, hi, colour) in zip(ys, entries):
            interval(ax, m, y, lo, hi, colour, size=4.0)
        ax.axhline(4.3, color=SLATE, lw=0.5, alpha=0.5, zorder=1)
        ax.axvline(0, color=SLATE, lw=0.8, ls="--", zorder=1)
        ax.set_yticks(ys, [e[0] for e in entries])
        ax.set_ylim(-0.7, 8.3)
        ax.set_xlabel(r"Incremental overlap-removal shift $\mathcal{B}_{\mathrm{matched}}$ "
                      r"(pp; Ridge 95% $t_{19}$, neural 97.5% $t_8$)")
        ax.grid(axis="y", visible=False)
        value_axis(ax, ys, [f"{e[1]:+.2f}" for e in entries], [e[4] for e in entries])
        handles = [Line2D([], [], color=OI["orange"], marker="o", ms=4, lw=1.0,
                          label=r"Ridge (95% $t_{19}$ CI)"),
                   Line2D([], [], color=OI["blue"], marker="o", ms=4, lw=1.0,
                          label=r"neural (97.5% $t_8$, $\neq 0$)"),
                   Line2D([], [], color=OI["grey"], marker="o", ms=4, lw=1.0,
                          label=r"neural (97.5% $t_8$, spans 0)")]
        fig.legend(handles=handles, loc="outside lower center", ncol=3, handlelength=1.6,
                   columnspacing=1.4)
        save(fig, outdir, "fig3_gate2_overlap_shift.pdf")


# --------------------------------------------------------------------------- Figure 4
def figure4(outdir: Path) -> None:
    """Gate 3: four intervals and the same 450 fits under five evaluation targets."""
    tr = read(U / "sap_unblinded_analysis.json")["tracks"]["s5_leave_family"]
    rep = read(U / "sap_eval_crosscheck" / "sap_report.json")["report"]["confirmatory"]["analyses"]
    models = {k[:2]: v for k, v in tr["models"].items()}

    fig = plt.figure(figsize=(WIDTH, 3.2), layout="constrained")
    ax_a, ax_b = fig.subplots(1, 2, gridspec_kw={"width_ratios": [1.12, 1.0]})

    # A. four intervals per primary contrast
    kinds = [("conf", r"simultaneous $t_8$", OI["vermillion"], "s"),
             ("seed_only", "seed-only bootstrap", NAVY, "o"),
             ("group_only", "family-only bootstrap", OI["orange"], "o"),
             ("crossed", "crossed bootstrap", SLATE, "o")]
    y, ys, ticks, widths, colours = 0.0, [], [], [], []
    for name, short in [("M1_minus_B4", "M1$-$B4"), ("M1_minus_M3", "M1$-$M3")]:
        c = tr["contrasts"][name]
        boot = c["sensitivity_20k_boot_95_ci"]
        for key, lab, colour, marker in kinds:
            lo, hi = ((c["simultaneous_95_ci_lo_pp"], c["simultaneous_95_ci_hi_pp"])
                      if key == "conf" else boot[key])
            interval(ax_a, c["mean_diff_pp"], -y, lo, hi, colour, marker)
            ys.append(-y)
            ticks.append(f"{short}: {lab}")
            widths.append(f"w = {hi - lo:.2f}")
            colours.append(colour)
            y += 1
        y += 0.6
    ax_a.axvspan(-0.5, 0.5, color=LIGHT, zorder=0, lw=0)
    ax_a.axvline(0, color=SLATE, lw=0.7, ls=":", zorder=1)
    ax_a.axvline(0.5, color=OI["vermillion"], lw=0.8, ls="--", zorder=1)
    ax_a.set_yticks(ys, ticks)
    ax_a.set_ylim(min(ys) - 0.6, 0.6)
    ax_a.set_xlabel("Track 1 Family-Macro MAE contrast (pp)")
    ax_a.set_title("A  Four intervals (20,000 draws)")
    ax_a.grid(axis="y", visible=False)
    value_axis(ax_a, ys, widths, colours)

    # B. the same M1-B4 fits under different evaluation targets
    c = tr["contrasts"]["M1_minus_B4"]
    (lofo,) = [w for w in rep[0]["leave_one_family_out"] if w["deleted"] == "FAM_10"]
    byw = {b["weighting"]: b["interval"] for b in rep[0]["by_weighting"]}
    medae = models["M1"]["medae_mean"] - models["B4"]["medae_mean"]
    targets = [("Equal-Family (locked)", c["mean_diff_pp"], c["simultaneous_95_ci_lo_pp"],
                c["simultaneous_95_ci_hi_pp"], OI["vermillion"], "o"),
               ("LOFO: delete FAM_10", lofo["mean_difference"], lofo["lower"], lofo["upper"],
                OI["orange"], "o"),
               ("Equal-Row", byw["row"]["mean_difference"], byw["row"]["lower"],
                byw["row"]["upper"], SLATE, "o"),
               ("Row MedAE (point)", medae, None, None, OI["blue"], "D"),
               ("Equal-Cluster", byw["cluster_macro"]["mean_difference"],
                byw["cluster_macro"]["lower"], byw["cluster_macro"]["upper"], OI["green"], "o")]
    ys = list(range(len(targets)))[::-1]
    for yy, (_, m, lo, hi, colour, marker) in zip(ys, targets):
        if lo is None:
            ax_b.plot(m, yy, marker, ms=4.0, color=colour, zorder=3)
        else:
            interval(ax_b, m, yy, lo, hi, colour, marker)
    ax_b.axvspan(-0.5, 0.5, color=LIGHT, zorder=0, lw=0)
    ax_b.axvline(0, color=SLATE, lw=0.8, ls="--", zorder=1)
    ax_b.set_yticks(ys, [t[0] for t in targets])
    ax_b.set_ylim(-0.6, len(targets) - 0.4)
    ax_b.set_xlabel(r"M1$-$B4 contrast (pp; $<0$ favours M1)")
    ax_b.set_title("B  Same 450 fits, five targets")
    ax_b.grid(axis="y", visible=False)
    value_axis(ax_b, ys, [f"{t[1]:+.3f}" for t in targets], [t[4] for t in targets])
    save(fig, outdir, "fig4_estimand_and_4intervals.pdf")


# --------------------------------------------------------------------------- Figure 5
def figure5(outdir: Path) -> None:
    """External validity: zero-shot concordance and cluster-blocked L1 recalibration (all 5 models)."""
    ext = read(X / "ext_b_sirbench_results.json")["models"]
    b3_ext = read(E / "v120_out" / "ext_b_b3_exploratory.json")
    m3_ext = read(E / "v120_out" / "ext_b_m3_exploratory.json")
    order = [
        ("M2_ModGNN_NoMod", "M2\n(node-\nmasked)"),
        ("M1_ModGNN_Full", "M1\n(full)"),
        ("B4_Pos1D_SeqMod", "B4\n(Pos1D)"),
        ("B3_MLP_SeqMod", "B3\n(post hoc)"),
        ("M3_ModGNN_NoCrossEdge", "M3\n(post hoc)"),
    ]
    f = {k: ext[k]["15mer_disjoint_strict"] for k, _ in order[:3]}
    f["B3_MLP_SeqMod"] = b3_ext["15mer_disjoint_strict"]
    f["M3_ModGNN_NoCrossEdge"] = m3_ext["15mer_disjoint_strict"]
    (n_rows,) = {v["n_rows"] for v in f.values()}
    (median,) = {round(v["supervised_median_mae"], 6) for v in f.values()}

    fig = plt.figure(figsize=(WIDTH, 3.35), layout="constrained")
    ax_a, ax_b = fig.subplots(1, 2, gridspec_kw={"width_ratios": [0.98, 1.02]})

    # A. zero-shot concordance
    colours = [OI["green"], OI["blue"], OI["grey"], OI["purple"], OI["sky"]]
    for i, ((k, _), colour) in enumerate(zip(order, colours)):
        m, sd = f[k]["zero_shot_Ah_mean"], f[k]["zero_shot_Ah_sd"]
        tb = f[k]["zero_shot_tau_b_mean"]
        ax_a.bar(i, m - 0.45, 0.56, bottom=0.45, color=colour, zorder=3)
        ax_a.errorbar(i, m, yerr=sd, fmt="none", ecolor=INK, elinewidth=0.9, zorder=4)
        ax_a.text(i, m + sd + 0.005, f"{m:.4f}\n" + rf"$\tau_b={tb:+.2f}$",
                  ha="center", va="bottom", fontsize=5.6, linespacing=1.2)
    ax_a.plot([2.5, 2.5], [0.45, 0.708], color=SLATE, lw=0.7, ls=":", zorder=2)
    ax_a.axhline(0.5, color=SLATE, lw=0.8, ls="--", zorder=2, label="chance (0.50)")
    ax_a.set_xticks(range(5), [lab for _, lab in order], fontsize=6.1)
    ax_a.set_xlim(-0.55, 4.55)
    ax_a.set_ylim(0.45, 0.745)
    ax_a.set_ylabel(r"Concordance $A_h$ (mean $\pm$ SD)")
    ax_a.set_title(f"A  Zero-shot transfer ({n_rows:,} rows)")
    ax_a.legend(loc="upper right", handlelength=1.6)
    ax_a.grid(axis="x", visible=False)

    # B. per-fit MAE raw -> shift -> affine; bracket = calibration gain G_cal
    series = [("raw", "raw", OI["vermillion"], "o", -0.21),
              ("shift", "L1 shift-only", OI["orange"], "^", 0.0),
              ("affine", "L1 affine", OI["green"], "s", 0.21)]
    for key, lab, colour, marker, dx in series:
        ms = [f[k][f"perfit_{key}_mae_mean"] for k, _ in order]
        sds = [f[k][f"perfit_{key}_mae_sd"] for k, _ in order]
        ax_b.errorbar([i + dx for i in range(5)], ms, yerr=sds, fmt=marker, ms=3.3,
                      color=colour, elinewidth=0.85, label=lab, zorder=3)
    floor = 12.25
    for i, (k, _) in enumerate(order):
        raw, aff = f[k]["perfit_raw_mae_mean"], f[k]["perfit_affine_mae_mean"]
        xb = i + 0.35
        ax_b.plot([xb, xb], [aff, raw], color=SLATE, lw=0.75, zorder=2)
        for yv in (aff, raw):
            ax_b.plot([xb - 0.035, xb], [yv, yv], color=SLATE, lw=0.75, zorder=2)
        ax_b.text(i, floor, rf"${f[k]['perfit_G_calibration_mean']:+.2f}$",
                  ha="center", va="center", fontsize=5.9, color=INK)
    ax_b.text(-0.46, 13.05, r"$G_{\mathrm{cal}}$ (pp):", ha="left", va="center", fontsize=5.8, color=SLATE)
    ax_b.plot([2.5, 2.5], [11.5, 22.1], color=SLATE, lw=0.7, ls=":", zorder=2)
    ax_b.axhline(median, color=NAVY, lw=0.8, ls="--", zorder=1,
                 label=f"target median ({median:.2f} pp)")
    ax_b.set_xticks(range(5), [lab for _, lab in order], fontsize=6.1)
    ax_b.set_xlim(-0.55, 4.55)
    ax_b.set_ylim(11.5, 24.4)
    ax_b.set_ylabel(r"Per-fit OOF MAE (pp; mean $\pm$ SD)")
    ax_b.set_title("B  Cluster-blocked L1 recalibration")
    ax_b.legend(loc="upper right", ncol=2, handlelength=1.2, columnspacing=0.8)
    ax_b.grid(axis="x", visible=False)
    save(fig, outdir, "fig5_sirbench_external_validity.pdf")


# --------------------------------------------------------------------------- Figure 6
def tau_position(label: str) -> float:
    """Sort key on the log scale: Equal-Row first, Equal-Family last."""
    token = label.split()[0]
    if token == "inf":
        return math.inf
    if float(token) == 0.0:
        return -math.inf
    return math.log10(float(token))


def tau_label(label: str) -> str:
    token = label.split()[0]
    if token == "inf":
        return "$\\infty$\n(EF)"
    if float(token) == 0.0:
        return "0\n(ER)"
    if "DL" in label:
        return f"{float(token):.4f}\n(DL)"
    value = float(token)
    if value < 0.005:
        return f"$10^{{{round(math.log10(value))}}}$"
    return f"{value:g}"


def figure6(outdir: Path) -> None:
    """Post hoc EB specification curve, interval widths and singleton leverage."""
    a2 = read(E / "v120_out" / "v120_cpu_diagnostics_and_a2.json")["a2_eb_spec_curve"]
    grid = sorted(a2["grid"], key=lambda r: tau_position(r["tau2"]))
    x = list(range(len(grid)))          # grid points evenly spaced, in increasing tau^2
    ef = grid[-1]
    assert ef["tau2"].startswith("inf") and grid[0]["tau2"].startswith("0 ")
    (dl,) = [i for i, r in enumerate(grid) if "DL" in r["tau2"]]
    dlrow = grid[dl]
    labels = [tau_label(r["tau2"]) for r in grid]
    sparse = set(range(0, len(grid), 2)) | {dl}    # labelled ticks in the narrow panels

    fig = plt.figure(figsize=(WIDTH, 5.0), layout="constrained")
    fig.get_layout_engine().set(hspace=0.06, wspace=0.06)
    gs = fig.add_gridspec(2, 2, height_ratios=[1.12, 1.0])
    ax_a = fig.add_subplot(gs[0, :])
    ax_b = fig.add_subplot(gs[1, 0])
    ax_c = fig.add_subplot(gs[1, 1])
    pairs = [("B4", "M1$-$B4", OI["vermillion"], -0.13), ("M3", "M1$-$M3", OI["blue"], 0.13)]

    def tau_axis(ax, full):
        if full:
            ax.set_xticks(x, labels)
        else:
            ax.set_xticks([i for i in x if i in sparse], [labels[i] for i in x if i in sparse])
            ax.set_xticks([i for i in x if i not in sparse], minor=True)
            ax.tick_params(axis="x", which="minor", length=2.0, width=0.5)
        ax.set_xlim(-0.6, len(grid) - 0.4)
        ax.axvline(dl, color=SLATE, lw=0.8, ls="--", zorder=1)
        ax.set_xlabel(r"Between-family variance $\tau^2$ (grid points evenly spaced)" if full
                      else r"$\tau^2$ (evenly spaced grid)")
        ax.grid(axis="x", visible=False)

    # A. estimates with SAP-style simultaneous t8 intervals (dodged)
    for key, lab, colour, dx in pairs:
        m = [r[f"M1_{key}"] for r in grid]
        lo = [r[f"M1_{key}_t8_lo"] for r in grid]
        hi = [r[f"M1_{key}_t8_hi"] for r in grid]
        xs = [v + dx for v in x]
        ax_a.errorbar(xs, m, yerr=[[a - b for a, b in zip(m, lo)], [b - a for a, b in zip(m, hi)]],
                      fmt="o", ms=3.2, color=colour, elinewidth=0.9, capsize=1.8, zorder=3,
                      label=lab)
        ax_a.plot(xs, m, "-", color=colour, lw=0.9, alpha=0.8, zorder=2)
    ax_a.axhline(0, color=SLATE, lw=0.7, zorder=1)
    ax_a.axhline(0.5, color=SLATE, lw=0.8, ls=":", zorder=1)
    tau_axis(ax_a, full=True)
    ax_a.text(dl + 0.1, 1.84, r"$\hat\tau^2_{\mathrm{DL}}$ (M1$-$B4)", fontsize=6.8,
              color=SLATE, va="top")
    ax_a.set_ylim(-0.75, 1.9)
    ax_a.set_ylabel("Contrast (pp), simultaneous $t_8$ 95% CI")
    ax_a.set_title("A  EB specification curve for the two primary contrasts")

    # B. interval widths: 20k family bootstrap vs simultaneous t8
    for key, lab, colour, _ in pairs:
        w_t = [r[f"M1_{key}_t8_hi"] - r[f"M1_{key}_t8_lo"] for r in grid]
        w_b = [r[f"FamBootW_{key}"] for r in grid]
        ax_b.plot(x, w_b, "-o", ms=2.8, color=colour, zorder=3)
        ax_b.plot(x, w_t, ":", marker="s", ms=2.4, color=colour, zorder=3)
    tau_axis(ax_b, full=False)
    ax_b.set_ylim(0, 1.2 * max(r["FamBootW_B4"] for r in grid))
    ax_b.set_ylabel("95% interval width (pp)")
    ax_b.set_title("B  Interval widths (observed)")

    # C. singleton leverage with its exact share axis (s_10 is proportional to Lambda_10)
    ratio = ef["Lambda_10"] / ef["s_FAM10_pct"]
    ax_c.plot(x, [r["Lambda_10"] for r in grid], "-o", ms=2.8, color=NAVY, zorder=3)
    ax_c.set_yscale("log")
    ax_c.axhline(ef["Lambda_10"], color=OI["vermillion"], lw=0.8, ls=":", zorder=1)
    ax_c.text(-0.4, ef["Lambda_10"] * 1.18, rf"$\bar n={ef['Lambda_10']:.2f}$ (bound)",
              fontsize=6.4, color=OI["vermillion"], va="bottom")
    ax_c.annotate(rf"{dlrow['Lambda_10']:.2f}$\times$ at $\hat\tau^2_{{\mathrm{{DL}}}}$",
                  xy=(dl, dlrow["Lambda_10"]), xytext=(dl + 1.3, dlrow["Lambda_10"] * 0.22),
                  fontsize=6.5, color=NAVY, va="center",
                  arrowprops=dict(arrowstyle="-", color=SLATE, lw=0.6, shrinkB=2.5))
    tau_axis(ax_c, full=False)
    ax_c.set_ylim(0.7, 3000)
    ax_c.set_ylabel(r"Singleton leverage $\Lambda_{10}(\tau)$")
    sec = ax_c.secondary_yaxis("right", functions=(lambda v: v / ratio, lambda s: s * ratio))
    sec.set_ylabel(r"Share $s_{10}(\tau)$ (%)")
    ax_c.set_title("C  Singleton leverage and share")

    handles = [Line2D([], [], color=c, marker="o", ms=3.2, lw=1.0, label=lab)
               for _, lab, c, _ in pairs]
    handles += [Line2D([], [], color=SLATE, lw=1.0, marker="o", ms=2.8,
                       label="family-bootstrap width (B)"),
                Line2D([], [], color=SLATE, lw=1.0, ls=":", marker="s", ms=2.4,
                       label=r"simultaneous $t_8$ width (B)"),
                Line2D([], [], color=SLATE, lw=0.8, ls=":", label="+0.50 pp margin (A)"),
                Line2D([], [], color=SLATE, lw=0.8, ls="--",
                       label=r"$\hat\tau^2_{\mathrm{DL}}$ (M1$-$B4) = " + f"{a2['dl_b4']:.4f}")]
    fig.legend(handles=handles, loc="outside lower center", ncol=3, handlelength=1.8,
               columnspacing=1.6)
    save(fig, outdir, "fig6_eb_specification_curve.pdf")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--outdir", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)
    for make in (figure2, figure3, figure4, figure5, figure6):
        make(args.outdir)


if __name__ == "__main__":
    main()
