"""Verify the pinned PDF, its vector figures, a clean rebuild and the preprint claims.

Run python reviewer/verify_pdf.py from multi-source-regression/. An optional
--pdf FILE checks an additional copy against the archived release digest.
Needs Poppler (pdfimages, pdffonts, pdfinfo, pdftotext), pdflatex and bibtex.
Only the temporary build directory receives TeX output.

Checks, in order:
  1. The posted PDF and frozen v10.2 English draft match their pinned SHA-256.
  2. Figures S2-S6 are vector PDFs (no raster images) with every font embedded;
     Figures 1, 2, 3 and S1 are native TikZ inside main.tex.
  3. Selected numerical claims in main.tex are recomputed from archived JSON/CSV
     outputs and must appear verbatim. (Table cells are reconciled separately
     by verify_tables.py.)
  4. A clean pdflatex/bibtex build has no errors, overfull boxes or undefined
     references, no raster images, and the same page count and layout-preserved
     token sequence as the release.
"""
from __future__ import annotations

import argparse
from verify_arm_c import WEIGHTS, load_summary, summarize, verify_displays
import csv
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
import re
from shutil import copyfile
import subprocess
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "manuscript"
RELEASE = SOURCE / "When_Do_Benchmark_Rankings_Survive_Scrutiny_bioRxiv_v1.pdf"
DIGEST = "c47da3466da0296c8cd32036f3615385d1b8a2a44a0f5b8376ea1a8ba28b0b0f"
FROZEN_DRAFT = SOURCE / "When_Do_Benchmark_Rankings_Survive_Scrutiny_v10.2_EN.pdf"
FROZEN_DIGEST = "42956a57120c791426e27efe3bfbf3b77947dd51b3649e2df4e03272858c5ea2"
V120 = ROOT / "stage5_eval" / "v120_out" / "v120_cpu_diagnostics_and_a2.json"
GRAPHS = ROOT / "stage5_eval" / "cmsirnadb_13genes_cycle_rank.csv"
FTEST = ROOT / "stage5_eval" / "v120_out" / "pnpla3_ftest_rejection_rates.json"
EXT_UNI = ROOT / "stage5_eval" / "v120_out" / "ext_b_all5_unified_replay.json"
AE2 = ROOT / "stage5_eval" / "v120_out" / "ae2_posthoc_sensitivity_4080.json"
FIGURES = ["fig2_gate1_pnpla3_bridging.pdf", "fig3_gate2_overlap_shift.pdf",
           "fig4_estimand_and_4intervals.pdf", "fig5_sirbench_external_validity.pdf",
           "fig6_eb_specification_curve.pdf"]
WORDS = {1: "one", 2: "two", 5: "Five", 7: "seven", 9: "nine"}


def run(work, *args):
    result = subprocess.run(args, cwd=work, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    if result.returncode:
        tail = result.stdout.decode("utf-8", errors="replace")[-1500:]
        raise SystemExit(f"{args[0]} failed\n{tail}")
    return result.stdout.decode("utf-8", errors="replace")


def raster_images(work, pdf):
    listing = run(work, "pdfimages", "-list", pdf).splitlines()
    return [s for s in listing if s.split() and s.split()[0].isdigit()]


def verify_figures(figures):
    for fig in figures:
        if raster_images(fig.parent, fig):
            raise SystemExit(f"{fig.name} embeds raster images; expected a pure vector figure")
        fonts = run(fig.parent, "pdffonts", fig).splitlines()[2:]
        if any(line.split()[-5] != "yes" for line in fonts):
            raise SystemExit(f"{fig.name} has a font that is not embedded")
        print(f"figure  {fig.name}  vector, {len(fonts)} embedded fonts")


def candidate_claims():
    """Rank the same Track 1 mean losses before and after including B0--B2."""
    path = ROOT / "stage5_eval/unblinded_out/sap_unblinded_analysis.json"
    models = json.loads(path.read_text())["tracks"]["s5_leave_family"]["models"]
    by_code = {name.split("_")[0]: result for name, result in models.items()}
    panel = ("B3", "B4", "M1", "M2", "M3")
    references = ("B0", "B1", "B2")
    if (len(models) != 8 or set(by_code) != set(panel + references)
            or any(by_code[m]["n_seeds"] != (9 if m in panel else 1) for m in by_code)):
        raise SystemExit("Track 1 candidate panel or seed counts changed")

    def ranks(codes):
        positions = []
        for field in ("primary_mae_mean", "row_weighted_mae_mean", "cluster_macro_mae_mean"):
            losses = [by_code[m][field] for m in codes]
            focus = by_code["M1"][field]
            if losses.count(focus) != 1:
                raise SystemExit(f"Cannot assign a strict M1 rank for {field}")
            positions.append(str(1 + sum(x < focus for x in losses)))
        return "/".join(positions)

    def changing_pairs(codes):
        # Count each unordered pair once, even if it flips on multiple axes.
        fields = ("primary_mae_mean", "row_weighted_mae_mean", "cluster_macro_mae_mean")
        changed = set()
        for a, b in combinations(codes, 2):
            gaps = [by_code[a][key] - by_code[b][key] for key in fields]
            if 0 in gaps:
                raise SystemExit("Expected three strict orders in archived Track 1 MAEs")
            if min(gaps) < 0 < max(gaps):
                changed.add((a, b))
        return changed

    five = changing_pairs(panel)
    others = {pair for pair in five if "M1" not in pair}
    eight = changing_pairs(panel + references)
    if others != {("B4", "M3")} or len(five - others) != 4:
        raise SystemExit("The five-model reversal pattern has changed")
    return [
        (r"moves \texttt{M1} from " + ranks(panel) + " of five to "
         + ranks(panel + references) + " of eight (family/row/cluster)"),
        rf"${len(five)}/10$ distinct pairs changed order across the three MAE weightings",
        (rf"All ${len(five - others)}$ comparisons involving \texttt{{M1}} changed, "
         rf"compared with only ${len(others)}/6$ among the remaining models "
         r"(\texttt{B4} versus \texttt{M3})"),
        (rf"${len(eight)}/28$ pairs change order, "
         rf"${sum('M1' in pair for pair in eight)}$ involving \texttt{{M1}}"),
    ]


def absolute_error_claim():
    """Connect S15's full-precision ledger, rebuilt by make verify, to Table S16."""
    with (ROOT / "reviewer/table-ledger-v127.csv").open(encoding="utf-8") as f:
        cells = {(r["row"].split("_")[0], r["field"]): float(r["source_value"])
                 for r in csv.DictReader(f)
                 if r["table"] == "S15" and r["row"].endswith(" macro")}

    def change(model):
        return cells[model, "purged"] - cells[model, "match"]

    path = ROOT / "stage5_top_tier/outputs/ext_a_neural_audit_results.json"
    effect = json.loads(path.read_text())["M1_minus_B4"]["macro"]["B_matched"]["mean"]
    if abs(change("M1") - change("B4") - effect) > 1e-9:
        raise SystemExit("Table S15 changes disagree with the Table S16 contrast")
    return (rf"family-macro MAE rose by ${change('M1'):.4f}\text{{ pp}}$ for \texttt{{M1}} "
            rf"and ${change('B4'):.4f}\text{{ pp}}$ for \texttt{{B4}}")


def weighting_claims():
    """Check the two Eq. (3) examples and the distinct interval decisions."""
    base = ROOT / "stage5_eval" / "unblinded_out"
    report = json.loads((base / "sap_eval_crosscheck/sap_report.json").read_text())["report"]
    analysis = next(a for a in report["confirmatory"]["analyses"]
                    if a["contrast"]["focal"] == "M1_Graph_Full"
                    and a["contrast"]["comparator"] == "B4_Pos1D_SeqAnn")
    contrast = analysis["contrast"]
    family = contrast["interval"]
    intervals = {r["weighting"]: r["interval"] for r in analysis["by_weighting"]}
    row, cluster = intervals["row"], intervals["cluster_macro"]
    effects = [(r["n_rows"], r["difference"]) for r in analysis["family_effects"]]
    total = sum(n for n, d in effects)
    nbar = total / len(effects)
    macro = sum(d for n, d in effects) / len(effects)
    weighted = sum(n * d for n, d in effects) / total
    shift = sum((n - nbar) * (d - macro) for n, d in effects) / total
    if not (len(effects) == 45 and total == 31138 and macro * weighted > 0
            and abs(weighted - macro - shift) < 1e-10
            and abs(macro - family["mean_difference"]) < 1e-10
            and abs(weighted - row["mean_difference"]) < 1e-10):
        raise SystemExit("M1-B4: family effects no longer reproduce the Eq. (3) example")
    margin = contrast["delta"]
    if not (margin == 0.5 and family["lower"] > margin and row["lower"] < 0 < row["upper"]
            and cluster["lower"] < -margin < cluster["upper"] < 0
            and family["region"] == "MATERIAL_INFERIORITY"
            and row["region"] == cluster["region"] == "INCONCLUSIVE"):
        raise SystemExit("M1-B4: the reported margin decisions no longer hold")
    diag = json.loads((base / "diagnostics_summary.json").read_text())["covariance_identity"]
    ridge = diag["B2_minus_B1_deterministic"]
    before, after, change = ridge["macro"], ridge["row_w"], ridge["cov_over_nbar"]
    if not (before < 0 < after and abs(after - before - change) < 1e-10):
        raise SystemExit("B2-B1: the reported Eq. (3) reversal no longer holds")
    claims = [r"the shift $c=%+.4f\text{ pp}$" % change,
              r"reverses the order ($%+.4f\to %+.4f\text{ pp}$)" % (before, after),
              r"the shift $c=%+.3f\text{ pp}$ offsets %.1f\%%" % (shift, -100 * shift / macro)]
    for prefix, ci in zip(("Equal-Family MAE gives ", "but the contrast is ",
                           r"\texttt{M1} has lower error ("), (family, row, cluster)):
        claims.append(prefix + r"$%+.3f\text{ pp}$ $[%+.3f,%+.3f]$" %
                      (ci["mean_difference"], ci["lower"], ci["upper"]))
    return claims


def expected_claims():
    """Rebuild the checked prose values from the archived JSON and CSV."""
    d = json.loads(V120.read_text(encoding="utf-8"))
    a2 = d["a2_eb_spec_curve"]
    grid = {r["tau2"].split()[0]: r for r in a2["grid"]}
    er, dl, ef = grid["0"], grid[f"{a2['dl_b4']:g}"], grid["inf"]
    claims = weighting_claims() + candidate_claims() + [absolute_error_claim()]
    f_fm = d["ridge_20seed_t19"]["Family_Macro_MAE"]
    claims.append(f"Family-Macro 20-seed $t_{{19}}$ 95\\% CI ${f_fm['B_matched_mean']:+.4f}$ "
                  f"$[{f_fm['ci95_lo']:+.4f}, {f_fm['ci95_hi']:+.4f}]$")
    claims.append(f"$t_{{19,0.975}} = {d['ridge_20seed_t19']['MedAE']['t19_975']:.6f}$")
    claims += [rf"$\hat\tau^2_{{\mathrm{{DL}}}} = {a2['dl_b4']:.6f}$ for \texttt{{M1$-$B4}} "
               rf"and ${a2['dl_m3']:.6f}$ for \texttt{{M1$-$M3}}",
               rf"$\Lambda_{{10}} = {er['Lambda_10']:.2f}$",
               rf"$\bar n = {ef['Lambda_10']:.2f}$",
               rf"${ef['Lambda_10']:.2f}\times$ to ${dl['Lambda_10']:.2f}\times$",
               rf"${dl['Lambda_10']:.2f}\times$ rather than the ${ef['Lambda_10']:.2f}\times$",
               rf"${ef['s_FAM10_pct']:.4f}\%$ to ${dl['s_FAM10_pct']:.4f}\%$",
               rf"\approx {ef['Lambda_10']:.0f}\times$ (Eq.~\ref{{eq:lofo}})"]
    for key, name in (("B4", "M1$-$B4"), ("M3", "M1$-$M3")):
        w_ef, w_dl = ef[f"FamBootW_{key}"], dl[f"FamBootW_{key}"]
        claims.append(rf"${100 * (1 - w_dl / w_ef):.1f}\%$ for \texttt{{{name}}} "
                      rf"(${w_ef:.3f} \to {w_dl:.3f}\text{{ pp}}$)")
        lo, hi = dl[f"M1_{key}_t8_lo"], dl[f"M1_{key}_t8_hi"]
        if not lo < 0 < hi:
            raise SystemExit(f"{name}: the DL interval no longer includes zero")
        claims.append(rf"${dl[f'M1_{key}']:+.4f}\text{{ pp}}$ ($[{lo:+.4f}, {hi:+.4f}]$) "
                      rf"for \texttt{{{name}}}")
    clears = {}
    for key in ("B4", "M3"):
        pts = [k for k, r in grid.items() if r[f"M1_{key}_t8_lo"] > 0.50]
        clears[key] = ", ".join(r"\infty" if k == "inf" else k
                                for k in sorted(pts, key=lambda k: float(k)))
    claims.append(rf"only at $\tau^2 = {clears['B4']}$ for \texttt{{M1$-$B4}} and only at "
                  rf"$\tau^2 \in \{{{clears['M3']}\}}$ for \texttt{{M1$-$M3}}")

    with GRAPHS.open(encoding="utf-8") as handle:
        rows = [r for r in csv.DictReader(handle) if r["scope_filter"] == "all_dosed"
                and r["scope"] != "ALL_13_GENES" and int(r["K_components"]) > 1]
    k2 = [r["scope"].split(":")[1] for r in rows if int(r["K_components"]) == 2]
    k3 = [r["scope"].split(":")[1] for r in rows if int(r["K_components"]) == 3]
    q0 = [r["scope"].split(":")[1] for r in rows if int(r["q_cycle_rank"]) == 0]
    total = sum(int(r["min_bridges_K_minus_1"]) for r in rows)
    tt = lambda names: ", ".join(rf"\texttt{{{n}}}" for n in names)  # noqa: E731
    q0_names = " and ".join(rf"\texttt{{{n}}}" for n in q0)
    fw = json.loads(FTEST.read_text(encoding="utf-8"))
    if not fw["source_stream"]["regenerated_byte_for_byte"]:
        raise SystemExit("F_W rates were not computed on the reproduced Table S4 stream")
    rate = {d["design"].split("_q")[0]: d["rates"] for d in fw["designs"]}
    size = lambda k: rate[k]["all_cell_eta"]["0"]["rate"]  # noqa: E731
    bridge = lambda k, s: rate[k]["bridge_only_eta"][s]["rate"]  # noqa: E731
    span_only = {bridge(k, s) for k in ("Span_Hub", "Span_Periph") for s in ("3", "6")}
    if len(span_only) != 1 or size("Span_Hub") != size("Span_Periph"):
        raise SystemExit("Minimal-bridge F_W rates differ between Span designs")
    min_all3 = min(r["all_cell_eta"]["3"]["rate"] for r in rate.values())
    claims += [rf"(empirical size ${size('Span_Hub'):.3f}$; ${size('Unbridged'):.3f}$ unbridged)",
               rf"rejects in at least ${min_all3:.3f}$ of replicates",
               rf"the minimal-bridge designs reject at only ${span_only.pop():.3f}$",
               rf"${bridge('CyclePlus1', '3'):.3f}$ / ${bridge('CyclePlus1', '6'):.3f}$ "
               rf"(\texttt{{CyclePlus1}}) and ${bridge('CyclePlus2', '3'):.3f}$ / "
               rf"${bridge('CyclePlus2', '6'):.3f}$ (\texttt{{CyclePlus2}})",
               rf"inflated size of \texttt{{CyclePlus2}} (${size('CyclePlus2'):.3f}$)"]
    claims += [rf"{WORDS[len(k2)]} of the {WORDS[len(rows)]} disconnected all-dosed graphs "
               rf"({tt(k2)}) have $K=2$",
               rf"the other {WORDS[len(k3)]} ({tt(k3)}) have $K=3$",
               rf"so {WORDS[total]} targeted anchor cells represent the algebraic minimum",
               rf"for {q0_names}, where $q=0$"]
    gls = {g["design"].split("_q")[0]: g["rates"] for g in fw["gls_batch_aware_sensitivity"]["designs"]}
    gls_min = min(r["all_cell_eta"]["0"]["rate"] for r in gls.values())
    gls_max = max(r["all_cell_eta"]["0"]["rate"] for r in gls.values())
    claims += [
        rf"calibrated null size across all five designs (${gls_min:.3f}$--${gls_max:.3f}$)",
        rf"(${gls['CyclePlus2']['bridge_only_eta']['6']['rate']:.3f}$ vs.\ ${gls['CyclePlus1']['bridge_only_eta']['6']['rate']:.3f}$)",
    ]
    uni = json.loads(EXT_UNI.read_text(encoding="utf-8"))
    d3 = uni["models_disjoint"]["B3_MLP_SeqMod"]
    dm = uni["models_disjoint"]["M3_ModGNN_NoCrossEdge"]
    bc_b3 = uni["paired_15mer_component_bootstrap"]["contrasts"]["M2_minus_B3"]
    bc_m1 = uni["paired_15mer_component_bootstrap"]["contrasts"]["M2_minus_M1"]
    claims += [
        rf"The \texttt{{M2}}--\texttt{{M1}} concordance difference was ${bc_m1['Ah_diff_point']:+.4f}$ "
        rf"(exploratory paired component-bootstrap 95\% CI $[{bc_m1['Ah_boot_ci95'][0]:+.4f}, {bc_m1['Ah_boot_ci95'][1]:+.4f}]$), "
        r"conditional on the frozen fits and observed target panel.",
        rf"$A_h = 0.6256$ vs.\ ${d3['zero_shot_Ah_mean']:.4f}$",
        rf"affine recalibrated MAE ($15.11$ vs.\ ${d3['perfit_affine_mae_mean']:.2f}\text{{ pp}}$)",
        rf"(${dm['zero_shot_Ah_mean']:.4f}$ vs.\ $0.5699$; affine ${dm['perfit_affine_mae_mean']:.2f}$ vs.\ $15.95\text{{ pp}}$)",
        rf"(${bc_b3['Ah_diff_point']:+.4f}$ $[{bc_b3['Ah_boot_ci95'][0]:+.4f}, {bc_b3['Ah_boot_ci95'][1]:+.4f}]$)",
        rf"(${bc_b3['affine_mae_diff_point_pp']:+.3f}\text{{ pp}}$ $[{bc_b3['affine_mae_boot_ci95_pp'][0]:+.3f}, {bc_b3['affine_mae_boot_ci95_pp'][1]:+.3f}]$)",
    ]
    ae2 = json.loads(AE2.read_text(encoding="utf-8"))
    rc = ae2["forensic_census"]["representation_fix_census"]
    aa = ae2["arms"]["arm_a_repr_fix_locked_y"]["contrasts"]
    ab = ae2["arms"]["arm_b_repr_fix_ukey_mean_y"]["contrasts"]
    aa_b4 = aa["M1_minus_B4"]["equal_family"]
    aa_m3 = aa["M1_minus_M3"]["equal_family"]
    aa_m2 = aa["M1_minus_M2"]["equal_family"]
    ab_b4 = ab["M1_minus_B4"]["equal_family"]
    ab_m3 = ab["M1_minus_M3"]["equal_family"]
    ab_b4_lofo = ab["M1_minus_B4"]["lofo_no_fam10"]["mean_delta_pp"]
    ab_m3_lofo = ab["M1_minus_M3"]["lofo_no_fam10"]["mean_delta_pp"]
    claims += [
        rf"$1{{,}}882/31{{,}}138$ (${rc['rows_wc_improved_ge2_pct']:.2f}\%$)",
        rf"from $1{{,}}917$ to ${rc['new_wc_lt15_rows']}$",
        rf"from $+1.14$ to ${aa_b4['mean_delta_pp']:+.2f}\text{{ pp}}$ (marginal 97.5\% CI $[{aa_b4['sim95_ci_lo']:+.2f},{aa_b4['sim95_ci_hi']:+.2f}]$, inconclusive) for \texttt{{M1$-$B4}}",
        rf"from $+1.08$ to ${aa_m3['mean_delta_pp']:+.2f}\text{{ pp}}$ ($[{aa_m3['sim95_ci_lo']:+.2f},{aa_m3['sim95_ci_hi']:+.2f}]$) for \texttt{{M1$-$M3}}",
        rf"\texttt{{M1$-$M2}} shifts to ${aa_m2['mean_delta_pp']:+.2f}\text{{ pp}}$ ($[{aa_m2['sim95_ci_lo']:+.2f},{aa_m2['sim95_ci_hi']:+.2f}]$)",
        rf"Equal-Cluster advantage shrinks from $-0.51$ to ${aa['M1_minus_B4']['equal_cluster']['mean_delta_pp']:+.2f}\text{{ pp}}$",
        rf"\texttt{{FAM\_44}} ($n={aa['M1_minus_B4']['per_family_delta_pp']['FAM_44']['n_rows']}$; \texttt{{M1$-$B4}} $+10.51 \to {aa['M1_minus_B4']['per_family_delta_pp']['FAM_44']['mean_delta_pp']:+.2f}\text{{ pp}}$",
        rf"(\texttt{{M1$-$B4}} ${ab_b4['mean_delta_pp']:+.2f}$, \texttt{{M1$-$M3}} ${ab_m3['mean_delta_pp']:+.2f}\text{{ pp}}$; \texttt{{LOFO}} ${ab_b4_lofo:+.2f}$/${ab_m3_lofo:+.2f}\text{{ pp}}$)",
    ]
    replay = ROOT / "reviewer" / "v127"
    def records(name):
        with (replay / name).open(encoding="utf-8") as source:
            return list(csv.DictReader(source))

    overlap = next(r for r in records("overlap.csv")
                   if r["track"] == "s5_leave_family" and r["definition"] == "v2_parser")
    diff = next(r for r in records("paired.csv") if r["panel"] == "all" and r["arm"] == "A"
                and r["weight"] == "equal_family" and r["contrast"] == "B3-M1")
    families = records("families.csv")
    changes = sorted(int(r["difference"]) for r in records("gate2_counts.csv"))
    claims += [
        f"{sum(int(r['either']) == 0 for r in families)}/{len(families)} families were unchanged",
        rf"{overlap['guide']} Track~1 test rows shared a guide 15-mer and {overlap['passenger']} shared a passenger 15-mer",
        f"({overlap['either']} rows in the union)",
        rf"$[{float(diff['lo_97p5']):+.3f},{float(diff['hi_97p5']):+.3f}]$",
        rf"across {len(changes)} fold--seed pairs ({changes.count(0)} ties, median absolute difference {sorted(map(abs, changes))[len(changes)//2]})",
    ]
    # Historical and independent stress tests use different feature helpers.
    historical = json.loads((ROOT / "stage5_eval/cmsirnadb_s0_vs_s2_common_support.json").read_text())
    common = historical["common_retained_s2_support_metrics"]
    full = historical["full_support_metrics"]
    control = json.loads((ROOT / "reviewer/ridge_extreme.json").read_text())
    raw, omitted, clean = [control["scores"][k] for k in ("raw", "omit_one", "in_range")]
    cutoff = full["S0_medae_pp"]
    if (control["threshold_pp"] != cutoff or control["n_common"] != common["n_common"]
            or omitted["count_gt_threshold"] or clean["count_gt_threshold"]
            or control["extreme_id"] != historical["top5_negative_outliers"][0]["id"]):
        raise SystemExit("Inconsistent fixed-fold stress test support or exceedances")
    claims += [
        rf"full-support \texttt{{S0}} MedAE of ${cutoff:.2f}\text{{ pp}}$",
        rf"On the same {common['n_common']:,} in-range rows, MedAE was ${common['S0_medae_pp']:.2f}\text{{ pp}}$ under \texttt{{S0}} and ${common['S2_medae_pp']:.2f}\text{{ pp}}$ under \texttt{{S2}}",
        rf"MedAE was ${raw['medae_pp']:.2f}\text{{ pp}}$ with all training labels",
        rf"${omitted['medae_pp']:.2f}\text{{ pp}}$ omitting only",
        rf"${clean['medae_pp']:.2f}\text{{ pp}}$ excluding all negatives",
        rf"Errors above ${cutoff:.2f}\text{{ pp}}$ fell from {raw['count_gt_threshold']:,} (${raw['pct_gt_threshold']:.2f}\%$) to zero under either deletion",
        rf"target median MAE $= {uni['target_median_mae_disjoint_pp']:.2f}\text{{ pp}}$",
        f"in all {len(changes)} fold--seed pairs, by up to {max(map(abs, changes)):,} rows",
    ]
    return claims



def rebuilt_claims():
    """Use the public seed means for the path and the matched source for each claim."""
    data = load_summary()
    x = data["panel"]
    scores = data["path_means"]
    stats = summarize(scores)
    lo, hi = stats["shortlist_crossings"]
    winner, = stats["winner_crossings"]
    bc = data["contrasts"]["B3_minus_B4"]
    mc = data["contrasts"]["M1_minus_B4"]
    mg = data["contrasts"]["M1_minus_M3"]
    if any(bc[w]["decision"] != "INCONCLUSIVE" for w in WEIGHTS):
        raise SystemExit("B3 vs B4 margin decisions changed")
    if any(c["decision"] != "PRACTICAL_EQUIVALENCE"
           for c in (mc["equal_cluster"], mg["eb_tau051"])):
        raise SystemExit("Rebuilt margin decisions changed")
    top = sorted(scores, key=lambda m: .85*scores[m]["equal_family"] + .15*scores[m]["equal_cluster"])
    if top[:2] != ["B4", "B3"]:
        raise SystemExit("Top two at 15% cluster weight changed")
    path = ROOT / "stage5_eval/v120_out/plan_a_sirbench_baselines_v1_audit.json"
    panel = json.loads(path.read_text())["panels"]["grouped__test"]
    def eligible(metric):
        return [r["tool"] for r in panel["rankings"][metric] if not r["tool"].startswith("iscore_2007")]
    target = ["guide_thermodynamic_ridge", "guide_ridge", "thermodynamic_ridge"]
    if (len(eligible("equal_row_mae_pp")) != 5
            or any(eligible(k)[:3] != target for k in ("equal_row_mae_pp", "equal_cluster_mae_pp"))
            or eligible("equal_source_mae_pp")[:3] != [target[0], target[2], target[1]]
            or eligible("within_source_Ah")[2] != target[0]):
        raise SystemExit("The eligible siRBench panel no longer supports the selection example")
    return [
        f"contained {x['n_rows']:,} records in {x['n_families']} inferred patent families "
        f"and {x['n_clusters']:,} duplex sequence clusters",
        f"removed {x['purged_positions']:,} development row--fold positions",
        f"predictions from all {x['n_fits']} fits fixed",
        f"${stats['reversal_count']}/10$ distinct model pairs",
        rf"family difference was $+{bc['equal_family']['mean_delta_pp']:.4f}$ pp",
        rf"cluster difference was $-{abs(bc['equal_cluster']['mean_delta_pp']):.4f}$ pp",
        rf"crossover at approximately ${100*winner:.1f}\%$",
        rf"earlier, at about ${100*lo:.1f}\%$",
        r"At $15\%$, for example, B4 still led but the shortlist already contained B3",
        rf"At about ${100*hi:.1f}\%$, M1 replaced B4",
        "approximately $" + f"{x['n_rows']/x['n_families']:.0f}$ times its row weight",
        r"to $" + f"{bc['lofo_no_singleton']['mean_delta_pp']:+.4f}$ pp and moved B3",
        r"to $" + f"{mc['lofo_no_singleton']['mean_delta_pp']:+.4f}$ pp",
        f"of {panel['n_common_records']:,} records",
        f"all {x['n_rows']*x['n_seeds']*len(scores):,} exported predictions against {x['n_fits']} fold-level",
    ]


def verify_claims(tex):
    text = re.sub(r"\s+", " ", tex)
    claims = expected_claims() + rebuilt_claims()
    missing = [c for c in claims if c not in text]
    if missing:
        raise SystemExit("Manuscript claims missing from main.tex:\n  " + "\n  ".join(missing))
    print(f"claims  {len(claims)} prose claims reconciled in main.tex")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pdf", type=Path, help="Additional copy of the released PDF")
    parser.add_argument("--artifacts-only", action="store_true", help="Check pinned PDFs, vector figures and numerical claims without rebuilding TeX")
    args = parser.parse_args()
    checks = [(RELEASE, DIGEST), (FROZEN_DRAFT, FROZEN_DIGEST)]
    if args.pdf:
        checks.append((args.pdf.resolve(), DIGEST))
    for pdf, expected_digest in checks:
        digest = sha256(pdf.read_bytes()).hexdigest()
        if digest != expected_digest:
            raise SystemExit(f"Release SHA-256 mismatch for {pdf.name} ({digest})")
        print(f"release {pdf.name}  SHA-256 {digest}")

    figures = sorted(SOURCE.glob("fig[2-6]_*.pdf"))
    if [f.name for f in figures] != FIGURES:
        raise SystemExit("Expected exactly one vector PDF for each of Figures S2-S6: " + ", ".join(FIGURES))
    verify_figures(figures)
    tex = (SOURCE / "main.tex").read_text(encoding="utf-8")
    if tex.count(r"\begin{tikzpicture}") != 4 or ".png}" in tex:
        raise SystemExit("Figures 1, 2, 3 and S1 must use native TikZ and no figure may be a PNG")
    verify_claims(tex)
    verify_displays(tex, load_summary())
    figures_main = re.findall(r"\\begin\{figure\}(.*?)\\end\{figure\}", tex.split(r"\appendix")[0], re.S)
    if len(figures_main) != 3 or any(r"\textbf{Alt text:}" not in fig for fig in figures_main):
        raise SystemExit("Each main figure requires a text alternative")

    for paper in (RELEASE, FROZEN_DRAFT):
        if raster_images(SOURCE, paper):
            raise SystemExit(f"{paper.name} embeds raster images; expected vector content")
        if not re.search(r"Pages:\s+43\b", run(SOURCE, "pdfinfo", paper)):
            raise SystemExit(f"Expected 43 pages in {paper.name}")
    if args.artifacts_only:
        print("PASS artifact digests, 43 pages, vector figures and numerical claims; TeX rebuild not run.")
        return

    with TemporaryDirectory(prefix="verify-preprint-") as directory:
        work = Path(directory)
        for path in [SOURCE / "main.tex", SOURCE / "references.bib", *figures]:
            copyfile(path, work / path.name)
        tex_cmd = ["pdflatex", "-no-shell-escape", "-halt-on-error", "-interaction=nonstopmode",
                   "main.tex"]
        for cmd in (tex_cmd, ["bibtex", "main"], tex_cmd, tex_cmd):
            run(work, *cmd)
        log = (work / "main.log").read_text(encoding="utf-8", errors="replace")
        problems = {
            "warnings": len(re.findall(r"^(?:LaTeX|Package [^ ]+|Class [^ ]+) Warning:", log, re.M)),
            "errors": len(re.findall(r"^! ", log, flags=re.M)),
            "overfull boxes": len(re.findall(r"Overfull \\[hv]box", log)),
            "undefined references": len(re.findall(r"(Reference|Citation) .* undefined", log)),
        }
        if "Warning--" in (work / "main.blg").read_text(encoding="utf-8", errors="replace"):
            raise SystemExit("Check BibTeX warnings")
        if any(problems.values()):
            raise SystemExit(f"Clean build is not clean: {problems}")
        # Check final LaTeX labels, including both labels within Table S4.
        aux = (work / "main.aux").read_text(encoding="utf-8")
        for prefix, main_count, sup_count in (("tab", 1, 21), ("fig", 3, 6)):
            names = re.findall(r"\\newlabel\{(" + prefix + r":[^}]+)\}\{\{([^}]+)\}", aux)
            labels = re.findall(r"\\label\{(" + prefix + r":[^}]+)\}", tex)
            expected = [str(i+1) for i in range(main_count)] + [f"S{i+1}" for i in range(sup_count)]
            if prefix == "tab":
                expected.insert(labels.index("tab:pnpla3_ftest"), "S4")
            if dict(names) != dict(zip(labels, expected, strict=True)) or len(names) != len(labels):
                raise SystemExit(f"Unexpected compiled {prefix} numbering")
        print("labels  Table 1 and S1-S21, Figures 1-3 and S1-S6, all three main text alternatives")
        build = work / "main.pdf"
        for pdf in (RELEASE, build):
            if raster_images(work, pdf):
                raise SystemExit(f"{pdf.name} embeds raster images; all figures must be vector")
        pages = [re.search(r"Pages:\s+(\d+)", run(work, "pdfinfo", pdf))[1] for pdf in (RELEASE, build)]
        if pages[0] != pages[1]:
            raise SystemExit(f"Page count differs: release {pages[0]}, rebuild {pages[1]}")
        # The posted PDF has a bioRxiv DOI/license stamp at y=4--31 pt on every
        # A4 page; manuscript text starts below 45 pt. Crop the same band from
        # both PDFs. Require exact nonempty token order per page; Poppler's
        # raw order can resolve a layout-order ambiguity (e.g. a formula).
        text_by_mode = {}
        for mode in ("-layout", "-raw"):
            text_by_mode[mode] = [run(work, "pdftotext", mode, "-r", "72",
                "-x", "0", "-y", "45", "-W", "596", "-H", "797", "-enc", "UTF-8", pdf, "-").split("\f")
                for pdf in (RELEASE, build)]
        for i in range(int(pages[0])):
            matches = [a[i].split() == b[i].split() and bool(a[i].split())
                       for a, b in text_by_mode.values()]
            if not any(matches):
                raise SystemExit(f"Extracted manuscript body differs on page {i+1}")
        print(f"build   0 errors, 0 warnings, 0 overfull boxes, 0 undefined references, {pages[0]} pages")
        print("PASS  Extracted manuscript-body token order matches on every page; release and rebuild are vector-only.")


if __name__ == "__main__":
    main()
