#!/usr/bin/env python3
"""Pre-Unblinding Frozen Analysis Implementation for ASTRA 6.3 SAP (`PRE_UNBLINDING_SAP_20261224.md`).

Frozen BEFORE inspecting any Stage 5 GPU comparative results (SAP §15 compliance).
Consumes `stage5_oof_predictions.csv.gz` exported by `export_stage5_oof_and_certificates.py`
and computes EVERY primary confirmatory and prespecified secondary/sensitivity statistic:

  - §2–§7 & §14: Track 1 Primary Estimand (family-macro single-run MAE across G=45 families),
    paired contrasts M1-B4 and M1-M3 across 9 seeds, Bonferroni simultaneous 95% intervals
    using exact t_{8, 0.9875} = 2.75152360, strict four-region decision rule at ±0.50 pp,
    plus all 9 per-seed differences, empirical SD, and leave-one-seed-out checks.
  - §8: Fixed-prediction 20,000-draw sensitivity bootstrap using exact
    `numpy.random.SeedSequence(20261224).spawn(6)` with PCG64 streams (Track 1/2 x
    group-only, seed-only, crossed), type-7 quantiles (2.5% / 97.5%), C_eff, max group share,
    row-weighted MAE, equal-cluster MAE, and leave-one-family/seed/largest-cluster deletions.
  - §9: Track 2 secondary hierarchical family->cluster->row MAE, secondary model contrasts
    (B3, M2, M1-M2), pooled row-weighted MedAE, midrank pooled & within-fold Spearman with
    STRICT `NA` for constant-prediction folds (B0 within-fold Spearman = NA, never 0.0!).

Usage:
  # Synthetic smoke test (zero real data touched):
  python3 evaluate_stage5_sap_post_unblinding.py --self-test

  # Post-unblinding execution (ONLY after certificates PASS):
  python3 evaluate_stage5_sap_post_unblinding.py \
      --oof-csv work/2026-12-23/stage5_modgnn/oof_export/stage5_oof_predictions.csv.gz \
      --out-dir work/2026-12-23/stage5_modgnn/sap_unblinded_results
"""

import argparse
import collections
import csv
import gzip
import json
import math
import random
import statistics
import tempfile
from pathlib import Path

T_CRIT_8_9875 = 2.75152360  # Exact two-sided 97.5% (Bonferroni 95% simultaneous for 2 contrasts), df=8
EQUIV_MARGIN = 0.50
SEEDS_ORDERED = [101, 103, 107, 109, 113, 127, 131, 137, 139]
MODELS_ALL = [
    "B0_ConstMedian",
    "B1_DoseSeq_Ridge",
    "B2_DoseSeqMod_Ridge",
    "B3_MLP_SeqMod",
    "B4_Pos1D_SeqMod",
    "M2_ModGNN_NoMod",
    "M3_ModGNN_NoCrossEdge",
    "M1_ModGNN_Full",
]


def midrank(xs):
    pairs = sorted(enumerate(xs), key=lambda p: p[1])
    ranks = [0.0] * len(xs)
    i = 0
    while i < len(pairs):
        j = i
        while j + 1 < len(pairs) and pairs[j + 1][1] == pairs[i][1]:
            j += 1
        r = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            ranks[pairs[k][0]] = r
        i = j + 1
    return ranks


def spearman_strict_na(x, y):
    """Return midrank Spearman or None (NA) if fewer than 3 items or either vector is constant."""
    if len(x) < 3:
        return None
    if len(set(x)) <= 1 or len(set(y)) <= 1:
        return None
    rx, ry = midrank(x), midrank(y)
    mx, my = sum(rx) / len(rx), sum(ry) / len(ry)
    vx = sum((a - mx) ** 2 for a in rx)
    vy = sum((b - my) ** 2 for b in ry)
    if vx <= 0.0 or vy <= 0.0:
        return None
    return sum((a - mx) * (b - my) for a, b in zip(rx, ry)) / math.sqrt(vx * vy)


def classify_four_region(lo: float, hi: float, delta: float = EQUIV_MARGIN) -> str:
    """SAP §14 strict inequalities on unrounded simultaneous bounds."""
    if not (math.isfinite(lo) and math.isfinite(hi)):
        return "NON_EVALUABLE"
    if hi < -delta:
        return "MATERIAL_SUPERIORITY"
    if lo > -delta and hi < delta:
        return "PRACTICAL_EQUIVALENCE"
    if lo > delta:
        return "MATERIAL_INFERIORITY"
    return "INCONCLUSIVE"


def quantile_type7(sorted_vals, p: float) -> float:
    n = len(sorted_vals)
    h = (n - 1) * p
    lo = int(math.floor(h))
    hi = min(n - 1, lo + 1)
    return sorted_vals[lo] + (h - lo) * (sorted_vals[hi] - sorted_vals[lo])


def load_oof_gz(path: Path):
    """Load OOF predictions into data[track][model][seed] = list of dicts."""
    data = collections.defaultdict(lambda: collections.defaultdict(lambda: collections.defaultdict(list)))
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8") as f:
        rd = csv.DictReader(f)
        for r in rd:
            data[r["track"]][r["model"]][int(r["seed"])].append({
                "fold": int(r["fold"]),
                "row_idx": int(r["row_idx"]),
                "row_id": r["row_id"],
                "family_id": r["family_id"],
                "cluster_id": r["cluster_id"],
                "y_true": float(r["y_true"]),
                "y_pred": float(r["y_pred"]),
            })
    # Sort every cell deterministically by row_idx
    for trk in data:
        for m in data[trk]:
            for sd in data[trk][m]:
                data[trk][m][sd].sort(key=lambda x: x["row_idx"])
    return data


def compute_base_weights(rows, mode: str):
    """Return normalized base row weights summing to 1.0."""
    n = len(rows)
    if mode == "row":
        return [1.0 / n] * n
    if mode == "family_macro":
        fam_cnt = collections.Counter(r["family_id"] for r in rows)
        G = len(fam_cnt)
        return [1.0 / (G * fam_cnt[r["family_id"]]) for r in rows]
    if mode == "cluster_macro":
        cl_cnt = collections.Counter(r["cluster_id"] for r in rows)
        C = len(cl_cnt)
        return [1.0 / (C * cl_cnt[r["cluster_id"]]) for r in rows]
    if mode == "track2_hier":
        # SAP §9: equal weight to represented families, then distinct clusters within family, then rows within cell
        fam_cls = collections.defaultdict(set)
        cell_cnt = collections.Counter()
        for r in rows:
            fam_cls[r["family_id"]].add(r["cluster_id"])
            cell_cnt[(r["family_id"], r["cluster_id"])] += 1
        G = len(fam_cls)
        return [
            1.0 / (G * len(fam_cls[r["family_id"]]) * cell_cnt[(r["family_id"], r["cluster_id"])])
            for r in rows
        ]
    raise ValueError(mode)


def concentration_diag(rows, weights, group_key: str):
    gw = collections.defaultdict(float)
    for r, w in zip(rows, weights):
        gw[r[group_key]] += w
    c_eff = 1.0 / sum(v * v for v in gw.values())
    max_share = max(gw.values())
    return {"n_groups": len(gw), "c_eff": round(c_eff, 3), "max_group_share": round(max_share, 5)}


def weighted_mae(rows, weights):
    return sum(w * abs(r["y_true"] - r["y_pred"]) for r, w in zip(rows, weights))


def run_sap_analysis(oof_path: Path, out_dir: Path, n_boot: int = 20000):
    import numpy as np

    out_dir.mkdir(parents=True, exist_ok=True)
    data = load_oof_gz(oof_path)
    ss = np.random.SeedSequence(20261224)
    child_seeds = ss.spawn(6)  # SAP §8: Track1 (group, seed, crossed), Track2 (group, seed, crossed)

    report = {"sap_version": "PRE_UNBLINDING_SAP_20261224.md", "t_crit_8_9875": T_CRIT_8_9875, "equiv_margin_pp": EQUIV_MARGIN, "tracks": {}}

    for t_idx, track in enumerate(["s5_leave_family", "s5_within_family_target"]):
        if track not in data:
            continue
        t_data = data[track]
        ref_model = "M1_ModGNN_Full" if "M1_ModGNN_Full" in t_data else next(iter(t_data.keys()))
        ref_seeds = sorted(t_data[ref_model].keys())
        ref_rows = t_data[ref_model][ref_seeds[0]]

        w_mode = "family_macro" if track == "s5_leave_family" else "track2_hier"
        w_primary = compute_base_weights(ref_rows, w_mode)
        w_row = compute_base_weights(ref_rows, "row")
        w_cluster = compute_base_weights(ref_rows, "cluster_macro")
        grp_field = "family_id" if track == "s5_leave_family" else "cluster_id"

        # Per-model descriptive summary (primary + secondary endpoints)
        model_summaries = {}
        for m in MODELS_ALL:
            if m not in t_data:
                continue
            m_seeds = sorted(t_data[m].keys())
            prim_maes, row_maes, cl_maes, medaes, pool_rhos, fold_rhos, n_def_folds = [], [], [], [], [], [], []
            for sd in m_seeds:
                rows = t_data[m][sd]
                prim_maes.append(weighted_mae(rows, w_primary))
                row_maes.append(weighted_mae(rows, w_row))
                cl_maes.append(weighted_mae(rows, w_cluster))
                aes = sorted(abs(r["y_true"] - r["y_pred"]) for r in rows)
                mid = len(aes) // 2
                medaes.append(aes[mid] if len(aes) % 2 == 1 else 0.5 * (aes[mid - 1] + aes[mid]))
                pr = spearman_strict_na([r["y_true"] for r in rows], [r["y_pred"] for r in rows])
                pool_rhos.append(pr)
                by_f = collections.defaultdict(list)
                for r in rows:
                    by_f[r["fold"]].append(r)
                fr_vals = []
                for f_id in sorted(by_f.keys()):
                    fr = spearman_strict_na([r["y_true"] for r in by_f[f_id]], [r["y_pred"] for r in by_f[f_id]])
                    if fr is not None:
                        fr_vals.append(fr)
                n_def_folds.append(len(fr_vals))
                fold_rhos.append(statistics.mean(fr_vals) if fr_vals else None)

            valid_pr = [v for v in pool_rhos if v is not None]
            valid_fr = [v for v in fold_rhos if v is not None]
            model_summaries[m] = {
                "n_seeds": len(m_seeds),
                "primary_mae_mean": statistics.mean(prim_maes),
                "primary_mae_sd": statistics.stdev(prim_maes) if len(prim_maes) > 1 else 0.0,
                "row_weighted_mae_mean": statistics.mean(row_maes),
                "cluster_macro_mae_mean": statistics.mean(cl_maes),
                "medae_mean": statistics.mean(medaes),
                "pooled_spearman_mean": statistics.mean(valid_pr) if valid_pr else "NA",
                "pooled_spearman_defined_runs": len(valid_pr),
                "within_fold_spearman_mean": statistics.mean(valid_fr) if valid_fr else "NA",
                "within_fold_spearman_defined_runs": len(valid_fr),
                "defined_folds_per_run": n_def_folds,
                "per_seed_primary_mae": {str(sd): v for sd, v in zip(m_seeds, prim_maes)},
            }

        # Confirmatory paired t-intervals (SAP §6-§7 & §14) on M1-B4 and M1-M3 (plus secondary M1-M2, M1-B3)
        contrasts_out = {}
        contrast_pairs = [
            ("M1_minus_B4", "M1_ModGNN_Full", "B4_Pos1D_SeqMod", True),
            ("M1_minus_M3", "M1_ModGNN_Full", "M3_ModGNN_NoCrossEdge", True),
            ("M1_minus_M2", "M1_ModGNN_Full", "M2_ModGNN_NoMod", False),
            ("M1_minus_B3", "M1_ModGNN_Full", "B3_MLP_SeqMod", False),
            ("B4_minus_B3", "B4_Pos1D_SeqMod", "B3_MLP_SeqMod", False),
        ]

        # Pre-group rows by canonical group ID for fast vectorized 20,000-draw bootstrap (SAP §8)
        grp_ids = sorted({r[grp_field] for r in ref_rows})
        g2i = {g: i for i, g in enumerate(grp_ids)}
        G = len(grp_ids)
        grp_idx_arr = np.array([g2i[r[grp_field]] for r in ref_rows], dtype=np.int64)
        w_prim_arr = np.array(w_primary, dtype=np.float64)
        grp_w_sum = np.bincount(grp_idx_arr, weights=w_prim_arr, minlength=G)

        # Draw exact SAP §8 bootstrap indices ONCE per track (shared across all contrasts!)
        rng_g = np.random.Generator(np.random.PCG64(child_seeds[t_idx * 3 + 0]))
        rng_s = np.random.Generator(np.random.PCG64(child_seeds[t_idx * 3 + 1]))
        rng_c = np.random.Generator(np.random.PCG64(child_seeds[t_idx * 3 + 2]))
        S_n = len(ref_seeds)

        # Pre-generate the EXACT shared (W_g, V_s) draws for this track (20,000 draws; SAP §8 group before seed!)
        W_group_only = np.zeros((n_boot, G), dtype=np.float64)
        W_crossed = np.zeros((n_boot, G), dtype=np.float64)
        V_seed_only = np.zeros((n_boot, S_n), dtype=np.float64)
        V_crossed = np.zeros((n_boot, S_n), dtype=np.float64)
        for b in range(n_boot):
            ig = rng_g.integers(0, G, size=G)
            W_group_only[b] = np.bincount(ig, minlength=G)
            is_ = rng_s.integers(0, S_n, size=S_n)
            V_seed_only[b] = np.bincount(is_, minlength=S_n)
            # Crossed: sample group axis BEFORE seed axis (SAP §8 exact order!)
            igc = rng_c.integers(0, G, size=G)
            isc = rng_c.integers(0, S_n, size=S_n)
            W_crossed[b] = np.bincount(igc, minlength=G)
            V_crossed[b] = np.bincount(isc, minlength=S_n)

        denom_g_only = W_group_only @ grp_w_sum
        denom_crossed = W_crossed @ grp_w_sum

        # Precompute largest cluster ID and per-family / per-cluster row indices for SAP §8 deletion checks
        cl_counts = collections.Counter(r["cluster_id"] for r in ref_rows)
        largest_cl = max(cl_counts.keys(), key=lambda c: (cl_counts[c], c))
        keep_no_max_cl = [i for i, r in enumerate(ref_rows) if r["cluster_id"] != largest_cl]
        w_no_max_cl = compute_base_weights([ref_rows[i] for i in keep_no_max_cl], w_mode)

        for cname, ma, mb, is_conf in contrast_pairs:
            if ma not in t_data or mb not in t_data:
                continue
            common_seeds = [sd for sd in SEEDS_ORDERED if sd in t_data[ma] and sd in t_data[mb]]
            if len(common_seeds) < 2:
                continue
            diffs = []
            diffs_row = []
            diffs_cl = []
            diffs_no_max_cl = []
            a_mat = np.zeros((len(common_seeds), G), dtype=np.float64)
            for s_i, sd in enumerate(common_seeds):
                ra, rb = t_data[ma][sd], t_data[mb][sd]
                diffs.append(weighted_mae(ra, w_primary) - weighted_mae(rb, w_primary))
                diffs_row.append(weighted_mae(ra, w_row) - weighted_mae(rb, w_row))
                diffs_cl.append(weighted_mae(ra, w_cluster) - weighted_mae(rb, w_cluster))
                diffs_no_max_cl.append(
                    weighted_mae([ra[i] for i in keep_no_max_cl], w_no_max_cl)
                    - weighted_mae([rb[i] for i in keep_no_max_cl], w_no_max_cl)
                )
                ae_diff = np.array([abs(x["y_true"] - x["y_pred"]) - abs(y["y_true"] - y["y_pred"]) for x, y in zip(ra, rb)], dtype=np.float64)
                a_mat[s_i] = np.bincount(grp_idx_arr, weights=w_prim_arr * ae_diff, minlength=G)

            d_bar = statistics.mean(diffs)
            s_d = statistics.stdev(diffs)
            if len(common_seeds) == 9 and s_d > 0.0:
                hw = T_CRIT_8_9875 * s_d / math.sqrt(len(common_seeds))
                lo, hi = d_bar - hw, d_bar + hw
                verdict = classify_four_region(lo, hi) if (is_conf and track == "s5_leave_family") else "SECONDARY_OR_DESCRIPTIVE"
            else:
                lo, hi, verdict = float("nan"), float("nan"), "NON_EVALUABLE"

            # Leave-one-seed-out & leave-one-group-out ranges (SAP §7 & §8)
            loso_means = [
                statistics.mean(diffs[k] for k in range(len(diffs)) if k != j)
                for j in range(len(diffs))
            ]
            grp_mean_a = a_mat.mean(axis=0)
            tot_a = float(grp_mean_a.sum())
            logo_means = [
                (tot_a - float(grp_mean_a[g_i])) / (1.0 - float(grp_w_sum[g_i]))
                for g_i in range(G) if (1.0 - float(grp_w_sum[g_i])) > 1e-12
            ]

            # SAP §8 fixed-prediction 20,000-draw sensitivity intervals (suppress if < 19,000 valid draws)
            sens_cis = {}
            min_valid = int(0.95 * n_boot)
            if len(common_seeds) == S_n:
                d_g = (W_group_only @ grp_mean_a) / denom_g_only
                d_s = (V_seed_only @ np.array(diffs)) / S_n
                d_c = ((V_crossed @ a_mat) * W_crossed).sum(axis=1) / (S_n * denom_crossed)
                for k_lbl, arr in [("group_only", d_g), ("seed_only", d_s), ("crossed", d_c)]:
                    fin = np.sort(arr[np.isfinite(arr)])
                    if len(fin) >= min_valid:
                        sens_cis[k_lbl] = [
                            float(quantile_type7(fin, 0.025)),
                            float(quantile_type7(fin, 0.975)),
                        ]
                    else:
                        sens_cis[k_lbl] = f"SUPPRESSED (valid={len(fin)}/{n_boot})"

            contrasts_out[cname] = {
                "confirmatory": bool(is_conf and track == "s5_leave_family"),
                "n_paired_seeds": len(common_seeds),
                "mean_diff_pp": d_bar,
                "empirical_sd_pp": s_d,
                "simultaneous_95_ci_lo_pp": lo,
                "simultaneous_95_ci_hi_pp": hi,
                "four_region_verdict": verdict,
                "row_weighted_mean_diff_pp": statistics.mean(diffs_row),
                "cluster_macro_mean_diff_pp": statistics.mean(diffs_cl),
                "drop_largest_cluster_mean_diff_pp": statistics.mean(diffs_no_max_cl),
                "largest_cluster_id": largest_cl,
                "per_seed_diffs_pp": {str(sd): v for sd, v in zip(common_seeds, diffs)},
                "leave_one_seed_out_range_pp": [min(loso_means), max(loso_means)],
                "leave_one_group_out_range_pp": [min(logo_means), max(logo_means)] if logo_means else [],
                "sensitivity_20k_boot_95_ci": sens_cis,
            }

        report["tracks"][track] = {
            "primary_weighting": w_mode,
            "concentration": {
                "primary_by_family": concentration_diag(ref_rows, w_primary, "family_id"),
                "row_weighted_by_family": concentration_diag(ref_rows, w_row, "family_id"),
                "row_weighted_by_cluster": concentration_diag(ref_rows, w_row, "cluster_id"),
            },
            "models": model_summaries,
            "contrasts": contrasts_out,
        }

    out_json = out_dir / "sap_unblinded_analysis.json"
    out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    # Also write clean Markdown summary table for immediate inspection & paper transfer
    md_lines = [
        "# ASTRA 6.3 Pre-Unblinding SAP Unblinded Summary",
        "",
        f"- Primary critical value: `t_{{8, 0.9875}} = {T_CRIT_8_9875}` (Bonferroni simultaneous 95% across 2 Track 1 contrasts)",
        f"- Symmetric practical equivalence margin: `±{EQUIV_MARGIN:.2f} pp`",
        "",
    ]
    for trk, td in report["tracks"].items():
        md_lines.append(f"## Track: `{trk}` (Primary weighting: `{td['primary_weighting']}`)")
        md_lines.append("")
        md_lines.append("| Model | Seeds | Primary MAE ± SD | Row-W MAE | MedAE | Pooled ρ | Within-Fold ρ |")
        md_lines.append("|---|---:|---:|---:|---:|---:|---:|")
        for m, ms in td["models"].items():
            pr_s = f"{ms['pooled_spearman_mean']:+.4f}" if isinstance(ms["pooled_spearman_mean"], float) else str(ms["pooled_spearman_mean"])
            fr_s = f"{ms['within_fold_spearman_mean']:+.4f}" if isinstance(ms["within_fold_spearman_mean"], float) else str(ms["within_fold_spearman_mean"])
            md_lines.append(
                f"| `{m}` | {ms['n_seeds']} | {ms['primary_mae_mean']:.4f} ± {ms['primary_mae_sd']:.4f} | "
                f"{ms['row_weighted_mae_mean']:.4f} | {ms['medae_mean']:.4f} | {pr_s} | {fr_s} |"
            )
        md_lines.append("")
        md_lines.append("| Contrast | Confirmatory | Mean Δ (pp) | SD (pp) | Simultaneous 95% CI | Four-Region Verdict | 20k Crossed Boot 95% CI |")
        md_lines.append("|---|---|---:|---:|---|---|---|")
        for cn, cs in td["contrasts"].items():
            ci_s = f"[{cs['simultaneous_95_ci_lo_pp']:+.4f}, {cs['simultaneous_95_ci_hi_pp']:+.4f}]" if math.isfinite(cs["simultaneous_95_ci_lo_pp"]) else "NA"
            bc = cs["sensitivity_20k_boot_95_ci"].get("crossed", "NA")
            bc_s = f"[{bc[0]:+.4f}, {bc[1]:+.4f}]" if isinstance(bc, list) else str(bc)
            md_lines.append(
                f"| `{cn}` | {cs['confirmatory']} | {cs['mean_diff_pp']:+.4f} | {cs['empirical_sd_pp']:.4f} | "
                f"{ci_s} | **{cs['four_region_verdict']}** | {bc_s} |"
            )
        md_lines.append("")
    out_md = out_dir / "sap_unblinded_summary.md"
    out_md.write_text("\n".join(md_lines), encoding="utf-8")
    print("\n".join(md_lines))
    print(f"[SAVED] {out_json}")
    print(f"[SAVED] {out_md}")
    return report


def run_self_test():
    rng = random.Random(123)
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        oof = td_p / "syn_oof.csv.gz"
        with gzip.open(oof, "wt", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["track", "fold", "seed", "model", "row_idx", "row_id", "family_id", "cluster_id", "y_true", "y_pred"])
            for trk in ["s5_leave_family", "s5_within_family_target"]:
                for m in ["B0_ConstMedian", "B3_MLP_SeqMod", "B4_Pos1D_SeqMod", "M2_ModGNN_NoMod", "M3_ModGNN_NoCrossEdge", "M1_ModGNN_Full"]:
                    seeds = [0] if m == "B0_ConstMedian" else SEEDS_ORDERED
                    for sd in seeds:
                        for i in range(90):
                            fam = f"FAM_{(i % 9) + 1:02d}"
                            cl = f"KM15_{(i % 15) + 1:05d}"
                            fold = i % 5
                            yt = 20.0 + (i % 60)
                            if m == "B0_ConstMedian":
                                yp = 50.0 + fold  # constant within fold!
                            else:
                                noise = 10.0 if m == "M1_ModGNN_Full" else 10.1
                                yp = yt + rng.gauss(0.0, noise)
                            w.writerow([trk, fold, sd, m, i, f"R{i}", fam, cl, f"{yt:.4f}", f"{yp:.4f}"])
        rep = run_sap_analysis(oof, td_p / "out", n_boot=500)
        b0_fr = rep["tracks"]["s5_leave_family"]["models"]["B0_ConstMedian"]["within_fold_spearman_mean"]
        assert b0_fr == "NA", f"Expected B0 within-fold Spearman NA, got {b0_fr}"
        c1 = rep["tracks"]["s5_leave_family"]["contrasts"]["M1_minus_B4"]
        assert c1["confirmatory"] is True and c1["n_paired_seeds"] == 9
        print(f"[SELF-TEST PASSED] B0 within_fold_spearman={b0_fr} | M1-B4 verdict={c1['four_region_verdict']} | CI=[{c1['simultaneous_95_ci_lo_pp']:+.3f}, {c1['simultaneous_95_ci_hi_pp']:+.3f}]")


def main():
    ap = argparse.ArgumentParser(description="Pre-unblinding frozen ASTRA 6.3 SAP evaluator")
    ap.add_argument("--oof-csv", type=str, default="")
    ap.add_argument("--out-dir", type=str, default="sap_unblinded_results")
    ap.add_argument("--n-boot", type=int, default=20000)
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        run_self_test()
        return
    run_sap_analysis(Path(args.oof_csv), Path(args.out_dir), n_boot=args.n_boot)


if __name__ == "__main__":
    main()
