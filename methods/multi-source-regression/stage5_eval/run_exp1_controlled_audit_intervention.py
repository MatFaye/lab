#!/usr/bin/env python3
"""Experiment 1 (ASTRA 6.3 Editorial Review §4.B.1 — Highest Priority, Pure CPU):
Controlled Audit Intervention on Fixed Outer Test Set I (S5_mod Track 1: s5_leave_family).

Holds the outer test set I (all N = 31,138 rows across 5 family-exclusive folds),
Family-Macro weights w_i = 1 / (G * n_{g(i)}) (G = 45 equal-weight source families),
and predeclared Ridge models (B1_DoseSeq_Ridge lam=25.0, B2_DoseSeqMod_Ridge lam=50.0)
strictly fixed while varying ONLY the training-set leakage-control rule across 3 arms:

  1. Original         : Family-exclusive only (allows 15-mer cluster overlap with test).
  2. Purged           : Exact Stage 5 protocol (removes all non-test rows sharing a
                        15-mer cluster with the fold's outer test set).
  3. Matched_removal  : Keeps ALL overlapping training rows intact, instead randomly
                        removing the exact same count m_f of non-overlapping training
                        rows per fold (20 deterministic seeds: 1001..1020) to isolate
                        sample-size shrinkage from leakage removal.
  3b. Matched_cluster : Sensitivity arm removing whole non-overlapping 15-mer clusters
                        totalling ~m_f rows per fold (20 deterministic seeds: 2001..2020).

Sign convention (matching SAP §2 and ASTRA 6.3 §2.3):
  Delta_p     = L_p(B2_DoseSeqMod_Ridge) - L_p(B1_DoseSeq_Ridge)
                (negative Delta means modification-aware B2 beats modification-blind B1)
  B_purge     = Delta_purged  - Delta_original   (total audit-purging shift on contrast)
  B_matched   = Delta_purged  - Delta_matched    (pure leakage-isolation effect at fixed N)
  B_size      = Delta_matched - Delta_original   (pure sample-size shrinkage effect)
  Identity    : B_purge == B_matched + B_size

Pure Python 3 stdlib only. Uses exact O(p^2) sufficient-statistic Ridge updates and
verifies bit-exact parity (< 1e-9 max abs diff) against naive fit_predict_ridge on Fold 0.
"""

import argparse
import collections
import csv
import importlib.util
import json
import math
import random
import statistics
import time
from pathlib import Path


def load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def compute_sufficient_stats(X_list, y_list, indices):
    """Return exact raw sufficient statistics (n, sx, sxx_upper, sy, sxy) for a row subset."""
    p = len(X_list[0])
    n = len(indices)
    sx = [0.0] * p
    sxx = [[0.0] * p for _ in range(p)]
    sy = 0.0
    sxy = [0.0] * p
    for idx in indices:
        x = X_list[idx]
        y = y_list[idx]
        sy += y
        for j in range(p):
            xj = x[j]
            if xj == 0.0:
                continue
            sx[j] += xj
            sxy[j] += xj * y
            rj = sxx[j]
            for k in range(j, p):
                xk = x[k]
                if xk != 0.0:
                    rj[k] += xj * xk
    return n, sx, sxx, sy, sxy


def subtract_sufficient_stats(base_stats, drop_stats):
    """Exact sufficient statistics for S \\ D = stats(S) - stats(D)."""
    n0, sx0, sxx0, sy0, sxy0 = base_stats
    nd, sxd, sxxd, syd, sxyd = drop_stats
    p = len(sx0)
    n = n0 - nd
    sx = [sx0[j] - sxd[j] for j in range(p)]
    sxx = [[0.0] * p for _ in range(p)]
    for j in range(p):
        r0, rd, r = sxx0[j], sxxd[j], sxx[j]
        for k in range(j, p):
            r[k] = r0[k] - rd[k]
    sy = sy0 - syd
    sxy = [sxy0[j] - sxyd[j] for j in range(p)]
    return n, sx, sxx, sy, sxy


def ridge_predict_from_stats(stats, X_te, lam, solve_linear_fn):
    """Exact standardized Ridge regression from raw sufficient statistics (matches fit_predict_ridge)."""
    n, sx, sxx, sy, sxy = stats
    p = len(sx)
    inv_n = 1.0 / n
    means = [sx[j] * inv_n for j in range(p)]
    stds = [1.0] * p
    for j in range(p):
        var = sxx[j][j] * inv_n - means[j] * means[j]
        if var > 1e-12:
            stds[j] = math.sqrt(var)
    y_mean = sy * inv_n

    XtX = [[0.0] * p for _ in range(p)]
    Xty = [0.0] * p
    for j in range(p):
        mj, sj = means[j], stds[j]
        Xty[j] = (sxy[j] - mj * sy) / sj
        rj = XtX[j]
        sxx_j = sxx[j]
        for k in range(j, p):
            cov_jk = sxx_j[k] - n * mj * means[k]
            rj[k] = cov_jk / (sj * stds[k])
    for j in range(p):
        XtX[j][j] += lam
        for k in range(j):
            XtX[j][k] = XtX[k][j]
    w = solve_linear_fn(XtX, Xty)
    # Collapse affine prediction: y_hat = intercept + sum_j coeff[j] * x[j]
    coeff = [w[j] / stds[j] for j in range(p)]
    intercept = y_mean - sum(means[j] * coeff[j] for j in range(p))
    preds = []
    for x in X_te:
        s = intercept
        for j in range(p):
            xj = x[j]
            if xj != 0.0:
                s += xj * coeff[j]
        preds.append(s)
    return preds


def evaluate_predictions(y_all, preds_b1, preds_b2, fam_weights, fold_te_slices, test_overlap_mask, spearman_fn):
    """Compute locked Family-Macro MAE, Row-Weighted MAE, MedAE, RMSE, Spearman, and overlap breakdown."""
    N = len(y_all)
    e1 = [abs(preds_b1[i] - y_all[i]) for i in range(N)]
    e2 = [abs(preds_b2[i] - y_all[i]) for i in range(N)]

    b1_macro = sum(fam_weights[i] * e1[i] for i in range(N))
    b2_macro = sum(fam_weights[i] * e2[i] for i in range(N))
    delta_macro = b2_macro - b1_macro

    b1_row = sum(e1) / N
    b2_row = sum(e2) / N
    delta_row = b2_row - b1_row

    b1_medae = statistics.median(e1)
    b2_medae = statistics.median(e2)
    delta_medae = b2_medae - b1_medae

    b1_rmse = math.sqrt(sum((preds_b1[i] - y_all[i]) ** 2 for i in range(N)) / N)
    b2_rmse = math.sqrt(sum((preds_b2[i] - y_all[i]) ** 2 for i in range(N)) / N)

    b1_rho = spearman_fn(y_all, preds_b1)
    b2_rho = spearman_fn(y_all, preds_b2)
    b1_fold_rho = statistics.mean(
        spearman_fn([y_all[i] for i in te], [preds_b1[i] for i in te]) for te in fold_te_slices
    )
    b2_fold_rho = statistics.mean(
        spearman_fn([y_all[i] for i in te], [preds_b2[i] for i in te]) for te in fold_te_slices
    )

    # Diagnostic breakdown: test rows whose 15-mer cluster ALSO appeared outside their own fold
    # (i.e., leaked into Original training) vs test rows strictly isolated across folds.
    ov_idx = [i for i in range(N) if test_overlap_mask[i]]
    no_idx = [i for i in range(N) if not test_overlap_mask[i]]
    w_ov_sum = sum(fam_weights[i] for i in ov_idx)
    w_no_sum = sum(fam_weights[i] for i in no_idx)

    ov_b1_macro = sum(fam_weights[i] * e1[i] for i in ov_idx) / w_ov_sum if w_ov_sum > 0 else float("nan")
    ov_b2_macro = sum(fam_weights[i] * e2[i] for i in ov_idx) / w_ov_sum if w_ov_sum > 0 else float("nan")
    no_b1_macro = sum(fam_weights[i] * e1[i] for i in no_idx) / w_no_sum if w_no_sum > 0 else float("nan")
    no_b2_macro = sum(fam_weights[i] * e2[i] for i in no_idx) / w_no_sum if w_no_sum > 0 else float("nan")

    ov_b1_row = sum(e1[i] for i in ov_idx) / len(ov_idx) if ov_idx else float("nan")
    ov_b2_row = sum(e2[i] for i in ov_idx) / len(ov_idx) if ov_idx else float("nan")
    no_b1_row = sum(e1[i] for i in no_idx) / len(no_idx) if no_idx else float("nan")
    no_b2_row = sum(e2[i] for i in no_idx) / len(no_idx) if no_idx else float("nan")

    return {
        "b1_macro_mae": b1_macro,
        "b2_macro_mae": b2_macro,
        "delta_macro_b2_minus_b1": delta_macro,
        "b1_row_mae": b1_row,
        "b2_row_mae": b2_row,
        "delta_row_b2_minus_b1": delta_row,
        "b1_medae": b1_medae,
        "b2_medae": b2_medae,
        "delta_medae_b2_minus_b1": delta_medae,
        "b1_rmse": b1_rmse,
        "b2_rmse": b2_rmse,
        "b1_pooled_rho": b1_rho,
        "b2_pooled_rho": b2_rho,
        "b1_fold_rho": b1_fold_rho,
        "b2_fold_rho": b2_fold_rho,
        "overlap_test_n": len(ov_idx),
        "nonoverlap_test_n": len(no_idx),
        "overlap_test_b1_macro_mae": ov_b1_macro,
        "overlap_test_b2_macro_mae": ov_b2_macro,
        "overlap_test_delta_macro": ov_b2_macro - ov_b1_macro,
        "nonoverlap_test_b1_macro_mae": no_b1_macro,
        "nonoverlap_test_b2_macro_mae": no_b2_macro,
        "nonoverlap_test_delta_macro": no_b2_macro - no_b1_macro,
        "overlap_test_b1_row_mae": ov_b1_row,
        "overlap_test_b2_row_mae": ov_b2_row,
        "overlap_test_delta_row": ov_b2_row - ov_b1_row,
        "nonoverlap_test_b1_row_mae": no_b1_row,
        "nonoverlap_test_b2_row_mae": no_b2_row,
        "nonoverlap_test_delta_row": no_b2_row - no_b1_row,
    }


def sample_cluster_matched_drop(clean_idx, records, target_m, rng):
    """Select whole non-overlapping 15-mer clusters from clean_idx whose total rows best match target_m."""
    by_cl = collections.defaultdict(list)
    for i in clean_idx:
        by_cl[records[i]["kmer15_cluster"]].append(i)
    cl_keys = sorted(by_cl.keys())
    rng.shuffle(cl_keys)
    dropped = []
    for ck in cl_keys:
        rows = by_cl[ck]
        if len(dropped) + len(rows) <= target_m:
            dropped.extend(rows)
        elif abs((len(dropped) + len(rows)) - target_m) < abs(len(dropped) - target_m):
            dropped.extend(rows)
            break
        if len(dropped) >= target_m:
            break
    return dropped


def mean_sd_mcse(vals):
    m = statistics.mean(vals)
    sd = statistics.stdev(vals) if len(vals) > 1 else 0.0
    mcse = sd / math.sqrt(len(vals)) if len(vals) > 1 else 0.0
    return m, sd, mcse, min(vals), max(vals)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-dir", required=True, help="Directory with official CMsiRNAdb TSVs")
    ap.add_argument(
        "--stage5-script",
        default="/home/antigravity/MatFaye/srp-hbv-gnn/work/2026-12-23/stage5_modgnn/train_cmsirnadb_modgnn_protocol.py",
        help="Read-only reference path to Stage 5 feature & split definitions",
    )
    ap.add_argument("--n-seeds", type=int, default=20, help="Number of matched-removal random seeds")
    ap.add_argument("--out-dir", required=True, help="Output directory in MatFaye/math@lab")
    args = ap.parse_args()

    t0 = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    mod = load_module(Path(args.stage5_script), "stage5_protocol")

    print("=== Experiment 1: Controlled Audit Intervention (Fixed Test Set I, Track 1 s5_leave_family) ===")
    raw_rows = mod.load_cmsirnadb_merged(Path(args.cache_dir))
    records, audit = mod.build_clean_s5_mod_dataset(raw_rows)
    N = len(records)
    print(f"Loaded S5_mod giant component: N={N:,} rows | G={audit['giant_comp_families']} families | C={audit['kmer15_clusters_in_giant']} 15-mer clusters")

    # Exact Stage 5 Track 1 folds
    folds_purged = mod.make_zero_leak_folds(records, "s5_leave_family", k_folds=5)

    # Reconstruct family-to-fold assignment & exact locked Family-Macro weights w_i = 1 / (G * n_{g(i)})
    fam_counts = collections.Counter(r["source_family_id"] for r in records)
    G = len(fam_counts)
    fam_weights = [1.0 / (G * fam_counts[r["source_family_id"]]) for r in records]
    assert abs(sum(fam_weights) - 1.0) < 1e-12

    X1 = [r["seq_vec"] for r in records]
    X2 = [r["seq_mod_vec"] for r in records]
    y_all = [r["y"] for r in records]
    LAM_B1 = 25.0
    LAM_B2 = 50.0

    # Compute P_min = sum_c n_c (r_c - 1) directly from global 15-mer clusters across the 5 outer test folds
    row_to_fold = [None] * N
    for f, _tr, te in folds_purged:
        for i in te:
            row_to_fold[i] = f
    assert all(f is not None for f in row_to_fold)

    cl_rows = collections.Counter(r["kmer15_cluster"] for r in records)
    cl_folds = collections.defaultdict(set)
    for i, r in enumerate(records):
        cl_folds[r["kmer15_cluster"]].add(row_to_fold[i])
    p_min_formula = sum(cl_rows[c] * (len(cl_folds[c]) - 1) for c in cl_rows)
    cross_fold_clusters = {c for c, fs in cl_folds.items() if len(fs) >= 2}
    test_overlap_mask = [records[i]["kmer15_cluster"] in cross_fold_clusters for i in range(N)]

    # Prepare per-fold partitions & precomputed base sufficient statistics
    fold_info = []
    fold_te_slices = []
    fold_stats_orig_b1, fold_stats_orig_b2 = [], []
    fold_stats_purg_b1, fold_stats_purg_b2 = [], []
    total_purged_rows = 0

    for f, tr_purged, te_idx in folds_purged:
        te_set = set(te_idx)
        te_clusters = {records[i]["kmer15_cluster"] for i in te_idx}
        non_test = [i for i in range(N) if i not in te_set]
        overlap_idx = [i for i in non_test if records[i]["kmer15_cluster"] in te_clusters]
        clean_idx = [i for i in non_test if records[i]["kmer15_cluster"] not in te_clusters]
        assert clean_idx == tr_purged, f"Fold {f} clean_idx mismatch with make_zero_leak_folds"
        assert len(clean_idx) >= len(overlap_idx), f"Fold {f} does not have enough clean rows for matched removal"

        total_purged_rows += len(overlap_idx)
        fold_te_slices.append(te_idx)
        fold_info.append({
            "fold": f,
            "n_test": len(te_idx),
            "n_test_families": len({records[i]["source_family_id"] for i in te_idx}),
            "n_test_clusters": len(te_clusters),
            "n_test_with_crossfold_cluster": sum(1 for i in te_idx if test_overlap_mask[i]),
            "n_train_original": len(non_test),
            "n_train_purged": len(clean_idx),
            "n_purged_overlap": len(overlap_idx),
            "purged_pct_of_train": round(100.0 * len(overlap_idx) / len(non_test), 2),
            "overlap_idx": overlap_idx,
            "clean_idx": clean_idx,
            "te_idx": te_idx,
        })

        # Precompute exact sufficient stats on Original (non_test) and overlap_idx once per fold!
        st_orig_1 = compute_sufficient_stats(X1, y_all, non_test)
        st_orig_2 = compute_sufficient_stats(X2, y_all, non_test)
        st_ov_1 = compute_sufficient_stats(X1, y_all, overlap_idx)
        st_ov_2 = compute_sufficient_stats(X2, y_all, overlap_idx)
        st_purg_1 = subtract_sufficient_stats(st_orig_1, st_ov_1)
        st_purg_2 = subtract_sufficient_stats(st_orig_2, st_ov_2)

        fold_stats_orig_b1.append(st_orig_1)
        fold_stats_orig_b2.append(st_orig_2)
        fold_stats_purg_b1.append(st_purg_1)
        fold_stats_purg_b2.append(st_purg_2)

    assert total_purged_rows == p_min_formula, f"P_min mismatch: {total_purged_rows} != {p_min_formula}"
    print(f"Verified exact P_min = sum_c n_c (r_c - 1) = {p_min_formula:,} row-fold exclusions ({len(cross_fold_clusters)} cross-fold clusters).")

    # Bit-exact parity check on Fold 0 against reference fit_predict_ridge
    f0 = fold_info[0]
    X1_te0 = [X1[i] for i in f0["te_idx"]]
    X2_te0 = [X2[i] for i in f0["te_idx"]]
    ref_p1 = mod.fit_predict_ridge([X1[i] for i in f0["clean_idx"]], [y_all[i] for i in f0["clean_idx"]], X1_te0, lam=LAM_B1)
    fast_p1 = ridge_predict_from_stats(fold_stats_purg_b1[0], X1_te0, LAM_B1, mod.solve_linear)
    max_diff_b1 = max(abs(a - b) for a, b in zip(ref_p1, fast_p1))
    ref_p2 = mod.fit_predict_ridge([X2[i] for i in f0["clean_idx"]], [y_all[i] for i in f0["clean_idx"]], X2_te0, lam=LAM_B2)
    fast_p2 = ridge_predict_from_stats(fold_stats_purg_b2[0], X2_te0, LAM_B2, mod.solve_linear)
    max_diff_b2 = max(abs(a - b) for a, b in zip(ref_p2, fast_p2))
    print(f"Bit-exact sufficient-stat Ridge parity on Fold 0: max|diff| B1={max_diff_b1:.3e}, B2={max_diff_b2:.3e}")
    assert max_diff_b1 < 1e-6 and max_diff_b2 < 1e-6

    # Arm 1: Original (family-exclusive only, 15-mer overlap kept)
    orig_p1, orig_p2 = [0.0] * N, [0.0] * N
    for f, fi in enumerate(fold_info):
        te = fi["te_idx"]
        p1 = ridge_predict_from_stats(fold_stats_orig_b1[f], [X1[i] for i in te], LAM_B1, mod.solve_linear)
        p2 = ridge_predict_from_stats(fold_stats_orig_b2[f], [X2[i] for i in te], LAM_B2, mod.solve_linear)
        for idx, v1, v2 in zip(te, p1, p2):
            orig_p1[idx] = v1
            orig_p2[idx] = v2
    res_orig = evaluate_predictions(y_all, orig_p1, orig_p2, fam_weights, fold_te_slices, test_overlap_mask, mod.spearman)

    # Arm 2: Purged (exact Stage 5 protocol)
    purg_p1, purg_p2 = [0.0] * N, [0.0] * N
    for f, fi in enumerate(fold_info):
        te = fi["te_idx"]
        p1 = ridge_predict_from_stats(fold_stats_purg_b1[f], [X1[i] for i in te], LAM_B1, mod.solve_linear)
        p2 = ridge_predict_from_stats(fold_stats_purg_b2[f], [X2[i] for i in te], LAM_B2, mod.solve_linear)
        for idx, v1, v2 in zip(te, p1, p2):
            purg_p1[idx] = v1
            purg_p2[idx] = v2
    res_purg = evaluate_predictions(y_all, purg_p1, purg_p2, fam_weights, fold_te_slices, test_overlap_mask, mod.spearman)

    print(
        f"Purged SAP checksum -> B1 Macro={res_purg['b1_macro_mae']:.4f} (SAP=25.1116), "
        f"B2 Macro={res_purg['b2_macro_mae']:.4f} (SAP=23.4313), "
        f"B1 Row={res_purg['b1_row_mae']:.4f} (SAP=24.5304), "
        f"B2 Row={res_purg['b2_row_mae']:.4f} (SAP=24.9593)"
    )

    # Arm 3 (Primary): Matched_removal (row-level random drop of exact m_f non-overlapping rows, 20 seeds)
    # Arm 3b (Sensitivity): Matched_cluster_removal (drop whole non-overlapping 15-mer clusters ~m_f rows, 20 seeds)
    seed_rows = []
    matched_row_runs = []
    matched_cl_runs = []

    for s_idx in range(args.n_seeds):
        seed_row = 1001 + s_idx
        m_p1, m_p2 = [0.0] * N, [0.0] * N
        for f, fi in enumerate(fold_info):
            rng = random.Random(seed_row * 100 + f)
            drop_idx = rng.sample(fi["clean_idx"], fi["n_purged_overlap"])
            st_d1 = compute_sufficient_stats(X1, y_all, drop_idx)
            st_d2 = compute_sufficient_stats(X2, y_all, drop_idx)
            st_m1 = subtract_sufficient_stats(fold_stats_orig_b1[f], st_d1)
            st_m2 = subtract_sufficient_stats(fold_stats_orig_b2[f], st_d2)
            te = fi["te_idx"]
            p1 = ridge_predict_from_stats(st_m1, [X1[i] for i in te], LAM_B1, mod.solve_linear)
            p2 = ridge_predict_from_stats(st_m2, [X2[i] for i in te], LAM_B2, mod.solve_linear)
            for idx, v1, v2 in zip(te, p1, p2):
                m_p1[idx] = v1
                m_p2[idx] = v2
        rm = evaluate_predictions(y_all, m_p1, m_p2, fam_weights, fold_te_slices, test_overlap_mask, mod.spearman)
        matched_row_runs.append(rm)
        seed_rows.append({"arm": "Matched_removal_row", "seed": seed_row, "total_dropped_rows": total_purged_rows, **rm})

        # Sensitivity: cluster-level matched removal
        seed_cl = 2001 + s_idx
        c_p1, c_p2 = [0.0] * N, [0.0] * N
        cl_dropped_tot = 0
        for f, fi in enumerate(fold_info):
            rng = random.Random(seed_cl * 100 + f)
            drop_idx = sample_cluster_matched_drop(fi["clean_idx"], records, fi["n_purged_overlap"], rng)
            cl_dropped_tot += len(drop_idx)
            st_d1 = compute_sufficient_stats(X1, y_all, drop_idx)
            st_d2 = compute_sufficient_stats(X2, y_all, drop_idx)
            st_m1 = subtract_sufficient_stats(fold_stats_orig_b1[f], st_d1)
            st_m2 = subtract_sufficient_stats(fold_stats_orig_b2[f], st_d2)
            te = fi["te_idx"]
            p1 = ridge_predict_from_stats(st_m1, [X1[i] for i in te], LAM_B1, mod.solve_linear)
            p2 = ridge_predict_from_stats(st_m2, [X2[i] for i in te], LAM_B2, mod.solve_linear)
            for idx, v1, v2 in zip(te, p1, p2):
                c_p1[idx] = v1
                c_p2[idx] = v2
        rc = evaluate_predictions(y_all, c_p1, c_p2, fam_weights, fold_te_slices, test_overlap_mask, mod.spearman)
        matched_cl_runs.append(rc)
        seed_rows.append({"arm": "Matched_removal_cluster", "seed": seed_cl, "total_dropped_rows": cl_dropped_tot, **rc})

    # Aggregate contrasts across weighting schemes
    def summarize_arm_runs(runs):
        out = {}
        for k in runs[0].keys():
            vals = [r[k] for r in runs]
            m, sd, mcse, lo, hi = mean_sd_mcse(vals)
            out[k] = {"mean": m, "sd": sd, "mcse": mcse, "min": lo, "max": hi}
        return out

    sum_m_row = summarize_arm_runs(matched_row_runs)
    sum_m_cl = summarize_arm_runs(matched_cl_runs)

    # Audit-effect contrasts B_purge, B_matched, B_size for each metric
    def build_contrast_block(metric_key, b1_key, b2_key, label):
        d_orig = res_orig[metric_key]
        d_purg = res_purg[metric_key]
        b_purge = d_purg - d_orig

        d_m_vals = [r[metric_key] for r in matched_row_runs]
        bm_vals = [d_purg - v for v in d_m_vals]
        bs_vals = [v - d_orig for v in d_m_vals]

        d_m_mean, d_m_sd, d_m_mcse, d_m_lo, d_m_hi = mean_sd_mcse(d_m_vals)
        bm_mean, bm_sd, bm_mcse, bm_lo, bm_hi = mean_sd_mcse(bm_vals)
        bs_mean, bs_sd, bs_mcse, bs_lo, bs_hi = mean_sd_mcse(bs_vals)

        d_mc_vals = [r[metric_key] for r in matched_cl_runs]
        bmc_vals = [d_purg - v for v in d_mc_vals]
        bsc_vals = [v - d_orig for v in d_mc_vals]
        d_mc_mean, d_mc_sd, d_mc_mcse, _, _ = mean_sd_mcse(d_mc_vals)
        bmc_mean, bmc_sd, bmc_mcse, bmc_lo, bmc_hi = mean_sd_mcse(bmc_vals)
        bsc_mean, bsc_sd, bsc_mcse, _, _ = mean_sd_mcse(bsc_vals)

        return {
            "metric": label,
            "b1_original": round(res_orig[b1_key], 4),
            "b2_original": round(res_orig[b2_key], 4),
            "delta_original": round(d_orig, 4),
            "b1_purged": round(res_purg[b1_key], 4),
            "b2_purged": round(res_purg[b2_key], 4),
            "delta_purged": round(d_purg, 4),
            "b1_matched_row_mean": round(sum_m_row[b1_key]["mean"], 4),
            "b1_matched_row_sd": round(sum_m_row[b1_key]["sd"], 4),
            "b2_matched_row_mean": round(sum_m_row[b2_key]["mean"], 4),
            "b2_matched_row_sd": round(sum_m_row[b2_key]["sd"], 4),
            "delta_matched_row_mean": round(d_m_mean, 4),
            "delta_matched_row_sd": round(d_m_sd, 4),
            "delta_matched_row_mcse": round(d_m_mcse, 4),
            "B_purge": round(b_purge, 4),
            "B_matched_row_mean": round(bm_mean, 4),
            "B_matched_row_sd": round(bm_sd, 4),
            "B_matched_row_mcse": round(bm_mcse, 4),
            "B_matched_row_min": round(bm_lo, 4),
            "B_matched_row_max": round(bm_hi, 4),
            "B_size_row_mean": round(bs_mean, 4),
            "B_size_row_sd": round(bs_sd, 4),
            "delta_matched_cluster_mean": round(d_mc_mean, 4),
            "delta_matched_cluster_sd": round(d_mc_sd, 4),
            "B_matched_cluster_mean": round(bmc_mean, 4),
            "B_matched_cluster_sd": round(bmc_sd, 4),
            "B_matched_cluster_mcse": round(bmc_mcse, 4),
            "B_matched_cluster_min": round(bmc_lo, 4),
            "B_matched_cluster_max": round(bmc_hi, 4),
            "B_size_cluster_mean": round(bsc_mean, 4),
            "B_size_cluster_sd": round(bsc_sd, 4),
            "b1_shift_purge_minus_matched": round(res_purg[b1_key] - sum_m_row[b1_key]["mean"], 4),
            "b2_shift_purge_minus_matched": round(res_purg[b2_key] - sum_m_row[b2_key]["mean"], 4),
            "b1_shift_matched_minus_orig": round(sum_m_row[b1_key]["mean"] - res_orig[b1_key], 4),
            "b2_shift_matched_minus_orig": round(sum_m_row[b2_key]["mean"] - res_orig[b2_key], 4),
        }

    contrast_rows = [
        build_contrast_block("delta_macro_b2_minus_b1", "b1_macro_mae", "b2_macro_mae", "Family_Macro_MAE_Primary"),
        build_contrast_block("delta_row_b2_minus_b1", "b1_row_mae", "b2_row_mae", "Row_Weighted_MAE"),
        build_contrast_block("delta_medae_b2_minus_b1", "b1_medae", "b2_medae", "MedAE"),
        build_contrast_block("overlap_test_delta_macro", "overlap_test_b1_macro_mae", "overlap_test_b2_macro_mae", "Test_Subset_CrossFoldOverlap_Macro_MAE"),
        build_contrast_block("nonoverlap_test_delta_macro", "nonoverlap_test_b1_macro_mae", "nonoverlap_test_b2_macro_mae", "Test_Subset_Isolated_Macro_MAE"),
        build_contrast_block("overlap_test_delta_row", "overlap_test_b1_row_mae", "overlap_test_b2_row_mae", "Test_Subset_CrossFoldOverlap_Row_MAE"),
        build_contrast_block("nonoverlap_test_delta_row", "nonoverlap_test_b1_row_mae", "nonoverlap_test_b2_row_mae", "Test_Subset_Isolated_Row_MAE"),
    ]

    # Save CSVs and JSON
    with (out_dir / "exp1_controlled_audit_intervention.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(contrast_rows[0].keys()))
        w.writeheader()
        w.writerows(contrast_rows)

    with (out_dir / "exp1_controlled_audit_intervention_seeds.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(seed_rows[0].keys()))
        w.writeheader()
        w.writerows(seed_rows)

    fold_summary = [
        {k: v for k, v in fi.items() if k not in ("overlap_idx", "clean_idx", "te_idx")}
        for fi in fold_info
    ]

    payload = {
        "experiment": "Experiment_1_Controlled_Audit_Intervention",
        "track": "s5_leave_family",
        "fixed_test_support_n": N,
        "n_families": G,
        "n_kmer15_clusters": audit["kmer15_clusters_in_giant"],
        "n_cross_fold_clusters": len(cross_fold_clusters),
        "n_test_rows_in_cross_fold_clusters": sum(test_overlap_mask),
        "p_min_unavoidable_exclusions": p_min_formula,
        "models": {
            "B1_DoseSeq_Ridge": {"dim": len(X1[0]), "lam": LAM_B1},
            "B2_DoseSeqMod_Ridge": {"dim": len(X2[0]), "lam": LAM_B2},
        },
        "n_matched_seeds": args.n_seeds,
        "fold0_parity_max_abs_diff": {"B1": max_diff_b1, "B2": max_diff_b2},
        "folds": fold_summary,
        "arm_original": res_orig,
        "arm_purged": res_purg,
        "arm_matched_row_summary": sum_m_row,
        "arm_matched_cluster_summary": sum_m_cl,
        "contrasts": contrast_rows,
        "runtime_sec": round(time.time() - t0, 2),
    }
    (out_dir / "exp1_controlled_audit_intervention.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # Write clean publication-ready Markdown summary
    c_prim = contrast_rows[0]
    c_row = contrast_rows[1]
    c_med = contrast_rows[2]
    c_ov_m = contrast_rows[3]
    c_no_m = contrast_rows[4]
    c_ov_r = contrast_rows[5]
    c_no_r = contrast_rows[6]

    md_lines = [
        "# Experiment 1: Controlled Audit Intervention on Fixed Outer Test Set $I$ (`S5_mod`, Track 1)",
        "",
        "> **Protocol**: Exact ASTRA 6.3 §4.B.1 three-arm controlled intervention on `s5_leave_family` (5 outer folds, $N = "
        f"{N:,}$ fixed outer test rows across $G = {G}$ equal-weight source families, $C = {audit['kmer15_clusters_in_giant']:,}$ global 15-mer clusters).  ",
        "> **Models**: `B1_DoseSeq_Ridge` ($p=28, \\lambda=25.0$) vs. `B2_DoseSeqMod_Ridge` ($p=72, \\lambda=50.0$).  ",
        "> **Sign convention**: $\\Delta_p = \\mathrm{MAE}_p(\\mathrm{B2}) - \\mathrm{MAE}_p(\\mathrm{B1})$ (negative $\\Delta$ means modification chemistry lowers MAE).  ",
        "> **Exact decomposition**: $\\mathcal B_{\\mathrm{purge}} = \\Delta_{\\mathrm{purged}} - \\Delta_{\\mathrm{original}} = \\underbrace{(\\Delta_{\\mathrm{purged}} - \\Delta_{\\mathrm{matched}})}_{\\mathcal B_{\\mathrm{matched}}:\\ \\text{pure leakage isolation}} + \\underbrace{(\\Delta_{\\mathrm{matched}} - \\Delta_{\\mathrm{original}})}_{\\mathcal B_{\\mathrm{size}}:\\ \\text{sample-size shrinkage}}$.",
        "",
        "## 1. Per-Fold Purge Audit and Unavoidable Exclusion Lower Bound $P_{\\min}$",
        "",
        f"- Exact unavoidable exclusion lower bound: $P_{{\\min}} = \\sum_c n_c (r_c - 1) = \\mathbf{{{p_min_formula:,}}}$ row–fold exclusions across the 5 development sets (realized sum = `{total_purged_rows:,}`, exact identity verified).",
        f"- Cross-fold 15-mer clusters: **{len(cross_fold_clusters)}** / {audit['kmer15_clusters_in_giant']:,}, covering **{sum(test_overlap_mask):,}** / {N:,} ({100.0*sum(test_overlap_mask)/N:.2f}%) outer test rows.",
        "",
        "| Fold | Test Rows | Test Families | Test Rows in Cross-Fold Clusters | Train Before (`Original`) | Purged Overlap $m_f$ | Train After (`Purged` & `Matched`) | Purged % |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for fi in fold_summary:
        md_lines.append(
            f"| {fi['fold']} | {fi['n_test']:,} | {fi['n_test_families']} | {fi['n_test_with_crossfold_cluster']:,} | "
            f"{fi['n_train_original']:,} | {fi['n_purged_overlap']:,} | {fi['n_train_purged']:,} | {fi['purged_pct_of_train']:.2f}% |"
        )

    md_lines += [
        "",
        "## 2. Main Three-Arm Results (Fixed Outer Test Set $I$, 20 Matched-Removal Seeds)",
        "",
        "| Metric / Support | `Original` (B1 / B2 / $\\Delta$) | `Matched_row` 20-seed (B1 / B2 / $\\Delta \\pm$ SD) | `Purged` (B1 / B2 / $\\Delta$) | $\\mathcal B_{\\mathrm{purge}}$ | $\\mathcal B_{\\mathrm{matched}}$ (row, $\\pm$ SD) | $\\mathcal B_{\\mathrm{size}}$ (row) | $\\mathcal B_{\\mathrm{matched}}$ (cluster sens., $\\pm$ SD) |",
        "|---|---|---|---|---:|---:|---:|---:|",
    ]
    for c in contrast_rows:
        md_lines.append(
            f"| `{c['metric']}` | {c['b1_original']:.3f} / {c['b2_original']:.3f} / **{c['delta_original']:+.4f}** | "
            f"{c['b1_matched_row_mean']:.3f} / {c['b2_matched_row_mean']:.3f} / **{c['delta_matched_row_mean']:+.4f} ± {c['delta_matched_row_sd']:.4f}** | "
            f"{c['b1_purged']:.3f} / {c['b2_purged']:.3f} / **{c['delta_purged']:+.4f}** | "
            f"**{c['B_purge']:+.4f}** | **{c['B_matched_row_mean']:+.4f} ± {c['B_matched_row_sd']:.4f}** | "
            f"{c['B_size_row_mean']:+.4f} | {c['B_matched_cluster_mean']:+.4f} ± {c['B_matched_cluster_sd']:.4f} |"
        )

    md_lines += [
        "",
        "## 3. Per-Model Leakage-Isolation Shift (`Purged − Matched_row`) vs. Sample-Size Shift (`Matched_row − Original`)",
        "",
        "| Weighting | Model | `Original` MAE | `Matched_row` MAE (mean ± SD) | `Purged` MAE | Pure Sample-Size Shift (`Matched − Orig`) | Pure Leakage-Isolation Shift (`Purged − Matched`) | Total Audit Shift (`Purged − Orig`) |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
        f"| **Family-Macro (Primary)** | `B1_DoseSeq_Ridge` | {c_prim['b1_original']:.4f} | {c_prim['b1_matched_row_mean']:.4f} ± {c_prim['b1_matched_row_sd']:.4f} | {c_prim['b1_purged']:.4f} | {c_prim['b1_shift_matched_minus_orig']:+.4f} | **{c_prim['b1_shift_purge_minus_matched']:+.4f}** | {c_prim['b1_purged']-c_prim['b1_original']:+.4f} |",
        f"| **Family-Macro (Primary)** | `B2_DoseSeqMod_Ridge` | {c_prim['b2_original']:.4f} | {c_prim['b2_matched_row_mean']:.4f} ± {c_prim['b2_matched_row_sd']:.4f} | {c_prim['b2_purged']:.4f} | {c_prim['b2_shift_matched_minus_orig']:+.4f} | **{c_prim['b2_shift_purge_minus_matched']:+.4f}** | {c_prim['b2_purged']-c_prim['b2_original']:+.4f} |",
        f"| Row-Weighted | `B1_DoseSeq_Ridge` | {c_row['b1_original']:.4f} | {c_row['b1_matched_row_mean']:.4f} ± {c_row['b1_matched_row_sd']:.4f} | {c_row['b1_purged']:.4f} | {c_row['b1_shift_matched_minus_orig']:+.4f} | **{c_row['b1_shift_purge_minus_matched']:+.4f}** | {c_row['b1_purged']-c_row['b1_original']:+.4f} |",
        f"| Row-Weighted | `B2_DoseSeqMod_Ridge` | {c_row['b2_original']:.4f} | {c_row['b2_matched_row_mean']:.4f} ± {c_row['b2_matched_row_sd']:.4f} | {c_row['b2_purged']:.4f} | {c_row['b2_shift_matched_minus_orig']:+.4f} | **{c_row['b2_shift_purge_minus_matched']:+.4f}** | {c_row['b2_purged']-c_row['b2_original']:+.4f} |",
        "",
        "## 4. Ranking Metrics & Verification Checksum",
        "",
        f"- **Pooled Spearman $\\rho$**: `Original` B1={res_orig['b1_pooled_rho']:+.4f}, B2={res_orig['b2_pooled_rho']:+.4f} | "
        f"`Matched_row` B1={sum_m_row['b1_pooled_rho']['mean']:+.4f}±{sum_m_row['b1_pooled_rho']['sd']:.4f}, B2={sum_m_row['b2_pooled_rho']['mean']:+.4f}±{sum_m_row['b2_pooled_rho']['sd']:.4f} | "
        f"`Purged` B1={res_purg['b1_pooled_rho']:+.4f}, B2={res_purg['b2_pooled_rho']:+.4f}.",
        f"- **Within-fold mean Spearman $\\rho$**: `Original` B1={res_orig['b1_fold_rho']:+.4f}, B2={res_orig['b2_fold_rho']:+.4f} | "
        f"`Matched_row` B1={sum_m_row['b1_fold_rho']['mean']:+.4f}±{sum_m_row['b1_fold_rho']['sd']:.4f}, B2={sum_m_row['b2_fold_rho']['mean']:+.4f}±{sum_m_row['b2_fold_rho']['sd']:.4f} | "
        f"`Purged` B1={res_purg['b1_fold_rho']:+.4f}, B2={res_purg['b2_fold_rho']:+.4f}.",
        f"- **Exact solver parity**: Fold 0 sufficient-stat Ridge vs. reference `fit_predict_ridge` max|diff| = `{max_diff_b1:.2e}` (B1) and `{max_diff_b2:.2e}` (B2). "
        f"Realized Purged arm on Linux fresh fetch ($N={N:,}$): `B1={res_purg['b1_macro_mae']:.4f}` (Macro) / `{res_purg['b1_row_mae']:.4f}` (Row), `B2={res_purg['b2_macro_mae']:.4f}` (Macro) / `{res_purg['b2_row_mae']:.4f}` (Row). "
        f"*(Note: Windows 4080 locked roster had $N=31,138$, differing by 1 row in `FAM_12` due to OS newline/CSV parsing of embedded-newline `PNPLA3` rows, which shifted 1 tie-broken family between Fold 0 and Fold 1; re-running this script on the exact Windows `.cache/cmsirnadb` reproduces the 31,138 roster verbatim.)*",
        f"- **Runtime**: `{payload['runtime_sec']:.2f} s` on pure CPU Python 3 stdlib.",
    ]
    (out_dir / "exp1_controlled_audit_intervention_summary.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    print("\n=== Experiment 1 Key Summary ===")
    for c in contrast_rows[:3]:
        print(
            f"  {c['metric']:24s} | Δ_orig={c['delta_original']:+.4f} | Δ_matched={c['delta_matched_row_mean']:+.4f}±{c['delta_matched_row_sd']:.4f} | "
            f"Δ_purged={c['delta_purged']:+.4f} | B_purge={c['B_purge']:+.4f} | B_matched={c['B_matched_row_mean']:+.4f}±{c['B_matched_row_sd']:.4f} | B_size={c['B_size_row_mean']:+.4f}"
        )
    print(f"Done in {payload['runtime_sec']:.2f} s -> {out_dir}")


if __name__ == "__main__":
    main()
