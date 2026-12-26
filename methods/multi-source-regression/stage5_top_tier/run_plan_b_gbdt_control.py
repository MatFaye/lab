#!/usr/bin/env python3
"""Plan B: Post-Hoc Exploratory GBDT Control on CMsiRNAdb Track 1 & Zenodo v4 siRBench.

Strictly post hoc exploratory (outside locked pre-unblinding SAP):
  1. Reuses the exact 31,138-row CMsiRNAdb S5_mod Track 1 leave-family-out 5-fold zero-leakage
     splits and exact 72-d sequence+modification+dose features from train_cmsirnadb_modgnn_protocol.py.
  2. Fits a histogram GBDT (LightGBM L1 if installed, else scikit-learn HistGradientBoostingRegressor
     with loss='absolute_error') across the exact 9 prime seeds (101..139; 45 fits).
  3. Compares GBDT against frozen archived neural models (B3, B4, M1, M3) under Equal-Family,
     Equal-Row, Equal-Cluster MAE, FAM_10 LOFO deletion, and DerSimonian-Laird EB weighting.
  4. Evaluates all 45 frozen GBDT fits zero-shot on authoritative Zenodo v4 siRBench
     (N_B = 4,094 strictly 15-mer-disjoint rows) with scale-free concordance (A_h, tau_b) and
     cluster-blocked 5-fold cross-fitted L1 affine recalibration.

Usage (4080 Windows PowerShell):
    python methods\\multi-source-regression\\stage5_top_tier\\run_plan_b_gbdt_control.py ^
        --cache-dir C:\\Users\\Fay\\srp-hbv-gnn\\.cache\\cmsirnadb ^
        --sirbench-csv C:\\Users\\Fay\\math\\methods\\multi-source-regression\\stage5_top_tier\\outputs\\sirbench_cache\\siRBench_zenodo_v4_4098.csv
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
MSR_ROOT = SCRIPT_DIR.parent
PROTO_PATH = SCRIPT_DIR / "train_cmsirnadb_modgnn_protocol.py"
EXT_PATH = SCRIPT_DIR / "run_top_tier_4080_extensions.py"
OOF_PATH = MSR_ROOT / "stage5_eval" / "unblinded_out" / "stage5_oof_predictions.csv.gz"
DEFAULT_OUT = MSR_ROOT / "stage5_eval" / "v120_out" / "plan_b_gbdt_exploratory.json"
T8_9875 = 2.7515236


def load_mod(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def make_gbdt(seed: int):
    try:
        import lightgbm as lgb

        return (
            "LightGBM_L1",
            lgb.LGBMRegressor(
                objective="regression_l1",
                n_estimators=400,
                learning_rate=0.05,
                num_leaves=31,
                subsample=0.8,
                colsample_bytree=0.8,
                min_child_samples=20,
                random_state=seed,
                n_jobs=-1,
                verbose=-1,
            ),
        )
    except ImportError:
        from sklearn.ensemble import HistGradientBoostingRegressor

        return (
            "HistGBDT_L1",
            HistGradientBoostingRegressor(
                loss="absolute_error",
                max_iter=400,
                learning_rate=0.05,
                max_leaf_nodes=31,
                min_samples_leaf=20,
                random_state=seed,
            ),
        )


def dl_tau2_and_contrast(fam_diffs: np.ndarray, fam_n: np.ndarray) -> tuple[float, float, float]:
    """DerSimonian-Laird tau^2 in within-row variance units (matching Proposition 1)."""
    # Estimate within-row variance proxy from unweighted family-level residuals is not needed:
    # use standard dimensionless DL ratio matching v120_cpu_diagnostics_and_a2.py
    n_arr = fam_n.astype(float)
    w_fe = n_arr
    mu_fe = float(np.sum(w_fe * fam_diffs) / np.sum(w_fe))
    q_stat = float(np.sum(w_fe * (fam_diffs - mu_fe) ** 2))
    df = len(fam_diffs) - 1
    c_denom = float(np.sum(w_fe) - np.sum(w_fe ** 2) / np.sum(w_fe))
    # Dimensionless tau^2 = max(0, (Q - df) / c) if sigma^2=1; scale by median within-row abs diff^2
    # Report exact DL on unit-variance scale and also at fixed tau^2 = 0.051497 (locked M1-B4 DL grid point)
    tau2_raw = max(0.0, (q_stat - df) / max(c_denom, 1e-12))
    w_dl = 1.0 / (1.0 / n_arr + 0.051497)
    val_051 = float(np.sum(w_dl * fam_diffs) / np.sum(w_dl))
    return tau2_raw, val_051, mu_fe


def main():
    ap = argparse.ArgumentParser(description="Plan B: Post-hoc exploratory GBDT control")
    ap.add_argument("--cache-dir", type=Path, required=True, help="Directory with CMsiRNA_data_update.tsv")
    ap.add_argument("--sirbench-csv", type=Path, required=True, help="Path to Zenodo v4 records_features.csv")
    ap.add_argument("--out-json", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args()

    t0 = time.time()
    sys.path.insert(0, str(MSR_ROOT / "sap_evaluator" / "src"))
    proto = load_mod(PROTO_PATH, "stage5_proto")
    ext = load_mod(EXT_PATH, "ext4080")

    raw_rows = proto.load_cmsirnadb_merged(args.cache_dir)
    records, _audit = proto.build_clean_s5_mod_dataset(raw_rows)
    folds_t1 = proto.make_zero_leak_folds(records, "s5_leave_family", k_folds=5)
    seeds = proto.FRESH_PRIME_SEEDS

    # Exact 72-d tabular features matching B3_MLP_SeqMod
    X_all = np.asarray([r["seq_mod_vec"] for r in records], dtype=np.float32)
    y_all = np.asarray([r["y"] for r in records], dtype=np.float64)

    # Load siRBench disjoint panel
    sirb_rows = ext.load_sirbench_records(args.sirbench_csv, proto)
    cm_15mers = {
        r["antisense"][pos : pos + 15]
        for r in records
        for pos in range(max(0, len(r["antisense"]) - 14))
    }
    disjoint_idx = [
        i
        for i, r in enumerate(sirb_rows)
        if not any(
            r["antisense"][pos : pos + 15] in cm_15mers
            for pos in range(max(0, len(r["antisense"]) - 14))
        )
    ]
    X_sb = np.asarray(
        [
            proto.extract_tabular_features(
                {"Antisense_seqence": r["antisense"], "Sense_seqence": r["sense"]},
                r["as_chem"],
                r["ss_chem"],
                0.0,
            )[1]
            for r in sirb_rows
        ],
        dtype=np.float32,
    )

    oof_preds = {s: np.full(len(records), np.nan, dtype=np.float64) for s in seeds}
    sb_preds_45 = []
    backend_name = ""

    for f, tr_idx, te_idx in folds_t1:
        tr_idx = np.asarray(tr_idx, dtype=int)
        te_idx = np.asarray(te_idx, dtype=int)
        for s in seeds:
            backend_name, mdl = make_gbdt(s * 10 + f)
            mdl.fit(X_all[tr_idx], y_all[tr_idx])
            oof_preds[s][te_idx] = mdl.predict(X_all[te_idx])
            sb_preds_45.append(mdl.predict(X_sb))

    # Benchmark A metrics across 9 seeds
    fams = sorted({r["source_family_id"] for r in records})
    clusters = sorted({r["kmer15_cluster"] for r in records})
    fam_idx = {g: np.array([i for i, r in enumerate(records) if r["source_family_id"] == g]) for g in fams}
    clu_idx = {c: np.array([i for i, r in enumerate(records) if r["kmer15_cluster"] == c]) for c in clusters}
    fams_no10 = [g for g in fams if g != "FAM_10"]

    ef_s, er_s, ec_s, med_s, ef_no10_s = [], [], [], [], []
    for s in seeds:
        ae = np.abs(oof_preds[s] - y_all)
        ef_s.append(float(np.mean([np.mean(ae[fam_idx[g]]) for g in fams])))
        ef_no10_s.append(float(np.mean([np.mean(ae[fam_idx[g]]) for g in fams_no10])))
        er_s.append(float(np.mean(ae)))
        ec_s.append(float(np.mean([np.mean(ae[clu_idx[c]]) for c in clusters])))
        med_s.append(float(np.median(ae)))

    # Paired contrasts vs archived neural models (B3, B4, M1, M3)
    oof_df = pd.read_csv(OOF_PATH)
    oof_t1 = oof_df[oof_df["track"] == "s5_leave_family"]
    contrasts = {}
    for ref_m in ["B3_MLP_SeqMod", "B4_Pos1D_SeqMod", "M1_ModGNN_Full", "M3_ModGNN_NoCrossEdge"]:
        sub = oof_t1[oof_t1["model"] == ref_m]
        d_ef, d_er, d_ec, d_no10, d_eb051 = [], [], [], [], []
        fam_n = np.array([len(fam_idx[g]) for g in fams], dtype=float)
        w_eb = 1.0 / (1.0 / fam_n + 0.051497)
        for s in seeds:
            ss = sub[sub["seed"] == s].sort_values("row_idx")
            ae_ref = np.abs(ss["y_pred"].to_numpy() - ss["y_true"].to_numpy())
            ae_gb = np.abs(oof_preds[s] - y_all)
            diff_row = ae_gb - ae_ref
            fam_d = np.array([float(np.mean(diff_row[fam_idx[g]])) for g in fams])
            d_ef.append(float(np.mean(fam_d)))
            d_no10.append(float(np.mean([float(np.mean(diff_row[fam_idx[g]])) for g in fams_no10])))
            d_er.append(float(np.mean(diff_row)))
            d_ec.append(float(np.mean([float(np.mean(diff_row[clu_idx[c]])) for c in clusters])))
            d_eb051.append(float(np.sum(w_eb * fam_d) / np.sum(w_eb)))

        def ci_t8(arr):
            m = float(np.mean(arr))
            sd = float(np.std(arr, ddof=1))
            hw = T8_9875 * sd / np.sqrt(len(arr))
            return {"mean": round(m, 4), "sd": round(sd, 4), "ci975": [round(m - hw, 4), round(m + hw, 4)]}

        contrasts[f"GBDT_minus_{ref_m}"] = {
            "equal_family": ci_t8(d_ef),
            "equal_family_excl_FAM10": ci_t8(d_no10),
            "equal_row": ci_t8(d_er),
            "equal_cluster": ci_t8(d_ec),
            "eb_tau2_0p051497": ci_t8(d_eb051),
        }

    # Benchmark B (siRBench disjoint)
    res_disj = ext.score_sirbench_predictions(
        [sirb_rows[i] for i in disjoint_idx],
        [p[disjoint_idx] for p in sb_preds_45],
        "15mer_disjoint_strict",
    )

    out = {
        "model": backend_name,
        "status": "post_hoc_exploratory_outside_locked_SAP",
        "n_cm_rows": len(records),
        "n_seeds": len(seeds),
        "benchmark_a_track1": {
            "equal_family_mae": {"mean": round(float(np.mean(ef_s)), 4), "sd": round(float(np.std(ef_s, ddof=1)), 4)},
            "equal_family_excl_FAM10_mae": {"mean": round(float(np.mean(ef_no10_s)), 4), "sd": round(float(np.std(ef_no10_s, ddof=1)), 4)},
            "equal_row_mae": {"mean": round(float(np.mean(er_s)), 4), "sd": round(float(np.std(er_s, ddof=1)), 4)},
            "equal_cluster_mae": {"mean": round(float(np.mean(ec_s)), 4), "sd": round(float(np.std(ec_s, ddof=1)), 4)},
            "row_medae": {"mean": round(float(np.mean(med_s)), 4), "sd": round(float(np.std(med_s, ddof=1)), 4)},
        },
        "paired_contrasts_vs_locked_models": contrasts,
        "benchmark_b_sirbench_disjoint": res_disj,
        "runtime_sec": round(time.time() - t0, 2),
    }

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out["benchmark_a_track1"], indent=2))
    print(json.dumps(out["paired_contrasts_vs_locked_models"], indent=2))
    print("siRBench disjoint:", json.dumps(res_disj, indent=2))
    print(f"[DONE in {out['runtime_sec']}s] Wrote {args.out_json}")


if __name__ == "__main__":
    main()
