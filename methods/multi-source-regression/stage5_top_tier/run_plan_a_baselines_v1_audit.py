#!/usr/bin/env python3
"""Plan A (v3, 100% Offline): Complete Third-Party Estimand-Sensitivity Audit on Official siRBench v4 Leaderboard.

Reads the official consolidated predictions table directly from cached siRBench-data.zip:
  - siRBench-data/evaluation/baselines-v1/predictions.csv
    (columns: tool, axis, fold, training_seed, cohort, record_id, label, pred_label)
Joins record_id to official source/dataset/cell_line/sequence metadata from siRBench-data.zip
and/or siRBench-feature-study.zip (predictions_with_metadata.csv.gz), then runs our exact
Gate 3 estimand-sensitivity audit across ALL published third-party siRBench predictors
(OligoFormer, GNN4siRNA, AttSiOff, siRNADiscovery, ENsiRNA, BERT-siRNA, TabPFN, Ridge, etc.).

Zero downloads, zero training, ~5-15 seconds offline on 4080.
"""
from __future__ import annotations

import argparse
import gzip
import io
import json
import math
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

DEFAULT_OUT = (
    Path(__file__).resolve().parent.parent
    / "stage5_eval"
    / "v120_out"
    / "plan_a_sirbench_baselines_v1_audit.json"
)


def pairwise_ah_taub(y: np.ndarray, p: np.ndarray) -> tuple[float | None, float | None]:
    n = len(y)
    if n < 2:
        return None, None
    c = d = tp = ty = 0
    for i in range(n - 1):
        dy = y[i + 1 :] - y[i]
        dp = p[i + 1 :] - p[i]
        ne_y = dy != 0
        ty += int(np.sum((~ne_y) & (dp != 0)))
        if not np.any(ne_y):
            continue
        dy_v = dy[ne_y]
        dp_v = dp[ne_y]
        tp += int(np.sum(dp_v == 0))
        prod = dy_v * dp_v
        c += int(np.sum(prod > 0))
        d += int(np.sum(prod < 0))
    q = c + d + tp
    if q == 0:
        return None, None
    ah = (c + 0.5 * tp) / q
    den = math.sqrt(q * (c + d + ty))
    tb = (c - d) / den if den > 0 else None
    return float(ah), (float(tb) if tb is not None else None)


def add_15mer_clusters(df: pd.DataFrame, seq_col: str | None) -> pd.DataFrame:
    df = df.copy()
    if not seq_col or seq_col not in df.columns:
        df["cluster_15mer"] = df["record_id"].astype(str)
        return df
    seqs = (
        df[seq_col]
        .fillna("")
        .astype(str)
        .str.upper()
        .str.replace("T", "U", regex=False)
        .str.replace(r"[^ACGU]", "", regex=True)
        .tolist()
    )
    n = len(seqs)
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    kmer_first = {}
    for i, seq in enumerate(seqs):
        for pos in range(max(0, len(seq) - 14)):
            km = seq[pos : pos + 15]
            if km in kmer_first:
                ra, rb = find(i), find(kmer_first[km])
                if ra != rb:
                    parent[ra] = rb
            else:
                kmer_first[km] = i

    roots = [find(i) for i in range(n)]
    uniq = sorted(set(roots))
    rmap = {r: f"CL_{k:05d}" for k, r in enumerate(uniq)}
    df["cluster_15mer"] = [rmap[r] for r in roots]
    return df


def load_metadata(data_zip: Path, feat_zip: Path) -> tuple[pd.DataFrame, dict]:
    info: dict = {}
    # 1) Try siRBench-data.zip for a records metadata CSV with record_id + source/dataset
    meta_df = None
    with zipfile.ZipFile(data_zip, "r") as zf:
        all_csvs = [n for n in zf.namelist() if n.lower().endswith((".csv", ".tsv")) and not n.endswith("/")]
        info["data_zip_non_agentomics_csvs"] = [n for n in all_csvs if "agentomics" not in n.lower()][:40]
        for name in all_csvs:
            low = name.lower()
            if "agentomics" in low or "predictions" in low:
                continue
            try:
                sep = "\t" if low.endswith(".tsv") else ","
                cand = pd.read_csv(io.StringIO(zf.read(name).decode("utf-8", errors="replace")), sep=sep)
            except Exception:
                continue
            cols_low = {c.lower(): c for c in cand.columns}
            if "record_id" in cols_low and any(
                k in cols_low for k in ("source", "dataset", "source_dataset", "study", "cell_line")
            ):
                if meta_df is None or len(cand) > len(meta_df):
                    meta_df = cand
                    info["meta_source"] = f"siRBench-data.zip::{name}"
                    info["meta_columns"] = cand.columns.tolist()

    # 2) Fallback: siRBench_feature_study/analysis/predictions_with_metadata.csv.gz
    if meta_df is None and feat_zip.exists():
        with zipfile.ZipFile(feat_zip, "r") as zf:
            target = "siRBench_feature_study/analysis/predictions_with_metadata.csv.gz"
            if target in zf.namelist():
                raw = gzip.decompress(zf.read(target)).decode("utf-8", errors="replace")
                cand = pd.read_csv(io.StringIO(raw))
                meta_df = cand.drop_duplicates(subset=["record_id"]).reset_index(drop=True)
                info["meta_source"] = f"siRBench-feature-study.zip::{target}"
                info["meta_columns"] = cand.columns.tolist()

    if meta_df is None:
        raise RuntimeError("Could not locate record_id metadata table in cached zips")

    cols_low = {c.lower(): c for c in meta_df.columns}

    def pick(keys):
        for k in keys:
            if k in cols_low:
                return cols_low[k]
        for k in keys:
            for lc, orig in cols_low.items():
                if k in lc:
                    return orig
        return None

    c_id = pick(["record_id"])
    c_src = pick(["source_dataset", "dataset", "source", "study", "dataset_name"])
    c_cell = pick(["cell_line", "cell", "cell_type"])
    c_seq = pick(["antisense", "sirna", "guide", "sirna_seq", "sequence"])

    out = pd.DataFrame()
    out["record_id"] = meta_df[c_id].astype(str)
    out["source"] = meta_df[c_src].fillna("UNKNOWN").astype(str) if c_src else "ALL"
    out["cell_line"] = meta_df[c_cell].fillna("UNKNOWN").astype(str) if c_cell else "ALL"
    if c_seq:
        out["antisense"] = meta_df[c_seq].astype(str)
    out = out.drop_duplicates(subset=["record_id"]).reset_index(drop=True)
    out = add_15mer_clusters(out, "antisense" if c_seq else None)
    info["mapped_cols"] = {"id": c_id, "source": c_src, "cell_line": c_cell, "seq": c_seq}
    info["n_meta_records"] = int(len(out))
    info["n_sources"] = int(out["source"].nunique())
    info["n_cell_lines"] = int(out["cell_line"].nunique())
    info["n_clusters_15mer"] = int(out["cluster_15mer"].nunique())
    return out, info


def eval_tool_panel(df_tool: pd.DataFrame, meta: pd.DataFrame) -> dict:
    # Average across seeds per unique record_id
    agg = (
        df_tool.groupby("record_id", as_index=False)
        .agg(label=("label", "mean"), pred_label=("pred_label", "mean"), n_preds=("pred_label", "count"))
    )
    m = agg.merge(meta[["record_id", "source", "cell_line", "cluster_15mer"]], on="record_id", how="inner")
    if len(m) == 0:
        return {"n_matched": 0}

    y_scale = 100.0 if (m["label"].max() <= 1.5 and m["label"].min() >= -0.5) else 1.0
    p_scale = 100.0 if (m["pred_label"].max() <= 1.5 and m["pred_label"].min() >= -0.5) else 1.0
    y = m["label"].to_numpy(dtype=np.float64) * y_scale
    p = m["pred_label"].to_numpy(dtype=np.float64) * p_scale
    ae = np.abs(y - p)
    m = m.copy()
    m["y_pp"] = y
    m["p_pp"] = p
    m["ae_pp"] = ae

    eq_row = float(np.mean(ae))
    medae = float(np.median(ae))
    rmse = float(np.sqrt(np.mean((y - p) ** 2)))

    src_means = m.groupby("source")["ae_pp"].mean()
    src_counts = m.groupby("source")["ae_pp"].count()
    eq_src = float(src_means.mean())
    eq_cell = float(m.groupby("cell_line")["ae_pp"].mean().mean())
    eq_cl = float(m.groupby("cluster_15mer")["ae_pp"].mean().mean())

    ah_list, tb_list = [], []
    for _, grp in m.groupby("source"):
        ah, tb = pairwise_ah_taub(grp["y_pp"].to_numpy(), grp["p_pp"].to_numpy())
        if ah is not None:
            ah_list.append(ah)
        if tb is not None:
            tb_list.append(tb)

    # Pooled A_h / tau_b too
    ah_pool, tb_pool = pairwise_ah_taub(y, p)

    # Leave-One-Source-Out (LOSO)
    loso_eq_src = {}
    loso_eq_row = {}
    if len(src_means) > 1:
        for s in sorted(src_means.index.tolist()):
            sub = m[m["source"] != s]
            loso_eq_row[s] = round(float(sub["ae_pp"].mean()), 4)
            loso_eq_src[s] = round(float(sub.groupby("source")["ae_pp"].mean().mean()), 4)

    return {
        "n_matched": int(len(m)),
        "n_sources": int(len(src_means)),
        "n_clusters_15mer": int(m["cluster_15mer"].nunique()),
        "equal_row_mae_pp": round(eq_row, 4),
        "equal_source_mae_pp": round(eq_src, 4),
        "equal_cell_mae_pp": round(eq_cell, 4),
        "equal_cluster_mae_pp": round(eq_cl, 4),
        "row_medae_pp": round(medae, 4),
        "rmse_pp": round(rmse, 4),
        "within_source_Ah": round(float(np.mean(ah_list)), 4) if ah_list else None,
        "within_source_tau_b": round(float(np.mean(tb_list)), 4) if tb_list else None,
        "pooled_Ah": round(ah_pool, 4) if ah_pool is not None else None,
        "pooled_tau_b": round(tb_pool, 4) if tb_pool is not None else None,
        "source_counts": {k: int(v) for k, v in src_counts.items()},
        "per_source_mae_pp": {k: round(float(v), 4) for k, v in src_means.items()},
        "loso_equal_row_mae_pp": loso_eq_row,
        "loso_equal_source_mae_pp": loso_eq_src,
    }


def compute_rankings_and_inversions(panel_res: dict[str, dict]) -> dict:
    metrics = [
        ("equal_row_mae_pp", True),
        ("equal_source_mae_pp", True),
        ("equal_cell_mae_pp", True),
        ("equal_cluster_mae_pp", True),
        ("row_medae_pp", True),
        ("within_source_Ah", False),
    ]
    rankings = {}
    rank_maps = {}
    for met, asc in metrics:
        valid = [(m, v[met]) for m, v in panel_res.items() if v.get(met) is not None]
        valid.sort(key=lambda x: x[1] if asc else -x[1])
        rankings[met] = [{"rank": i + 1, "tool": m, "value": val} for i, (m, val) in enumerate(valid)]
        rank_maps[met] = {m: i + 1 for i, (m, _) in enumerate(valid)}

    # Detect pairwise rank inversions between equal_row_mae_pp and every other estimand
    inversions = []
    tools = sorted(panel_res.keys())
    base_rm = rank_maps.get("equal_row_mae_pp", {})
    for other_met in ("equal_source_mae_pp", "equal_cell_mae_pp", "equal_cluster_mae_pp", "row_medae_pp", "within_source_Ah"):
        oth_rm = rank_maps.get(other_met, {})
        for i in range(len(tools)):
            for j in range(i + 1, len(tools)):
                a, b = tools[i], tools[j]
                if a in base_rm and b in base_rm and a in oth_rm and b in oth_rm:
                    if (base_rm[a] < base_rm[b]) != (oth_rm[a] < oth_rm[b]):
                        inversions.append(
                            {
                                "pair": [a, b],
                                "estimand_compared": other_met,
                                "equal_row_ranks": [base_rm[a], base_rm[b]],
                                "other_ranks": [oth_rm[a], oth_rm[b]],
                            }
                        )
    return {"rankings": rankings, "rank_inversions_vs_equal_row": inversions}


def main():
    ap = argparse.ArgumentParser(description="Plan A v3: Offline baselines-v1 Third-Party Audit")
    ap.add_argument("--work-dir", type=Path, required=True)
    ap.add_argument("--out-json", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args()

    t0 = time.time()
    data_zip = args.work_dir / "siRBench-data.zip"
    feat_zip = args.work_dir / "siRBench-feature-study.zip"

    meta, meta_info = load_metadata(data_zip, feat_zip)
    print(f"[META] {meta_info['meta_source']}: {len(meta)} rows, {meta_info['n_sources']} sources, {meta_info['n_clusters_15mer']} 15-mer clusters")

    with zipfile.ZipFile(data_zip, "r") as zf:
        raw = zf.read("siRBench-data/evaluation/baselines-v1/predictions.csv").decode("utf-8", errors="replace")
        preds = pd.read_csv(io.StringIO(raw))

    preds["record_id"] = preds["record_id"].astype(str)
    print(f"[PREDS] Loaded {len(preds)} rows | tools={sorted(preds['tool'].unique().tolist())} | axes={sorted(preds['axis'].unique().tolist())} | cohorts={sorted(preds['cohort'].unique().tolist())}")

    panels = {}
    for axis in sorted(preds["axis"].dropna().unique().tolist()):
        for cohort in sorted(preds["cohort"].dropna().unique().tolist()):
            sub = preds[(preds["axis"] == axis) & (preds["cohort"] == cohort)]
            if len(sub) == 0:
                continue
            tools = sorted(sub["tool"].dropna().unique().tolist())
            # Intersect common record_ids across tools with >=500 rows
            common_ids = None
            valid_tools = []
            for tl in tools:
                ids = set(sub[sub["tool"] == tl]["record_id"].tolist()) & set(meta["record_id"].tolist())
                if len(ids) >= 500:
                    valid_tools.append(tl)
                    common_ids = ids if common_ids is None else (common_ids & ids)
            common_ids = common_ids or set()

            tool_res = {}
            for tl in valid_tools:
                tdf = sub[(sub["tool"] == tl) & (sub["record_id"].isin(common_ids))]
                tool_res[tl] = eval_tool_panel(tdf, meta)

            rk = compute_rankings_and_inversions(tool_res)
            pkey = f"{axis}__{cohort}"
            panels[pkey] = {
                "axis": axis,
                "cohort": cohort,
                "n_common_records": int(len(common_ids)),
                "n_tools": len(valid_tools),
                "tools": tool_res,
                "rankings": rk["rankings"],
                "rank_inversions_vs_equal_row": rk["rank_inversions_vs_equal_row"],
            }
            print(f"\n=== PANEL {pkey} (N={len(common_ids)}, {len(valid_tools)} tools, {len(rk['rank_inversions_vs_equal_row'])} inversions) ===")
            for met in ("equal_row_mae_pp", "equal_source_mae_pp", "equal_cluster_mae_pp", "row_medae_pp", "within_source_Ah"):
                if met in rk["rankings"]:
                    print(f"  {met:22s}: " + " > ".join(f"{r['tool']}({r['value']})" for r in rk["rankings"][met]))

    out = {
        "status": "complete",
        "source_table": "siRBench-data/evaluation/baselines-v1/predictions.csv",
        "meta_info": meta_info,
        "all_tools": sorted(preds["tool"].dropna().unique().tolist()),
        "all_axes": sorted(preds["axis"].dropna().unique().tolist()),
        "all_cohorts": sorted(preds["cohort"].dropna().unique().tolist()),
        "panels": panels,
        "runtime_sec": round(time.time() - t0, 2),
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\n[DONE in {out['runtime_sec']}s] Wrote {args.out_json}")


if __name__ == "__main__":
    main()
