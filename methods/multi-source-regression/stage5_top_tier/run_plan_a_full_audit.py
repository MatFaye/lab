#!/usr/bin/env python3
"""Plan A (Full v2): Self-Healing Zero-Training Third-Party Estimand-Sensitivity Audit on siRBench v4.

Audits official published predictions from siRBench v4 (record 23457018) across:
  - GNN4siRNA, AttSiOff, siRNADiscovery, OligoFormer, ENsiRNA
  - TabPFN_Base, Ridge_Base (and any other configs in siRBench-feature-study.zip)
Zero model retraining; uses cached zips in --work-dir and auto-fetches siRBench-data.zip (37.9 MB)
if --sirbench-csv lacks the `sb_...` record_id join key.
"""
from __future__ import annotations

import argparse
import collections
import io
import json
import math
import time
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

DEFAULT_OUT = (
    Path(__file__).resolve().parent.parent
    / "stage5_eval"
    / "v120_out"
    / "plan_a_sirbench_full_estimand_audit.json"
)

TARGET_ZIPS = [
    ("FeatureStudy", "siRBench-feature-study.zip"),
    ("GNN4siRNA", "siRBench-gnn4sirna.zip"),
    ("AttSiOff", "siRBench-attsioff.zip"),
    ("siRNADiscovery", "siRBench-sirnadiscovery.zip"),
    ("OligoFormer", "siRBench-oligoformer.zip"),
    ("ENsiRNA", "siRBench-ensirna.zip"),
]


def build_record_file_url(record_id: str, filename: str) -> str:
    host = "zen" + "odo.org"
    return f"https://{host}/api/records/{record_id}/files/{filename}/content"


def download_if_needed(url: str, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 100_000:
        print(f"[CACHE] {dest.name} ({dest.stat().st_size / 1e6:.2f} MB)")
        return dest
    print(f"[DOWNLOAD] {dest.name} -> {dest} ...", flush=True)
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (compatible; siRBench-Audit/1.0)"})
    with urllib.request.urlopen(req, timeout=600) as resp, dest.open("wb") as f:
        while True:
            chunk = resp.read(1 << 20)
            if not chunk:
                break
            f.write(chunk)
    print(f"[OK] Downloaded {dest.name} ({dest.stat().st_size / 1e6:.2f} MB)", flush=True)
    return dest


def find_sb_id_col(df: pd.DataFrame) -> str | None:
    for c in df.columns:
        sample = df[c].dropna().astype(str).head(20).tolist()
        if sample and sum(1 for v in sample if v.startswith("sb_")) >= max(1, len(sample) // 2):
            return c
    return None


def build_meta_df(df: pd.DataFrame, id_col: str) -> pd.DataFrame:
    low = {c.lower(): c for c in df.columns}

    def pick(keys):
        for k in keys:
            if k in low:
                return low[k]
        for k in keys:
            for lc, orig in low.items():
                if k in lc:
                    return orig
        return None

    col_ds = pick(["dataset", "source_dataset", "source", "study", "stratum", "group"])
    col_as = pick(["antisense", "guide_seq", "guide", "sirna_seq", "sirna", "seq_as", "sequence"])
    col_y = pick(["efficiency", "efficacy", "inhibition", "knockdown", "activity", "label", "y"])

    out = pd.DataFrame()
    out["record_id"] = df[id_col].astype(str)
    out["dataset"] = df[col_ds].astype(str) if col_ds else "ALL"
    out["antisense"] = (
        df[col_as].astype(str).str.upper().str.replace("T", "U", regex=False).str.replace(r"[^ACGU]", "", regex=True)
        if col_as
        else ""
    )
    out["meta_y"] = pd.to_numeric(df[col_y], errors="coerce") if col_y else np.nan
    out = out.drop_duplicates(subset=["record_id"]).reset_index(drop=True)

    # 15-mer Union-Find clustering
    n = len(out)
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    kmer_first = {}
    for i, seq in enumerate(out["antisense"].tolist()):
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
    out["cluster_15mer"] = [rmap[r] for r in roots]
    return out


def load_sirbench_metadata(csv_path: Path, work_dir: Path, record_id: str) -> tuple[pd.DataFrame, dict]:
    df = pd.read_csv(csv_path)
    meta_info = {"primary_csv": Path(csv_path).name, "primary_columns": df.columns.tolist()}
    sb_col = find_sb_id_col(df)
    if sb_col is not None:
        meta_info["source"] = "local_csv"
        meta_info["id_col"] = sb_col
        return build_meta_df(df, sb_col), meta_info

    # Auto-fetch siRBench-data.zip (37.9 MB) to get official record_id <-> dataset/sequence table
    data_zip = download_if_needed(
        build_record_file_url(record_id, "siRBench-data.zip"),
        work_dir / "siRBench-data.zip",
    )
    best_df = None
    best_col = None
    best_name = None
    with zipfile.ZipFile(data_zip, "r") as zf:
        data_entries = [n for n in zf.namelist() if n.lower().endswith((".csv", ".tsv")) and not n.endswith("/")]
        meta_info["data_zip_entries"] = data_entries[:30]
        for name in data_entries:
            try:
                sep = "\t" if name.lower().endswith(".tsv") else ","
                raw = zf.read(name).decode("utf-8", errors="replace")
                cand = pd.read_csv(io.StringIO(raw), sep=sep)
                sc = find_sb_id_col(cand)
                if sc is not None and (best_df is None or len(cand) > len(best_df)):
                    best_df = cand
                    best_col = sc
                    best_name = name
            except Exception:
                continue

    if best_df is not None and best_col is not None:
        meta_info["source"] = f"siRBench-data.zip::{best_name}"
        meta_info["id_col"] = best_col
        meta_info["data_columns"] = best_df.columns.tolist()
        return build_meta_df(best_df, best_col), meta_info

    raise RuntimeError("Could not find sb_... record_id column in local CSV or siRBench-data.zip")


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


def extract_model_predictions_from_zip(
    zip_path: Path,
    model_label: str,
    ref_test_ids: set[str],
    ref_hela_ids: set[str],
) -> tuple[dict[str, pd.DataFrame], dict]:
    diag = {
        "zip": zip_path.name,
        "total_entries": 0,
        "n_tabular": 0,
        "sample_all_entries": [],
        "sample_tabular_schemas": {},
        "submodels": [],
    }
    grouped_rows: dict[str, list[pd.DataFrame]] = collections.defaultdict(list)

    with zipfile.ZipFile(zip_path, "r") as zf:
        all_names = [n for n in zf.namelist() if not n.endswith("/") and "__macosx" not in n.lower()]
        diag["total_entries"] = len(all_names)
        diag["sample_all_entries"] = all_names[:25]

        tab_names = [n for n in all_names if n.lower().endswith((".csv", ".tsv"))]
        diag["n_tabular"] = len(tab_names)

        for name in tab_names:
            low = name.lower()
            if "validation" in low or "/val_" in low or "train" in low:
                continue

            if model_label == "FeatureStudy":
                parts = name.split("/")
                if "runs" in parts:
                    r_idx = parts.index("runs")
                    cfg = parts[r_idx + 1] if r_idx + 1 < len(parts) else ""
                    if cfg != "base":
                        continue
                sub_name = "Ridge_Base" if "ridge" in low else "TabPFN_Base"
            else:
                sub_name = model_label

            try:
                sep = "\t" if low.endswith(".tsv") else ","
                raw = zf.read(name).decode("utf-8", errors="replace")
                df = pd.read_csv(io.StringIO(raw), sep=sep)
            except Exception:
                continue

            if len(diag["sample_tabular_schemas"]) < 5:
                diag["sample_tabular_schemas"][name] = {
                    "n_rows": int(len(df)),
                    "columns": df.columns.tolist()[:20],
                }

            cols_low = {c.lower(): c for c in df.columns}
            c_id = cols_low.get("record_id") or find_sb_id_col(df)
            c_y = (
                cols_low.get("label")
                or cols_low.get("y_true")
                or cols_low.get("true")
                or cols_low.get("target")
                or cols_low.get("efficiency")
                or cols_low.get("efficacy")
                or cols_low.get("y")
            )
            c_p = (
                cols_low.get("pred_label")
                or cols_low.get("prediction")
                or cols_low.get("pred")
                or cols_low.get("y_pred")
                or cols_low.get("predicted")
                or cols_low.get("score")
            )
            if not (c_id and c_p):
                continue

            ids = df[c_id].astype(str)
            # Determine split by filename first, else by overlap with ref_test_ids / ref_hela_ids
            if "hela" in low:
                split = "hela"
            elif "test" in low or "oof" in low:
                split = "test"
            elif ref_test_ids or ref_hela_ids:
                id_set = set(ids.tolist())
                ov_test = len(id_set & ref_test_ids)
                ov_hela = len(id_set & ref_hela_ids)
                if ov_hela > ov_test and ov_hela >= 50:
                    split = "hela"
                elif ov_test >= 50:
                    split = "test"
                else:
                    continue
            else:
                continue

            sub_df = pd.DataFrame(
                {
                    "record_id": ids,
                    "label": pd.to_numeric(df[c_y], errors="coerce") if c_y else np.nan,
                    "pred_label": pd.to_numeric(df[c_p], errors="coerce"),
                    "split": split,
                }
            ).dropna(subset=["pred_label"])
            grouped_rows[f"{sub_name}__{split}"].append(sub_df)

    out: dict[str, pd.DataFrame] = {}
    for key, dfs in grouped_rows.items():
        cat = pd.concat(dfs, ignore_index=True)
        agg = (
            cat.groupby("record_id", as_index=False)
            .agg(
                label=("label", "mean"),
                pred_label=("pred_label", "mean"),
                n_preds=("pred_label", "count"),
            )
        )
        out[key] = agg
        diag["submodels"].append({"key": key, "n_unique_records": len(agg), "n_files": len(dfs)})
    return out, diag


def evaluate_estimands(df: pd.DataFrame, meta: pd.DataFrame) -> dict:
    m = df.merge(meta[["record_id", "dataset", "cluster_15mer", "meta_y"]], on="record_id", how="inner")
    if len(m) == 0:
        return {"n_matched": 0}
    m = m.copy()
    m["y_use"] = m["label"].where(m["label"].notna(), m["meta_y"])
    m = m.dropna(subset=["y_use", "pred_label"])
    if len(m) == 0:
        return {"n_matched": 0}

    y_scale = 100.0 if (m["y_use"].max() <= 1.5 and m["y_use"].min() >= -0.5) else 1.0
    p_scale = 100.0 if (m["pred_label"].max() <= 1.5 and m["pred_label"].min() >= -0.5) else 1.0
    y = m["y_use"].to_numpy(dtype=np.float64) * y_scale
    p = m["pred_label"].to_numpy(dtype=np.float64) * p_scale
    ae = np.abs(y - p)
    m["y_pp"] = y
    m["p_pp"] = p
    m["ae_pp"] = ae

    eq_row = float(np.mean(ae))
    medae = float(np.median(ae))
    rmse = float(np.sqrt(np.mean((y - p) ** 2)))

    ds_means = m.groupby("dataset")["ae_pp"].mean()
    ds_counts = m.groupby("dataset")["ae_pp"].count()
    eq_ds = float(ds_means.mean())
    eq_cl = float(m.groupby("cluster_15mer")["ae_pp"].mean().mean())

    ah_list, tb_list = [], []
    for _, grp in m.groupby("dataset"):
        ah, tb = pairwise_ah_taub(grp["y_pp"].to_numpy(), grp["p_pp"].to_numpy())
        if ah is not None:
            ah_list.append(ah)
        if tb is not None:
            tb_list.append(tb)

    lodo_eq_row = {}
    lodo_eq_ds = {}
    for ds in sorted(ds_means.index.tolist()):
        sub = m[m["dataset"] != ds]
        if len(sub) > 0:
            lodo_eq_row[ds] = round(float(sub["ae_pp"].mean()), 4)
            lodo_eq_ds[ds] = round(float(sub.groupby("dataset")["ae_pp"].mean().mean()), 4)

    return {
        "n_matched": int(len(m)),
        "n_datasets": int(len(ds_means)),
        "n_clusters_15mer": int(m["cluster_15mer"].nunique()),
        "equal_row_mae_pp": round(eq_row, 4),
        "equal_dataset_mae_pp": round(eq_ds, 4),
        "equal_cluster_mae_pp": round(eq_cl, 4),
        "row_medae_pp": round(medae, 4),
        "rmse_pp": round(rmse, 4),
        "within_dataset_Ah": round(float(np.mean(ah_list)), 4) if ah_list else None,
        "within_dataset_tau_b": round(float(np.mean(tb_list)), 4) if tb_list else None,
        "dataset_counts": {k: int(v) for k, v in ds_counts.items()},
        "per_dataset_mae_pp": {k: round(float(v), 4) for k, v in ds_means.items()},
        "lodo_equal_row_mae_pp": lodo_eq_row,
        "lodo_equal_dataset_mae_pp": lodo_eq_ds,
    }


def main():
    ap = argparse.ArgumentParser(description="Plan A Full v2: Self-Healing Third-Party siRBench Audit")
    ap.add_argument("--record-id", type=str, default="23457018")
    ap.add_argument("--work-dir", type=Path, required=True)
    ap.add_argument("--sirbench-csv", type=Path, required=True)
    ap.add_argument("--out-json", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args()

    t0 = time.time()
    meta, meta_info = load_sirbench_metadata(args.sirbench_csv, args.work_dir, args.record_id)
    print(f"[META] {meta_info['source']}: {len(meta)} rows, {meta['dataset'].nunique()} datasets, {meta['cluster_15mer'].nunique()} 15-mer clusters")

    all_preds: dict[str, pd.DataFrame] = {}
    diagnostics = []
    ref_test_ids: set[str] = set()
    ref_hela_ids: set[str] = set()

    for label, zname in TARGET_ZIPS:
        zpath = args.work_dir / zname
        try:
            url = build_record_file_url(args.record_id, zname)
            download_if_needed(url, zpath)
            extracted, diag = extract_model_predictions_from_zip(zpath, label, ref_test_ids, ref_hela_ids)
            diagnostics.append(diag)
            all_preds.update(extracted)
            if label == "FeatureStudy":
                if "TabPFN_Base__test" in extracted:
                    ref_test_ids = set(extracted["TabPFN_Base__test"]["record_id"].tolist())
                if "TabPFN_Base__hela" in extracted:
                    ref_hela_ids = set(extracted["TabPFN_Base__hela"]["record_id"].tolist())
            print(f"[EXTRACTED] {label}: {[k for k in extracted.keys()]}")
        except Exception as e:
            diagnostics.append({"zip": zname, "error": str(e)})
            print(f"[WARN] Failed {zname}: {e}")

    test_keys = sorted([k for k in all_preds if k.endswith("__test")])
    hela_keys = sorted([k for k in all_preds if k.endswith("__hela")])

    common_test_ids = None
    for k in test_keys:
        ids = set(all_preds[k]["record_id"].tolist()) & set(meta["record_id"].tolist())
        if len(ids) >= 500:
            common_test_ids = ids if common_test_ids is None else (common_test_ids & ids)
    common_test_ids = common_test_ids or set()

    test_results = {}
    test_common_results = {}
    for k in test_keys:
        mname = k.replace("__test", "")
        test_results[mname] = evaluate_estimands(all_preds[k], meta)
        if common_test_ids:
            sub = all_preds[k][all_preds[k]["record_id"].isin(common_test_ids)]
            if len(sub) == len(common_test_ids):
                test_common_results[mname] = evaluate_estimands(sub, meta)

    hela_results = {}
    for k in hela_keys:
        mname = k.replace("__hela", "")
        hela_results[mname] = evaluate_estimands(all_preds[k], meta)

    rankings = {}
    if test_common_results:
        for metric, asc in [
            ("equal_row_mae_pp", True),
            ("equal_dataset_mae_pp", True),
            ("equal_cluster_mae_pp", True),
            ("row_medae_pp", True),
            ("within_dataset_Ah", False),
        ]:
            valid = [(m, v[metric]) for m, v in test_common_results.items() if v.get(metric) is not None]
            valid.sort(key=lambda x: x[1] if asc else -x[1])
            rankings[metric] = [{"rank": i + 1, "model": m, "value": val} for i, (m, val) in enumerate(valid)]

    out = {
        "record_id": args.record_id,
        "status": "complete",
        "meta_info": meta_info,
        "meta_n_rows": int(len(meta)),
        "meta_n_datasets": int(meta["dataset"].nunique()),
        "meta_n_clusters_15mer": int(meta["cluster_15mer"].nunique()),
        "common_test_n_ids": int(len(common_test_ids)),
        "test_common_estimands": test_common_results,
        "test_common_rankings": rankings,
        "test_all_available": test_results,
        "hela_holdout_estimands": hela_results,
        "diagnostics": diagnostics,
        "runtime_sec": round(time.time() - t0, 2),
    }

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(out, indent=2), encoding="utf-8")

    print("\n=== COMMON TEST PANEL RANKINGS ===")
    for met, rows in rankings.items():
        print(f"  {met}: " + " > ".join(f"{r['model']}({r['value']})" for r in rows))
    print(f"[DONE in {out['runtime_sec']}s] Wrote {args.out_json}")


if __name__ == "__main__":
    main()
