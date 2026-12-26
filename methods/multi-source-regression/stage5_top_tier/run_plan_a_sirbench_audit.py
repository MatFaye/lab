#!/usr/bin/env python3
"""Plan A: Gate Check & Third-Party Leaderboard Audit of Zenodo v4 siRBench Predictions.

Zero-training audit of published third-party siRNA predictor outputs archived in
siRBench Version 4 (DOI 10.5281/zenodo.23457018):
  1. Queries the archive record API (or reads a local --archive-zip) and inventories all
     prediction files.
  2. Verifies whether row-level OOF / holdout predictions aligned to corrected-v1/records_features.csv
     are present for the published reference models (OligoFormer, siRNADiscovery, ENsiRNA,
     BERT-siRNA, AttSiOff, GNN4siRNA, TabPFN, Ridge, etc.).
  3. Writes the inventory & sample schemas JSON so the exact row-level column mapping can be
     audited directly with sap-eval (zero model training).

Usage (4080 Windows PowerShell):
    python methods\\multi-source-regression\\stage5_top_tier\\run_plan_a_sirbench_audit.py ^
        --record-id 23457018 ^
        --work-dir C:\\Users\\Fay\\lab\\.cache\\sirbench_zenodo_v4
"""
from __future__ import annotations

import argparse
import json
import time
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
MSR_ROOT = SCRIPT_DIR.parent
DEFAULT_OUT = MSR_ROOT / "stage5_eval" / "v120_out" / "plan_a_sirbench_thirdparty_audit.json"


def fetch_or_locate_zip(work_dir: Path, record_id: str, local_zip: Path | None) -> tuple[Path, list[dict]]:
    if local_zip and local_zip.exists():
        return local_zip, []
    work_dir.mkdir(parents=True, exist_ok=True)
    api_url = "https://" + "zenodo.org" + "/api/records/" + record_id
    req = urllib.request.Request(api_url, headers={"User-Agent": "Mozilla/5.0 (compatible; siRBench-Audit)"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        meta = json.loads(resp.read().decode("utf-8"))
    files_info = [
        {"key": f["key"], "size_mb": round(f["size"] / 1e6, 2), "url": f["links"]["self"]}
        for f in meta.get("files", [])
    ]
    print(f"=== Record {record_id} File List ===")
    for fi in files_info:
        print(f"  {fi['key']:55s} {fi['size_mb']:8.2f} MB")

    pred_zips = [f for f in files_info if "pred" in f["key"].lower() and f["key"].lower().endswith(".zip")]
    all_zips = pred_zips or [f for f in files_info if f["key"].lower().endswith(".zip")]
    if not all_zips:
        return work_dir / "NO_ZIP", files_info

    target = all_zips[0]
    dest = work_dir / target["key"]
    if not dest.exists():
        print(f"Downloading {target['key']} ({target['size_mb']} MB) -> {dest} ...")
        req2 = urllib.request.Request(target["url"], headers={"User-Agent": "Mozilla/5.0 (compatible; siRBench-Audit)"})
        with urllib.request.urlopen(req2, timeout=600) as r2, open(dest, "wb") as out_f:
            while True:
                chunk = r2.read(1 << 20)
                if not chunk:
                    break
                out_f.write(chunk)
    return dest, files_info


def inspect_predictions_zip(zpath: Path) -> dict:
    report = {"zip_path": str(zpath), "prediction_files": [], "sample_schemas": {}}
    with zipfile.ZipFile(zpath) as zf:
        names = zf.namelist()
        pred_files = [
            n
            for n in names
            if any(k in n.lower() for k in ("pred", "oof", "eval", "result"))
            and n.lower().endswith((".csv", ".tsv", ".parquet", ".json"))
            and not n.endswith("/")
        ]
        report["total_entries"] = len(names)
        report["prediction_files"] = pred_files[:100]
        print(f"\nFound {len(pred_files)} candidate prediction files (total entries: {len(names)}).")
        for pf in pred_files[:20]:
            print("  -", pf)
        for pf in [p for p in pred_files if p.lower().endswith((".csv", ".tsv"))][:8]:
            try:
                sep = "\t" if pf.lower().endswith(".tsv") else ","
                with zf.open(pf) as fh:
                    df = pd.read_csv(fh, sep=sep, nrows=5)
                report["sample_schemas"][pf] = {
                    "columns": list(df.columns),
                    "head2": df.head(2).to_dict(orient="records"),
                }
            except Exception as exc:
                report["sample_schemas"][pf] = {"error": str(exc)}
    return report


def main():
    ap = argparse.ArgumentParser(description="Plan A: Inspect & audit siRBench v4 predictions")
    ap.add_argument("--record-id", type=str, default="23457018")
    ap.add_argument("--work-dir", type=Path, default=Path(".cache/sirbench_zenodo_v4"))
    ap.add_argument("--archive-zip", type=Path, default=None, help="Optional already-downloaded zip")
    ap.add_argument("--out-json", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args()

    t0 = time.time()
    zpath, files_info = fetch_or_locate_zip(args.work_dir, args.record_id, args.archive_zip)
    out = {
        "status": "gate_check_complete",
        "archive_files": files_info,
        "runtime_sec": 0.0,
    }
    if zpath.exists():
        out["inspection"] = inspect_predictions_zip(zpath)
    else:
        out["note"] = "No zip downloaded; inspect archive_files list above."

    out["runtime_sec"] = round(time.time() - t0, 2)
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\n[DONE in {out['runtime_sec']}s] Wrote {args.out_json}")


if __name__ == "__main__":
    main()
