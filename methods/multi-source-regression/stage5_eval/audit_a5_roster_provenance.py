#!/usr/bin/env python3
"""Pure-CPU A5 provenance audit and Claim-to-Artifact SHA-256 generator.

Inspects a local CMsiRNAdb cache directory without modifying any existing GPU
output JSON (writes exclusively to stage5_eval/v120_out/a5_roster_provenance_audit.json
by default). Specifically:
  1. Hashes every TSV in --cache-dir (and --cache-dir/genes), counting raw bytes,
     physical lines, CRLF/LF endings, DictReader rows, and unique non-empty IDs.
  2. Inspects the missing Windows-roster record `011-04-02-03888-1n-24h-32.32`
     (1-based row index, embedded CR/LF presence in any field, raw line bytes).
  3. Compares reconstructed IDs against the archived 31,138-row Windows roster
     in `stage5_eval/unblinded_out/stage5_split_rosters.csv.gz` and computes the
     exact sorted roster SHA-256.
  4. Computes SHA-256 digests for all key archived JSON/CSV/NPZ artifacts to
     populate the manuscript Claim-to-Artifact Ledger (Table S10).
"""
from __future__ import annotations

import argparse
import collections
import csv
import gzip
from hashlib import sha256
import json
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
MSR_ROOT = SCRIPT_DIR.parent
DEFAULT_OUT = SCRIPT_DIR / "v120_out" / "a5_roster_provenance_audit.json"
ROSTER_GZ = SCRIPT_DIR / "unblinded_out" / "stage5_split_rosters.csv.gz"
TARGET_ID = "011-04-02-03888-1n-24h-32.32"

LEDGER_ARTIFACTS = [
    "stage5_eval/cmsirnadb_13genes_cycle_rank.csv",
    "stage5_eval/pnpla3_resistance_and_cycle_mc.csv",
    "stage5_eval/v120_out/pnpla3_ftest_rejection_rates.json",
    "stage5_eval/cmsirnadb_43078_duplicate_forensic.json",
    "stage5_eval/exp1_controlled_audit_intervention.json",
    "stage5_eval/exp1_controlled_audit_intervention_seeds.csv",
    "stage5_top_tier/outputs/ext_a_neural_audit_results.json",
    "stage5_eval/unblinded_out/stage5_split_rosters.csv.gz",
    "stage5_eval/unblinded_out/stage5_oof_predictions.csv.gz",
    "stage5_eval/unblinded_out/stage5_split_certificates.json",
    "stage5_eval/unblinded_out/sap_unblinded_analysis.json",
    "stage5_eval/unblinded_out/diagnostics_summary.json",
    "stage5_eval/v120_out/v120_cpu_diagnostics_and_a2.json",
    "stage5_eval/v120_out/ext_b_all5_unified_replay.json",
    "stage5_eval/v120_out/ext_b_all5_sirbench_vectors.npz",
    "stage5_eval/v120_out/plan_b_gbdt_exploratory.json",
    "stage5_eval/v120_out/plan_a_sirbench_baselines_v1_audit.json",
    "stage5_eval/v120_out/ae2_posthoc_sensitivity_4080.json",
]


def file_sha256(path: Path) -> str:
    h = sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def inspect_tsv(path: Path, target_id: str) -> dict:
    raw = path.read_bytes()
    crlf = raw.count(b"\r\n")
    lf = raw.count(b"\n")
    info = {
        "name": path.name,
        "bytes": len(raw),
        "sha256": sha256(raw).hexdigest(),
        "physical_lf": lf,
        "physical_crlf": crlf,
        "parsed_rows": 0,
        "unique_nonempty_ids": 0,
        "duplicate_ids": 0,
        "target_hits": [],
    }
    ids = collections.Counter()
    with path.open("r", encoding="utf-8-sig", errors="replace", newline="") as fh:
        first = fh.readline()
        if "<html" in first.lower() or "\t" not in first:
            info["skipped_non_tsv"] = True
            return info
        fh.seek(0)
        reader = csv.DictReader(fh, delimiter="\t")
        for idx, row in enumerate(reader, start=1):
            info["parsed_rows"] += 1
            rid = (row.get("ID") or "").strip()
            if rid:
                ids[rid] += 1
            if rid == target_id:
                embedded = [
                    k for k, v in row.items()
                    if isinstance(v, str) and ("\n" in v or "\r" in v)
                ]
                info["target_hits"].append({
                    "parsed_row_1based": idx,
                    "patent_ID": (row.get("patent_ID") or "").strip(),
                    "Target_Gene": (row.get("Target_Gene") or "").strip(),
                    "fields_with_embedded_newline": embedded,
                })
    info["unique_nonempty_ids"] = len(ids)
    info["duplicate_ids"] = sum(1 for c in ids.values() if c > 1)
    return info


def load_archived_windows_ids() -> list[str]:
    seen = set()
    with gzip.open(ROSTER_GZ, "rt", encoding="utf-8") as fh:
        rd = csv.DictReader(fh)
        for r in rd:
            if r["track"] == "s5_leave_family" and r["outer_role"] == "test":
                seen.add(r["row_id"])
    return sorted(seen)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache-dir", type=Path, help="Local directory holding CMsiRNAdb TSVs")
    ap.add_argument("--target-id", default=TARGET_ID)
    ap.add_argument("--out-json", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args()

    win_ids = load_archived_windows_ids()
    win_digest = sha256("\n".join(win_ids).encode("utf-8")).hexdigest()

    artifact_digests = {}
    for rel in LEDGER_ARTIFACTS:
        p = MSR_ROOT / rel
        if p.exists():
            artifact_digests[rel] = {
                "bytes": p.stat().st_size,
                "sha256": file_sha256(p),
                "sha256_short": file_sha256(p)[:12],
            }
        else:
            artifact_digests[rel] = {"missing": True}

    cache_report = None
    if args.cache_dir:
        paths = []
        bulk = args.cache_dir / "CMsiRNA_data_update.tsv"
        if bulk.exists():
            paths.append(bulk)
        gdir = args.cache_dir / "genes"
        if gdir.is_dir():
            paths.extend(sorted(gdir.glob("*.tsv")))
        for p in sorted(args.cache_dir.glob("patent_dataset_*.tsv")):
            if p not in paths:
                paths.append(p)
        per_file = [inspect_tsv(p, args.target_id) for p in paths]
        merged_ids = set()
        for p in paths:
            with p.open("r", encoding="utf-8-sig", errors="replace", newline="") as fh:
                first = fh.readline()
                if "<html" in first.lower() or "\t" not in first:
                    continue
                fh.seek(0)
                for r in csv.DictReader(fh, delimiter="\t"):
                    rid = (r.get("ID") or "").strip()
                    if rid:
                        merged_ids.add(rid)
        win_set = set(win_ids)
        cache_report = {
            "cache_dir_name": args.cache_dir.name,
            "n_tsv_files": len(paths),
            "per_file": per_file,
            "merged_unique_ids": len(merged_ids),
            "target_id_in_merged_raw": args.target_id in merged_ids,
            "target_id_in_archived_windows_roster": args.target_id in win_set,
            "windows_ids_missing_from_local_raw": sorted(win_set - merged_ids)[:20],
        }

    payload = {
        "target_id": args.target_id,
        "archived_windows_roster": {
            "n_rows": len(win_ids),
            "sorted_ids_sha256": win_digest,
            "target_id_present": args.target_id in set(win_ids),
        },
        "cache_audit": cache_report,
        "artifact_digests": artifact_digests,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved A5 provenance audit -> {args.out_json}")
    print(f"Archived Windows roster: N={len(win_ids)}, sha256={win_digest[:12]}")
    if cache_report:
        for pf in cache_report["per_file"]:
            hits = pf["target_hits"]
            print(f"  {pf['name']:32s} rows={pf['parsed_rows']:6d} ids={pf['unique_nonempty_ids']:6d} sha256={pf['sha256'][:12]} target_hits={hits}")


if __name__ == "__main__":
    main()
