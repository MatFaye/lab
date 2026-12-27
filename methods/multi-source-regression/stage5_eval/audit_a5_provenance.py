#!/usr/bin/env python3
"""Pure-CPU A5 Provenance, A4 Passenger-Overlap/Inner-Fit, and Artifact SHA-256 Audit.

Addresses AE2 blockers A4 and A5 without any GPU training or modification of locked
v1.2.2 outputs. Run from repository root:

    /opt/anaconda3/bin/python3 methods/multi-source-regression/stage5_eval/audit_a5_provenance.py \
        --cache-dir /path/to/cmsirnadb_cache

Optional: pass --fix-audit-only-default to safely update run_ae2_posthoc_sensitivity_4080.py
so --audit-only defaults to ae2_posthoc_audit_only.json instead of overwriting the completed
sensitivity JSON.
"""
from __future__ import annotations

import argparse
import collections
import csv
import gzip
from hashlib import sha256
import importlib.util
import json
from pathlib import Path
import random

SCRIPT_DIR = Path(__file__).resolve().parent
MSR_ROOT = SCRIPT_DIR.parent
PROTO_PATH = MSR_ROOT / "stage5_top_tier" / "train_cmsirnadb_modgnn_protocol.py"
AE2_SCRIPT = MSR_ROOT / "stage5_top_tier" / "run_ae2_posthoc_sensitivity_4080.py"
ROSTERS_GZ = SCRIPT_DIR / "unblinded_out" / "stage5_split_rosters.csv.gz"
DEFAULT_OUT = SCRIPT_DIR / "v120_out" / "a5_provenance_audit.json"
TARGET_MISSING_ID = "011-04-02-03888-1n-24h-32.32"

KEY_ARTIFACTS = [
    "stage5_eval/unblinded_out/stage5_split_rosters.csv.gz",
    "stage5_eval/unblinded_out/stage5_oof_predictions.csv.gz",
    "stage5_eval/unblinded_out/sap_unblinded_analysis.json",
    "stage5_eval/unblinded_out/diagnostics_summary.json",
    "stage5_eval/unblinded_out/sap_eval_crosscheck/sap_report.json",
    "stage5_eval/v120_out/v120_cpu_diagnostics_and_a2.json",
    "stage5_eval/v120_out/pnpla3_ftest_rejection_rates.json",
    "stage5_eval/v120_out/ext_b_all5_unified_replay.json",
    "stage5_eval/v120_out/plan_a_sirbench_baselines_v1_audit.json",
    "stage5_eval/v120_out/plan_b_gbdt_exploratory.json",
    "stage5_eval/v120_out/ae2_posthoc_sensitivity_4080.json",
    "stage5_top_tier/outputs/ext_a_neural_audit_results.json",
    "stage5_eval/exp1_controlled_audit_intervention.json",
]


def load_mod(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def file_sha256(path: Path) -> str:
    h = sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def inspect_cache_tsvs(cache_dir: Path, target_id: str) -> dict:
    paths = []
    bulk = cache_dir / "CMsiRNA_data_update.tsv"
    if bulk.exists():
        paths.append(bulk)
    gdir = cache_dir / "genes"
    if gdir.is_dir():
        paths.extend(sorted(gdir.glob("*.tsv")))
    for p in sorted(cache_dir.glob("patent_dataset_*.tsv")):
        if p not in paths:
            paths.append(p)

    files_info = []
    target_hits = []
    for p in paths:
        raw_bytes = p.read_bytes()
        digest = sha256(raw_bytes).hexdigest()
        phys_lines = raw_bytes.count(b"\n")
        rec_count = 0
        uniq_ids = set()
        embedded_nl_records = 0
        with p.open("r", encoding="utf-8-sig", errors="replace", newline="") as f:
            first = f.readline()
            is_valid_tsv = ("<html" not in first.lower()) and ("\t" in first)
            if is_valid_tsv:
                f.seek(0)
                rd = csv.DictReader(f, delimiter="\t")
                if rd.fieldnames and "patent_ID" in rd.fieldnames:
                    for idx, r in enumerate(rd, start=1):
                        rec_count += 1
                        rid = (r.get("ID") or "").strip()
                        if rid:
                            uniq_ids.add(rid)
                        has_emb_nl = any(
                            isinstance(v, str) and ("\n" in v or "\r" in v)
                            for v in r.values()
                        )
                        if has_emb_nl:
                            embedded_nl_records += 1
                        if rid == target_id:
                            target_hits.append(
                                {
                                    "file": str(p.relative_to(cache_dir)),
                                    "record_index_1based": idx,
                                    "has_embedded_newline": has_emb_nl,
                                    "patent_ID": (r.get("patent_ID") or "").strip(),
                                    "Target_Gene": (r.get("Target_Gene") or "").strip(),
                                    "Concentration": (r.get("Concentration") or "").strip(),
                                    "Inhibition": (r.get("Inhibition") or "").strip(),
                                    "fields_with_newline": [
                                        k for k, v in r.items()
                                        if isinstance(v, str) and ("\n" in v or "\r" in v)
                                    ],
                                }
                            )
        files_info.append(
            {
                "file": str(p.relative_to(cache_dir)),
                "size_bytes": len(raw_bytes),
                "sha256": digest,
                "physical_lf_count": phys_lines,
                "valid_tsv": is_valid_tsv,
                "parsed_records": rec_count,
                "unique_nonempty_ids": len(uniq_ids),
                "embedded_newline_records": embedded_nl_records,
            }
        )
    return {"files": files_info, "target_id": target_id, "target_hits": target_hits}


def sense_15mer_overlap_from_folds(id_to_sseq: dict[str, str], fold_rows: list[tuple[int, list[str], list[str]]]) -> dict:
    """Count test rows whose sense strand shares any 15-mer (or exact string) with train rows."""
    overlap_15_ids = set()
    overlap_exact_ids = set()
    total_test = 0
    for _, tr_ids, te_ids in fold_rows:
        total_test += len(te_ids)
        tr_exact = {id_to_sseq[i] for i in tr_ids if len(id_to_sseq.get(i, "")) >= 15}
        tr_kmers = set()
        for s in tr_exact:
            for pos in range(len(s) - 14):
                tr_kmers.add(s[pos : pos + 15])
        for tid in te_ids:
            s = id_to_sseq.get(tid, "")
            if len(s) < 15:
                continue
            if s in tr_exact:
                overlap_exact_ids.add(tid)
                overlap_15_ids.add(tid)
                continue
            for pos in range(len(s) - 14):
                if s[pos : pos + 15] in tr_kmers:
                    overlap_15_ids.add(tid)
                    break
    return {
        "n_test_rows": total_test,
        "sense_15mer_overlap_rows": len(overlap_15_ids),
        "sense_15mer_overlap_pct": round(100.0 * len(overlap_15_ids) / max(1, total_test), 2),
        "sense_exact_overlap_rows": len(overlap_exact_ids),
    }


def audit_frozen_rosters_and_inner_fit(rosters_gz: Path, id_to_sseq: dict[str, str], seeds: list[int]) -> dict:
    """Verify frozen 31,138 Windows roster IDs, passenger overlap, and Gate 2 inner-fit sizes."""
    by_track_fold = collections.defaultdict(lambda: collections.defaultdict(list))
    frozen_t1_test_ids = set()
    with gzip.open(rosters_gz, "rt", encoding="utf-8") as f:
        rd = csv.DictReader(f)
        for r in rd:
            tr = r["track"]
            fold = int(r["fold"])
            by_track_fold[tr][fold].append(r)
            if tr == "s5_leave_family" and r["outer_role"] == "test":
                frozen_t1_test_ids.add(r["row_id"])

    passenger_frozen = {}
    for tr in ("s5_leave_family", "s5_within_family_target"):
        fold_pairs = []
        for fold, rows in sorted(by_track_fold[tr].items()):
            tr_ids = [r["row_id"] for r in rows if r["outer_role"] == "dev_train_val"]
            te_ids = [r["row_id"] for r in rows if r["outer_role"] == "test"]
            fold_pairs.append((fold, tr_ids, te_ids))
        passenger_frozen[tr] = sense_15mer_overlap_from_folds(id_to_sseq, fold_pairs)

    # Gate 2 neural Matched vs Purged inner-fit size variation (Track 1, 5 folds x 9 seeds = 45)
    diffs = []
    for fold, rows in sorted(by_track_fold["s5_leave_family"].items()):
        dev_purged = [r for r in rows if r["outer_role"] == "dev_train_val"]
        dev_overlap = [r for r in rows if r["outer_role"] == "purged_15mer"]
        m_drop = len(dev_overlap)

        # Purged arm cluster grouping
        purged_by_cl = collections.defaultdict(list)
        for r in dev_purged:
            purged_by_cl[r["cluster_id"]].append(r["row_id"])
        purged_cls = sorted(purged_by_cl.keys())

        for seed in seeds:
            # Purged arm 15% cluster-blocked inner validation
            rng_p = random.Random(seed * 1009 + fold * 37)
            shuf_p = purged_cls[:]
            rng_p.shuffle(shuf_p)
            n_val_p = max(1, int(round(0.15 * len(shuf_p))))
            fit_purged = sum(len(purged_by_cl[ck]) for ck in shuf_p[n_val_p:])

            # Matched arm: remove m_drop random non-overlapping rows, retain overlap rows
            rng_del = random.Random(seed * 7919 + fold * 101)
            non_ov_idx = list(range(len(dev_purged)))
            rng_del.shuffle(non_ov_idx)
            kept_non_ov = [dev_purged[i] for i in non_ov_idx[m_drop:]]
            matched_dev = kept_non_ov + dev_overlap
            assert len(matched_dev) == len(dev_purged)

            matched_by_cl = collections.defaultdict(list)
            for r in matched_dev:
                matched_by_cl[r["cluster_id"]].append(r["row_id"])
            matched_cls = sorted(matched_by_cl.keys())
            rng_m = random.Random(seed * 1009 + fold * 37)
            shuf_m = matched_cls[:]
            rng_m.shuffle(shuf_m)
            n_val_m = max(1, int(round(0.15 * len(shuf_m))))
            fit_matched = sum(len(matched_by_cl[ck]) for ck in shuf_m[n_val_m:])

            diffs.append(fit_matched - fit_purged)

    return {
        "n_frozen_track1_ids": len(frozen_t1_test_ids),
        "frozen_track1_ids": frozen_t1_test_ids,
        "passenger_overlap_frozen_windows": passenger_frozen,
        "gate2_matched_minus_purged_inner_fit": {
            "n_fold_seed_pairs": len(diffs),
            "exact_equal_count": sum(1 for d in diffs if d == 0),
            "min_diff_rows": min(diffs),
            "max_diff_rows": max(diffs),
        },
    }


def patch_audit_only_default(script_path: Path) -> str:
    """Safely ensure --audit-only does not overwrite the completed sensitivity JSON."""
    text = script_path.read_text(encoding="utf-8")
    marker = "DEFAULT_AUDIT_OUT = MSR_ROOT"
    if marker in text:
        return "already_patched"
    old_def = 'DEFAULT_OUT = MSR_ROOT / "stage5_eval" / "v120_out" / "ae2_posthoc_sensitivity_4080.json"'
    new_def = (
        old_def
        + '\nDEFAULT_AUDIT_OUT = MSR_ROOT / "stage5_eval" / "v120_out" / "ae2_posthoc_audit_only.json"'
    )
    old_arg = '    ap.add_argument("--out-json", type=Path, default=DEFAULT_OUT)'
    new_arg = '    ap.add_argument("--out-json", type=Path, default=None)'
    old_res = '    if not args.cache_dir:'
    new_res = (
        '    if args.out_json is None:\n'
        '        args.out_json = DEFAULT_AUDIT_OUT if args.audit_only else DEFAULT_OUT\n\n'
        '    if not args.cache_dir:'
    )
    if old_def not in text or old_arg not in text or old_res not in text:
        return "pattern_not_found"
    patched = text.replace(old_def, new_def, 1).replace(old_arg, new_arg, 1).replace(old_res, new_res, 1)
    script_path.write_text(patched, encoding="utf-8")
    return "patched"


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache-dir", type=Path, required=True, help="Local CMsiRNAdb TSV cache directory")
    ap.add_argument("--out-json", type=Path, default=DEFAULT_OUT)
    ap.add_argument(
        "--fix-audit-only-default",
        action="store_true",
        help="Safely update run_ae2_posthoc_sensitivity_4080.py so --audit-only writes to ae2_posthoc_audit_only.json",
    )
    args = ap.parse_args()

    patch_status = patch_audit_only_default(AE2_SCRIPT) if args.fix_audit_only_default else "skipped"

    proto = load_mod(PROTO_PATH, "stage5_proto_a5")
    tsv_audit = inspect_cache_tsvs(args.cache_dir, TARGET_MISSING_ID)
    raw_rows = proto.load_cmsirnadb_merged(args.cache_dir)
    records, corpus_audit = proto.build_clean_s5_mod_dataset(raw_rows)

    id_to_sseq = {
        (r.get("ID") or "").strip(): proto.clean_seq(r.get("Sense_seqence") or "")
        for r in raw_rows
        if (r.get("ID") or "").strip()
    }
    cache_ids = {r["id"] for r in records}

    # Passenger-strand 15-mer overlap on current cache reconstruction
    passenger_cache = {}
    for tr in ("s5_leave_family", "s5_within_family_target"):
        folds = proto.make_zero_leak_folds(records, tr, k_folds=5)
        fold_pairs = [
            (f, [records[i]["id"] for i in tr_i], [records[i]["id"] for i in te_i])
            for f, tr_i, te_i in folds
        ]
        passenger_cache[tr] = sense_15mer_overlap_from_folds(id_to_sseq, fold_pairs)

    frozen_audit = audit_frozen_rosters_and_inner_fit(ROSTERS_GZ, id_to_sseq, proto.FRESH_PRIME_SEEDS)
    frozen_ids = frozen_audit.pop("frozen_track1_ids")

    artifact_hashes = {}
    for rel in KEY_ARTIFACTS:
        p = MSR_ROOT / rel
        if p.exists():
            artifact_hashes[rel] = {"size_bytes": p.stat().st_size, "sha256": file_sha256(p)}

    payload = {
        "audit_only_patch_status": patch_status,
        "cache_tsv_provenance": tsv_audit,
        "cache_s5_mod_audit": corpus_audit,
        "roster_diff": {
            "n_cache_ids": len(cache_ids),
            "n_frozen_windows_ids": len(frozen_ids),
            "in_cache_not_frozen": sorted(cache_ids - frozen_ids),
            "in_frozen_not_cache": sorted(frozen_ids - cache_ids),
        },
        "passenger_overlap_cache_reconstruction": passenger_cache,
        "frozen_windows_audit": frozen_audit,
        "artifact_sha256_ledger": artifact_hashes,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(payload, indent=2, ensure_ascii=False))
    print(f"\n[SAVED] {args.out_json}")


if __name__ == "__main__":
    main()
