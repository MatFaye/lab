#!/usr/bin/env python3
"""Deterministically reconstruct and verify Arm C inner train/val splits (45 fold x seed pairs).

Provenance / Scope Note
-----------------------
`stage5_top_tier/run_arm_c_canonical_4080.py` archived outer-test predictions and outer split
rosters (`arm_c_splits_manifest.csv.gz`), but did not write per-seed inner `in_tr`/`in_val`
row lists to disk during the original RTX 4080 run. Because the inner split in
`run_arm_c_canonical_4080.py` (L458-465) is 100% pure-Python deterministic given the outer
split manifest and `(fold, seed)`:

    rng = random.Random(seed * 1009 + fold * 37)
    shuf = sorted(tr_by_cl.keys())
    rng.shuffle(shuf)
    n_val_cl = max(1, int(round(0.15 * len(shuf))))

this script deterministically reconstructs all 45 `(fold, seed)` inner train/val memberships,
hard-asserts zero cluster overlap on every split, and labels every output explicitly as
`reconstructed` (code-derived replay, not a historical runtime GPU dump).

Usage
-----
  python3 reconstruct_arm_c_inner_splits.py
  python3 reconstruct_arm_c_inner_splits.py --write-summary
  python3 reconstruct_arm_c_inner_splits.py --write-row-level /tmp/arm_c_inner_reconstructed.csv.gz
"""
from __future__ import annotations

import argparse
import collections
import csv
import gzip
import hashlib
import random
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEFAULT_MANIFEST = HERE / "arm_c_splits_manifest.csv.gz"
DEFAULT_SUMMARY = HERE / "arm_c_inner_splits_reconstructed_summary.csv"
PRIME_SEEDS = (101, 103, 107, 109, 113, 127, 131, 137, 139)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_manifest(path: Path) -> list[dict[str, str]]:
    with gzip.open(path, "rt", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def reconstruct_inner_splits(
    rows: list[dict[str, str]],
    seeds: tuple[int, ...] = PRIME_SEEDS,
) -> tuple[list[dict[str, object]], dict[tuple[int, int], tuple[list[int], list[int]]]]:
    """Reconstruct all 5 x 9 inner train/val splits and verify zero cluster/family overlap."""
    summary_rows: list[dict[str, object]] = []
    memberships: dict[tuple[int, int], tuple[list[int], list[int]]] = {}

    for f_idx in range(5):
        te_idx = [i for i, r in enumerate(rows) if int(r["outer_fold"]) == f_idx]
        dev_nom = [i for i, r in enumerate(rows) if int(r["outer_fold"]) != f_idx]
        te_clusters = {rows[i]["cluster_id"] for i in te_idx}
        te_families = {rows[i]["family_id"] for i in te_idx}

        # Verify consistency with purged_in_dev_fold_<f> column in manifest
        purge_col = f"purged_in_dev_fold_{f_idx}"
        tr_idx = [i for i in dev_nom if rows[i]["cluster_id"] not in te_clusters]
        tr_idx_flag = [i for i in dev_nom if rows[i][purge_col] == "0"]
        if tr_idx != tr_idx_flag:
            raise AssertionError(f"Fold {f_idx}: cluster-derived dev indices disagree with {purge_col}")

        tr_by_cl: dict[str, list[int]] = collections.defaultdict(list)
        for idx in tr_idx:
            tr_by_cl[rows[idx]["cluster_id"]].append(idx)
        tr_cl_keys = sorted(tr_by_cl.keys())

        for seed in seeds:
            rng = random.Random(seed * 1009 + f_idx * 37)
            shuf = tr_cl_keys[:]
            rng.shuffle(shuf)
            n_val_cl = max(1, int(round(0.15 * len(shuf))))
            val_cls = set(shuf[:n_val_cl])
            fit_cls = set(shuf[n_val_cl:])

            in_val = [i for ck in val_cls for i in tr_by_cl[ck]]
            in_tr = [i for ck in shuf[n_val_cl:] for i in tr_by_cl[ck]]

            # Hard isolation assertions
            assert len(val_cls & fit_cls) == 0, f"Fold {f_idx} seed {seed}: inner cluster overlap"
            assert len(val_cls & te_clusters) == 0, f"Fold {f_idx} seed {seed}: inner val vs outer test cluster overlap"
            assert len(fit_cls & te_clusters) == 0, f"Fold {f_idx} seed {seed}: inner fit vs outer test cluster overlap"
            fit_fams = {rows[i]["family_id"] for i in in_tr}
            val_fams = {rows[i]["family_id"] for i in in_val}
            assert len((fit_fams | val_fams) & te_families) == 0, f"Fold {f_idx} seed {seed}: outer family overlap"
            assert len(in_tr) + len(in_val) == len(tr_idx), f"Fold {f_idx} seed {seed}: dev count mismatch"

            # Canonical digest of reconstructed validation cluster set
            val_cl_sha256 = hashlib.sha256("\n".join(sorted(val_cls)).encode("utf-8")).hexdigest()[:16]

            memberships[(f_idx, seed)] = (in_tr, in_val)
            summary_rows.append({
                "provenance": "reconstructed",
                "fold": f_idx,
                "seed": seed,
                "n_outer_test_rows": len(te_idx),
                "n_dev_purged_rows": len(tr_idx),
                "n_inner_fit_rows": len(in_tr),
                "n_inner_val_rows": len(in_val),
                "n_inner_fit_clusters": len(fit_cls),
                "n_inner_val_clusters": len(val_cls),
                "inner_cluster_overlap": 0,
                "outer_cluster_overlap": 0,
                "outer_family_overlap": 0,
                "val_clusters_sha256_16": val_cl_sha256,
            })

    return summary_rows, memberships


def write_summary_csv(summary_rows: list[dict[str, object]], out_path: Path) -> None:
    fieldnames = list(summary_rows[0].keys())
    with out_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(summary_rows)


def write_row_level_gz(
    rows: list[dict[str, str]],
    memberships: dict[tuple[int, int], tuple[list[int], list[int]]],
    out_path: Path,
) -> None:
    with gzip.open(out_path, "wt", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["provenance", "fold", "seed", "role", "row_idx", "row_id", "family_id", "cluster_id"])
        for (f_idx, seed), (in_tr, in_val) in sorted(memberships.items()):
            for idx in sorted(in_tr):
                r = rows[idx]
                w.writerow(["reconstructed", f_idx, seed, "inner_fit", r["row_idx"], r["row_id"], r["family_id"], r["cluster_id"]])
            for idx in sorted(in_val):
                r = rows[idx]
                w.writerow(["reconstructed", f_idx, seed, "inner_val", r["row_idx"], r["row_id"], r["family_id"], r["cluster_id"]])


def main() -> None:
    ap = argparse.ArgumentParser(description="Reconstruct and verify Arm C inner train/val splits (reconstructed).")
    ap.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST, help="Path to arm_c_splits_manifest.csv.gz")
    ap.add_argument("--write-summary", action="store_true", help=f"Write 45-row summary CSV to {DEFAULT_SUMMARY.name}")
    ap.add_argument("--summary-out", type=Path, default=DEFAULT_SUMMARY, help="Custom path for summary CSV")
    ap.add_argument("--write-row-level", type=Path, default=None, help="Optional .csv.gz path for full row-level reconstructed memberships")
    args = ap.parse_args()

    rows = load_manifest(args.manifest)
    summary_rows, memberships = reconstruct_inner_splits(rows)

    if args.write_summary:
        write_summary_csv(summary_rows, args.summary_out)
        print(f"Wrote reconstructed summary: {args.summary_out} ({len(summary_rows)} rows, SHA-256 {sha256_file(args.summary_out)[:16]}...)")

    if args.write_row_level is not None:
        write_row_level_gz(rows, memberships, args.write_row_level)
        print(f"Wrote reconstructed row-level memberships: {args.write_row_level} (SHA-256 {sha256_file(args.write_row_level)[:16]}...)")

    print(
        f"[PASS] Reconstructed {len(summary_rows)}/45 (fold, seed) Arm C inner splits "
        f"from {args.manifest.name} (N={len(rows):,}, max cluster overlap = 0)."
    )
    print(
        f"       Inner fit rows: {min(r['n_inner_fit_rows'] for r in summary_rows):,}..{max(r['n_inner_fit_rows'] for r in summary_rows):,} | "
        f"Inner val rows: {min(r['n_inner_val_rows'] for r in summary_rows):,}..{max(r['n_inner_val_rows'] for r in summary_rows):,} | "
        f"Inner val clusters: {min(r['n_inner_val_clusters'] for r in summary_rows)}..{max(r['n_inner_val_clusters'] for r in summary_rows)}"
    )
    print(
        "       Provenance: reconstructed deterministically via run_arm_c_canonical_4080.py L458-465 "
        "(code-derived replay, not a historical runtime GPU dump)."
    )


if __name__ == "__main__":
    main()
