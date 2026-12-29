#!/usr/bin/env python3
"""Arm C: Canonical Clean-Pipeline Retrospective Validation Runner (RTX 4080 CUDA).

Strictly READ-ONLY with respect to `MatFaye/lab` and `MatFaye/bench-audit`:
  - Never modifies or writes any file inside `lab` or `bench-audit`.
  - Saves all outputs (including a hash-verified raw-data snapshot, OOF predictions,
    summary JSON, Markdown report, and Jupyter walkthrough notebook) under `--out-dir`
    (default: `C:\\Users\\Fay\\arm_c_canonical_run` on Windows, `~/arm_c_canonical_run` on Unix).

What Arm C fixes end-to-end (retrospective validation of the 5-step protocol):
  1. Canonical 31,139-row ingestion: merges bulk + gene TSVs preferring complete rows over
     truncated rows (recovers the full 31,139 canonical roster even on Windows caches) and
     backs up all raw input TSVs read-only into `<out-dir>/raw_data_snapshot/`.
  2. Order-invariant canonical deduplication: sorts valid rows by `ID` before `ukey` grouping
     and uses exact group-mean `Inhibition`.
  3. Label-independent 48-family grouping: drops the inhibition-matching Union-Find edge
     (uses shared title >= 8 chars OR >= 5 shared antisense sequences only).
  4. Revised Parser v2 (`ModMapper`-first + 27-nt slots + 2D antiparallel alignment).
  5. Strict dual-strand 15-mer isolation: Union-Find clustering across BOTH antisense and
     sense 15-mers (raw cleaned AND v2-parsed bases), with hard assertions verifying
     0 family overlap, 0 guide 15-mer overlap, 0 passenger 15-mer overlap, and
     `RealizedPurge == P_min(pi)` on outer folds AND 0 cluster overlap on every inner
     train/val split.
  6. All 5 neural models (`B3`, `B4`, `M3`, `M2`, `M1`) x 5 folds x 9 prime seeds = 225 fits
     in fp32 with exact paper hyperparameters, VRAM-resident tensors, O(L) compact adjacency,
     and 5 concurrent GPU fold workers (`--workers 5`), plus deterministic `B0`, `B1`, `B2`.
  7. Automated `bench-audit` reversal check + side-by-side local comparison against `lab`
     archived Locked (v1.2.2), Arm A, and Arm B summaries + auto-generated `.ipynb` & `.md`.
"""
from __future__ import annotations

import argparse
import collections
import csv
import gzip
import hashlib
import importlib.util
import json
import math
import os
import platform
import random
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from itertools import combinations
from pathlib import Path

# Force UTF-8 output on Windows consoles to prevent GBK UnicodeEncodeError overnight
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        try:
            _stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

T8_9875 = 2.7515236
DL_TAU2_LOCKED_B4 = 0.051497
ALL5_MODELS = [
    "B3_MLP_SeqMod",
    "B4_Pos1D_SeqMod",
    "M3_ModGNN_NoCrossEdge",
    "M2_ModGNN_NoMod",
    "M1_ModGNN_Full",
]
SINGLETON_PATENT = "CN114685585A"
LONG26_PATENT = "CN108368506A"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_mod(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, str(path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load Python module from {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def default_out_dir() -> Path:
    if platform.system() == "Windows":
        fay = Path(r"<USER_HOME>")
        base = fay if fay.exists() else Path.home()
        return base / "arm_c_canonical_run"
    return Path.home() / "arm_c_canonical_run"


def auto_find_lab_dir(explicit: Path | None) -> Path:
    candidates = []
    if explicit:
        candidates.append(explicit)
    home = Path.home()
    candidates += [
        Path(r"<USER_HOME>\lab"),
        home / "lab",
        home / "Documents" / "lab",
        Path(r"D:\lab"),
    ]
    for p in candidates:
        try:
            marker = p / "methods" / "multi-source-regression" / "stage5_top_tier" / "train_cmsirnadb_modgnn_protocol.py"
            if marker.is_file():
                return p.resolve()
        except OSError:
            continue
    raise FileNotFoundError(
        "Could not locate MatFaye/lab repository. Pass --lab-dir /path/to/lab. "
        f"Searched: {[str(c) for c in candidates]}"
    )


def auto_find_bench_audit_dir(explicit: Path | None) -> Path | None:
    candidates = []
    if explicit:
        candidates.append(explicit)
    home = Path.home()
    candidates += [
        Path(r"<USER_HOME>\bench-audit"),
        home / "bench-audit",
        home / "Documents" / "bench-audit",
        Path(r"D:\bench-audit"),
    ]
    for p in candidates:
        try:
            if (p / "src" / "bench_audit" / "__init__.py").is_file():
                return p.resolve()
        except OSError:
            continue
    return None


def auto_find_cache_dir(explicit: Path | None, lab_dir: Path) -> Path:
    candidates = []
    if explicit:
        candidates.append(explicit)
    home = Path.home()
    candidates += [
        Path(r"<USER_HOME>\data\cmsirnadb_cache"),
        Path(r"<USER_HOME>\srp-hbv-gnn\.cache\cmsirnadb"),
        Path(r"<USER_HOME>\math\.cache\cmsirnadb"),
        home / "data" / "cmsirnadb_cache",
        home / "srp-hbv-gnn" / ".cache" / "cmsirnadb",
        lab_dir / ".cache" / "cmsirnadb",
        home / "Downloads",
    ]
    scored = []
    for c in candidates:
        try:
            if not c.is_dir():
                continue
            bulk = c / "CMsiRNA_data_update.tsv"
            genes = list((c / "genes").glob("*.tsv")) if (c / "genes").is_dir() else []
            flat_genes = list(c.glob("patent_dataset_*.tsv"))
            bulk_sz = bulk.stat().st_size if bulk.is_file() else 0
            gene_cnt = len(genes) + len(flat_genes)
            if bulk_sz > 1_000_000 or gene_cnt >= 5:
                # Prefer full 69.55 MB bulk TSV first, then bulk+genes
                scored.append((bulk_sz, gene_cnt, c.resolve()))
        except OSError:
            continue
    if not scored:
        raise FileNotFoundError(
            "Could not locate CMsiRNAdb cache directory with CMsiRNA_data_update.tsv. "
            f"Pass --cache-dir explicitly. Searched: {[str(c) for c in candidates]}"
        )
    scored.sort(key=lambda t: (t[0], t[1]), reverse=True)
    return scored[0][2]


def snapshot_raw_data(cache_dir: Path, out_dir: Path) -> dict:
    """Copy all raw CMsiRNAdb TSVs read-only into <out_dir>/raw_data_snapshot/ with SHA-256 manifest."""
    snap_dir = out_dir / "raw_data_snapshot"
    snap_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / "raw_data_manifest.json"

    src_files = []
    bulk = cache_dir / "CMsiRNA_data_update.tsv"
    if bulk.is_file():
        src_files.append((bulk, Path("CMsiRNA_data_update.tsv")))
    gdir = cache_dir / "genes"
    if gdir.is_dir():
        for p in sorted(gdir.glob("*.tsv")):
            src_files.append((p, Path("genes") / p.name))
    for p in sorted(cache_dir.glob("patent_dataset_*.tsv")):
        src_files.append((p, Path(p.name)))

    entries = []
    for src, rel in src_files:
        dst = snap_dir / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        src_sz = src.stat().st_size
        if (not dst.exists()) or dst.stat().st_size != src_sz:
            shutil.copy2(src, dst)
        entries.append({
            "relative_path": rel.as_posix(),
            "source_path": str(src),
            "size_bytes": src_sz,
            "sha256": sha256_file(dst),
        })

    manifest = {
        "source_cache_dir": str(cache_dir),
        "snapshot_dir": str(snap_dir),
        "n_files": len(entries),
        "files": entries,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return manifest


def load_cmsirnadb_canonical(cache_dir: Path, proto) -> tuple[list[dict], dict]:
    """Merge bulk + per-gene TSVs by unique ID, preferring complete valid rows over truncated ones.

    Fixes the 31,138 vs 31,139 Windows truncation artifact automatically even on Windows caches.
    """
    paths = []
    bulk = cache_dir / "CMsiRNA_data_update.tsv"
    if bulk.is_file():
        paths.append(bulk)
    gdir = cache_dir / "genes"
    if gdir.is_dir():
        paths.extend(sorted(gdir.glob("*.tsv")))
    for p in sorted(cache_dir.glob("patent_dataset_*.tsv")):
        if p not in paths:
            paths.append(p)
    if not paths:
        raise FileNotFoundError(f"No valid CMsiRNAdb TSV files found in {cache_dir}")

    def _row_completeness(r: dict) -> tuple[int, int]:
        has_conc = 1 if (r.get("Concentration") or "").strip() else 0
        has_inh = 1 if proto.parse_float(r.get("Inhibition")) is not None else 0
        nonempty = sum(1 for v in r.values() if (v or "").strip())
        return (has_conc + has_inh, nonempty)

    by_id: dict[str, dict] = {}
    by_id_score: dict[str, tuple[int, int]] = {}
    upgraded_truncated = 0
    total_parsed = 0

    for p in paths:
        with p.open("r", encoding="utf-8-sig", errors="replace") as f:
            first = f.readline()
            if "<html" in first.lower() or "\t" not in first:
                continue
            f.seek(0)
            rd = csv.DictReader(f, delimiter="\t")
            if not rd.fieldnames or "patent_ID" not in rd.fieldnames:
                continue
            for r in rd:
                total_parsed += 1
                rid = (r.get("ID") or "").strip()
                if not rid:
                    continue
                sc = _row_completeness(r)
                if rid not in by_id:
                    by_id[rid] = r
                    by_id_score[rid] = sc
                elif sc > by_id_score[rid]:
                    by_id[rid] = r
                    by_id_score[rid] = sc
                    upgraded_truncated += 1

    # Canonical ID sort for 100% order invariance across OS/filesystems
    ordered_ids = sorted(by_id.keys())
    rows = [by_id[rid] for rid in ordered_ids]
    info = {
        "n_source_files": len(paths),
        "total_parsed_rows": total_parsed,
        "unique_nonempty_ids": len(rows),
        "upgraded_truncated_rows": upgraded_truncated,
    }
    return rows, info


def build_arm_c_canonical_dataset(raw_rows: list[dict], proto, ae2_mod):
    """Build canonical Arm C dataset:
      - Canonical ID-sorted ukey deduplication with exact group-mean Inhibition
      - Label-independent 48-family Union-Find (title >= 8 chars OR >= 5 shared antisense)
      - Giant bipartite connected component on (source_family_id x norm_dose)
      - Parser v2 (`parse_strand_chemistry_v2`)
      - Dual-strand 15-mer Union-Find clusters across BOTH raw cleaned AND v2-parsed AS & SS strands
    """
    # 1. Filter valid molar [0, 100] rows and group by ukey (canonically sorted by ID)
    ukey_groups = collections.defaultdict(list)
    for r in raw_rows:
        pid = (r.get("patent_ID") or "").strip()
        aseq = proto.clean_seq(r.get("Antisense_seqence") or "")
        sseq = proto.clean_seq(r.get("Sense_seqence") or "")
        c_str, nm, is_molar = proto.norm_conc_nm(r.get("Concentration") or "")
        y = proto.parse_float(r.get("Inhibition"))
        if not (pid and len(aseq) >= 15 and is_molar and nm and nm > 0 and y is not None and 0.0 <= y <= 100.0):
            continue
        mod_as = (r.get("Modification_Types_Antisense_strand") or r.get("Modifications_AntiSense_strand") or "").strip()
        mod_ss = (r.get("Modification_Types_Sense_strand") or r.get("Modifications_sense_strand") or "").strip()
        ukey = (
            pid, aseq, sseq, mod_as, mod_ss, c_str,
            (r.get("Cell_Type") or "").strip().lower(),
            (r.get("Time_of_administration") or "").strip().lower(),
        )
        ukey_groups[ukey].append((r, pid, aseq, sseq, c_str, nm, y))

    # Deterministic canonical order by representative (smallest) ID
    s5_items = []
    for ukey, items in ukey_groups.items():
        items.sort(key=lambda t: (t[0].get("ID") or "").strip())
        rep_r, pid, aseq, sseq, c_str, nm, _ = items[0]
        y_mean = statistics.mean(t[6] for t in items)
        s5_items.append((rep_r, pid, aseq, sseq, c_str, nm, y_mean))
    s5_items.sort(key=lambda t: (t[0].get("ID") or "").strip())

    # 2. Label-independent patent-family Union-Find (NO inhibition-matching rule -> 48 families!)
    uf_fam = proto.UnionFind()
    seq_pids = collections.defaultdict(set)
    title_pids = collections.defaultdict(set)
    all_pids = set()
    for r, pid, aseq, _, _, _, _ in s5_items:
        all_pids.add(pid)
        uf_fam.find(pid)
        seq_pids[aseq].add(pid)
        title = (r.get("Title") or "").strip()
        if len(title) >= 8:
            title_pids[title].add(pid)

    pair_seq = collections.Counter()
    for s in seq_pids.values():
        if len(s) > 1:
            sp = sorted(s)
            for i in range(len(sp)):
                for j in range(i + 1, len(sp)):
                    pair_seq[(sp[i], sp[j])] += 1
    for (p1, p2), cnt in pair_seq.items():
        if cnt >= 5:
            uf_fam.union(p1, p2)
    for s in title_pids.values():
        if len(s) > 1:
            sp = sorted(s)
            for p in sp[1:]:
                uf_fam.union(sp[0], p)

    fam_members = collections.defaultdict(list)
    for pid in sorted(all_pids):
        fam_members[uf_fam.find(pid)].append(pid)
    root_to_fam_id = {root: f"FAM48_{idx:02d}" for idx, root in enumerate(sorted(fam_members.keys()), 1)}
    pid_to_fam = {pid: root_to_fam_id[uf_fam.find(pid)] for pid in all_pids}

    # 3. Giant bipartite connected component on (source_family_id x norm_dose)
    uf_bip = proto.UnionFind()
    for _, pid, _, _, c_str, _, _ in s5_items:
        uf_bip.union(("F", pid_to_fam[pid]), ("D", c_str))
    comp_fams = collections.defaultdict(set)
    for fam in set(pid_to_fam.values()):
        comp_fams[uf_bip.find(("F", fam))].add(fam)
    giant_fams = max(comp_fams.values(), key=len) if comp_fams else set()

    # 4. Parse every giant-component row with Parser v2 & extract 72-d tabular features
    records = []
    records_v2_chem = []
    for r, pid, aseq, sseq, c_str, nm, y_mean in s5_items:
        fam = pid_to_fam[pid]
        if fam not in giant_fams:
            continue
        as_v2 = ae2_mod.parse_strand_chemistry_v2(
            r.get("Antisense_seqence") or "",
            r.get("Modification_Types_Antisense_strand") or r.get("Modifications_AntiSense_strand") or "",
            proto.clean_seq,
        )
        ss_v2 = ae2_mod.parse_strand_chemistry_v2(
            r.get("Sense_seqence") or "",
            r.get("Modification_Types_Sense_strand") or r.get("Modifications_sense_strand") or "",
            proto.clean_seq,
        )
        log_d = math.log10(nm)
        seq_vec, seq_mod_vec = proto.extract_tabular_features(r, as_v2, ss_v2, log_d)
        as_v2_str = "".join(c["base"] for c in as_v2)
        ss_v2_str = "".join(c["base"] for c in ss_v2)
        records.append({
            "id": (r.get("ID") or "").strip(),
            "patent_id": pid,
            "source_family_id": fam,
            "gene": (r.get("Target_Gene") or "").strip(),
            "antisense": aseq,
            "sense": sseq,
            "antisense_v2": as_v2_str,
            "sense_v2": ss_v2_str,
            "dose_nm": nm,
            "log_dose": log_d,
            "y": y_mean,
            "seq_vec": seq_vec,
            "seq_mod_vec": seq_mod_vec,
        })
        records_v2_chem.append((as_v2, ss_v2))

    # 5. Dual-strand 15-mer Union-Find clustering across ALL 4 strand strings (raw AS, raw SS, v2 AS, v2 SS)
    uf_dual = proto.UnionFind()
    kmer_first: dict[str, int] = {}
    KMER = 15

    def _extract_15mers(seq_s: str) -> set[str]:
        if len(seq_s) < KMER:
            return set()
        return {seq_s[p:p + KMER] for p in range(len(seq_s) - KMER + 1)}

    for i, rec in enumerate(records):
        uf_dual.find(i)
        all_kms = (
            _extract_15mers(rec["antisense"])
            | _extract_15mers(rec["sense"])
            | _extract_15mers(rec["antisense_v2"])
            | _extract_15mers(rec["sense_v2"])
        )
        for km in all_kms:
            if km in kmer_first:
                uf_dual.union(i, kmer_first[km])
            else:
                kmer_first[km] = i

    dual_roots = sorted({uf_dual.find(i) for i in range(len(records))})
    root_to_cid = {rt: f"DUAL15_{idx:05d}" for idx, rt in enumerate(dual_roots, 1)}
    for i, rec in enumerate(records):
        rec["kmer15_cluster"] = root_to_cid[uf_dual.find(i)]

    roster_ids = [r["id"] for r in records]
    roster_sha256 = hashlib.sha256("\n".join(roster_ids).encode("utf-8")).hexdigest()

    singleton_fams = sorted({r["source_family_id"] for r in records if r["patent_id"] == SINGLETON_PATENT})
    long26_fams = sorted({r["source_family_id"] for r in records if r["patent_id"] == LONG26_PATENT})

    audit = {
        "n_roster": len(records),
        "roster_id_order_sha256": roster_sha256,
        "s5_mod_patents": len(all_pids),
        "n_families_label_independent": len(giant_fams),
        "bipartite_components": len(comp_fams),
        "n_dual_kmer15_clusters": len(dual_roots),
        "singleton_cn114685585a_family": singleton_fams[0] if singleton_fams else None,
        "long26_cn108368506a_family": long26_fams[0] if long26_fams else None,
        "family_grouping_rule": "label_independent (title >= 8 chars OR >= 5 shared antisense sequences; NO inhibition-matching edge)",
        "dedup_rule": "canonical ID sort + exact ukey group-mean Inhibition",
        "overlap_rule": "dual-strand 15-mer Union-Find over raw cleaned & v2-parsed antisense + sense strands",
    }
    return records, records_v2_chem, audit


def make_certified_dual_zero_leak_folds(records: list[dict], k_folds: int = 5):
    """Build 5 balanced leave-family-out folds with strict dual-strand 15-mer purging + P_min certificate."""
    grp_cnt = collections.Counter(r["source_family_id"] for r in records)
    sorted_grps = sorted(grp_cnt.keys(), key=lambda g: (-grp_cnt[g], g))
    k = min(k_folds, len(sorted_grps))
    loads = [0] * k
    g2f = {}
    for g in sorted_grps:
        f = min(range(k), key=lambda i: loads[i])
        g2f[g] = f
        loads[f] += grp_cnt[g]

    def _km15(s: str) -> set[str]:
        return {s[p:p + 15] for p in range(len(s) - 14)} if len(s) >= 15 else set()

    folds = []
    p_min_total = 0
    realized_purge_total = 0
    nominal_dev_total = 0
    per_fold_cert = []

    for f in range(k):
        te_idx = [i for i, r in enumerate(records) if g2f[r["source_family_id"]] == f]
        dev_nom = [i for i, r in enumerate(records) if g2f[r["source_family_id"]] != f]
        te_clusters = {records[i]["kmer15_cluster"] for i in te_idx}
        tr_idx = [i for i in dev_nom if records[i]["kmer15_cluster"] not in te_clusters]

        purged_here = len(dev_nom) - len(tr_idx)
        # Theoretical P_min(pi) = sum_{c in C(F_f)} |{i not in F_f : cluster(i) == c}|
        p_min_here = sum(1 for i in dev_nom if records[i]["kmer15_cluster"] in te_clusters)
        assert purged_here == p_min_here, f"Fold {f}: RealizedPurge {purged_here} != P_min {p_min_here}"

        # Hard zero-leak assertions across family, cluster, guide 15-mer (raw & v2), passenger 15-mer (raw & v2)
        tr_fams = {records[i]["source_family_id"] for i in tr_idx}
        te_fams = {records[i]["source_family_id"] for i in te_idx}
        assert len(tr_fams & te_fams) == 0, f"Fold {f}: family leak!"
        assert len({records[i]["kmer15_cluster"] for i in tr_idx} & te_clusters) == 0, f"Fold {f}: cluster leak!"

        for field in ("antisense", "sense", "antisense_v2", "sense_v2"):
            tr_km = set()
            for i in tr_idx:
                tr_km.update(_km15(records[i][field]))
            te_km = set()
            for i in te_idx:
                te_km.update(_km15(records[i][field]))
            assert len(tr_km & te_km) == 0, f"Fold {f}: residual 15-mer overlap on {field}!"

        nominal_dev_total += len(dev_nom)
        p_min_total += p_min_here
        realized_purge_total += purged_here
        per_fold_cert.append({
            "fold": f,
            "n_test": len(te_idx),
            "n_dev_nominal": len(dev_nom),
            "n_dev_purged_retained": len(tr_idx),
            "purged_rows": purged_here,
            "p_min": p_min_here,
            "n_test_families": len(te_fams),
        })
        folds.append((f, tr_idx, te_idx))

    cert = {
        "k_folds": k,
        "nominal_dev_positions": nominal_dev_total,
        "p_min_total": p_min_total,
        "realized_purge_total": realized_purge_total,
        "excess_purge": realized_purge_total - p_min_total,
        "purge_pct": round(100.0 * realized_purge_total / max(1, nominal_dev_total), 2),
        "zero_family_overlap_verified": True,
        "zero_guide_15mer_overlap_raw_and_v2_verified": True,
        "zero_passenger_15mer_overlap_raw_and_v2_verified": True,
        "per_fold": per_fold_cert,
    }
    return folds, cert


def prelock_leverage_audit(records: list[dict], singleton_fam: str | None) -> dict:
    """Compute exact design-side group-size leverage Lambda_g = n_bar / n_g before unblinding."""
    N = len(records)
    counts = collections.Counter(r["source_family_id"] for r in records)
    G = len(counts)
    n_bar = N / G
    n_h = G / sum(1.0 / n for n in counts.values())
    n_s = sum(n * n for n in counts.values()) / N
    top5 = sorted(counts.items(), key=lambda kv: (kv[1], kv[0]))[:5]
    top_lev = [
        {"family_id": g, "n_g": n, "row_share_pct": round(100.0 * n / N, 4),
         "equal_family_share_pct": round(100.0 / G, 4), "leverage": round(n_bar / n, 2)}
        for g, n in top5
    ]
    out = {
        "N": N, "G": G, "n_bar": round(n_bar, 2), "n_H": round(n_h, 2), "n_S": round(n_s, 2),
        "max_leverage": round(n_bar / min(counts.values()), 2),
        "highest_leverage_families": top_lev,
    }
    if singleton_fam and singleton_fam in counts:
        ns = counts[singleton_fam]
        out["singleton_cn114685585a"] = {
            "family_id": singleton_fam, "n_g": ns, "leverage": round(n_bar / ns, 2)
        }
    return out


def run_gpu_arm_c_all5(records, records_v2_chem, folds, model_names, seeds, epochs, batch_size,
                       device_arg, run_dir: Path, proto, ae2_mod, fold_subset=None):
    """Train all 5 neural models (B3, B4, M3, M2, M1) on canonical Arm C folds in fp32."""
    import numpy as np
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    if device_arg == "auto":
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_arg)
    use_cuda = device.type == "cuda"
    if use_cuda:
        torch.set_float32_matmul_precision("high")
    dev_name = torch.cuda.get_device_name(0) if use_cuda else str(device)
    active_folds = [ft for ft in folds if fold_subset is None or ft[0] in fold_subset]
    print(
        f"\n=== [ARM C CANONICAL GPU fp32] folds={[ft[0] for ft in active_folds]} | "
        f"device={device} ({dev_name}) | N={len(records):,} | models={len(model_names)} | seeds={len(seeds)} ===",
        flush=True,
    )

    N = len(records)
    MAX_STRAND_LEN_V2 = ae2_mod.MAX_STRAND_LEN_V2
    MAX_NODES_V2 = ae2_mod.MAX_NODES_V2
    NODE_FEAT_DIM = ae2_mod.NODE_FEAT_DIM
    NUM_RELATIONS = ae2_mod.NUM_RELATIONS
    MOD_FEAT_SLICE = ae2_mod.MOD_FEAT_SLICE

    tab_np = np.asarray([r["seq_mod_vec"] for r in records], dtype=np.float32)
    dose_np = np.asarray([[r["log_dose"], r["log_dose"] ** 2] for r in records], dtype=np.float32)
    y_np = np.asarray([r["y"] / 100.0 for r in records], dtype=np.float32)

    X_graph_np = np.zeros((N, MAX_NODES_V2, NODE_FEAT_DIM), dtype=np.float32)
    mask_np = np.zeros((N, MAX_NODES_V2), dtype=np.float32)
    bb_prev_np = np.zeros((N, 2, MAX_NODES_V2), dtype=np.float32)
    bb_next_np = np.zeros((N, 2, MAX_NODES_V2), dtype=np.float32)
    pair_idx_np = np.zeros((N, MAX_NODES_V2), dtype=np.int64)
    pair_w_np = np.zeros((N, 2, MAX_NODES_V2), dtype=np.float32)

    for i, (as_v2, ss_v2) in enumerate(records_v2_chem):
        Xg, mg, edges, _ = ae2_mod.build_duplex_graph_arrays_v2(
            as_v2, ss_v2, proto.is_wc_pair, proto.is_wobble_pair
        )
        X_graph_np[i] = Xg
        mask_np[i] = mg
        bp, bn, pi, pw = ae2_mod.edges_to_compact_arrays(edges)
        bb_prev_np[i] = bp
        bb_next_np[i] = bn
        pair_idx_np[i] = pi
        pair_w_np[i] = pw

    tab_t_raw = torch.from_numpy(tab_np).to(device)
    X_graph_t = torch.from_numpy(X_graph_np).to(device)
    mask_t = torch.from_numpy(mask_np).to(device)
    bb_prev_t = torch.from_numpy(bb_prev_np).to(device)
    bb_next_t = torch.from_numpy(bb_next_np).to(device)
    pair_idx_t = torch.from_numpy(pair_idx_np).to(device)
    pair_w_t = torch.from_numpy(pair_w_np).to(device)
    dose_t_raw = torch.from_numpy(dose_np).to(device)
    y_t = torch.from_numpy(y_np).to(device)

    class MLPSeqMod(nn.Module):
        kind = "tab"

        def __init__(self, in_dim: int, hidden: int = 128):
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(in_dim, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Dropout(0.15),
                nn.Linear(hidden, hidden // 2), nn.LayerNorm(hidden // 2), nn.GELU(), nn.Dropout(0.10),
                nn.Linear(hidden // 2, 1),
            )

        def forward(self, tab, xg, adj_pack, mask, dose):
            return self.net(tab).squeeze(-1)

    class Pos1DSeqModV2(nn.Module):
        kind = "pos1d"

        def __init__(self, in_dim: int = NODE_FEAT_DIM, hidden: int = 64):
            super().__init__()
            self.in_proj = nn.Sequential(nn.Linear(in_dim, hidden), nn.LayerNorm(hidden), nn.GELU())
            self.conv1 = nn.Conv1d(hidden, hidden, kernel_size=3, padding=1)
            self.conv2 = nn.Conv1d(hidden, hidden, kernel_size=3, padding=1)
            self.conv3 = nn.Conv1d(hidden, hidden, kernel_size=3, padding=1)
            self.norms = nn.ModuleList([nn.LayerNorm(hidden) for _ in range(3)])
            self.attn_gate = nn.Linear(hidden, 1)
            self.film = nn.Sequential(nn.Linear(2, hidden), nn.GELU(), nn.Linear(hidden, hidden * 2))
            self.head = nn.Sequential(
                nn.Linear(hidden * 2 + 2, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Dropout(0.15), nn.Linear(hidden, 1)
            )

        def forward(self, tab, xg, adj_pack, mask, dose):
            B = xg.shape[0]
            h = self.in_proj(xg) * mask.unsqueeze(-1)
            H = h.shape[-1]
            for conv, ln in zip((self.conv1, self.conv2, self.conv3), self.norms):
                h_2s = h.view(B * 2, MAX_STRAND_LEN_V2, H).transpose(1, 2)
                msg = conv(h_2s).transpose(1, 2).reshape(B, MAX_NODES_V2, H)
                h = F.gelu(ln(h + F.dropout(msg, p=0.10, training=self.training))) * mask.unsqueeze(-1)
            logits = self.attn_gate(h).squeeze(-1).masked_fill(mask < 0.5, -1e9)
            alpha = torch.softmax(logits, dim=-1).unsqueeze(-1)
            g_attn = (h * alpha).sum(dim=1)
            g_mean = (h * mask.unsqueeze(-1)).sum(dim=1) / mask.sum(dim=1, keepdim=True).clamp(min=1.0)
            gamma, beta = self.film(dose).chunk(2, dim=-1)
            g_attn = g_attn * (1.0 + 0.2 * torch.tanh(gamma)) + 0.2 * beta
            return self.head(torch.cat([g_attn, g_mean, dose], dim=-1)).squeeze(-1)

    class RelationalModGNNV2(nn.Module):
        kind = "gnn"

        def __init__(self, in_dim: int = NODE_FEAT_DIM, hidden: int = 64, layers: int = 3,
                     zero_mods: bool = False, zero_cross_edges: bool = False):
            super().__init__()
            self.zero_mods = zero_mods
            self.zero_cross_edges = zero_cross_edges
            self.in_proj = nn.Sequential(nn.Linear(in_dim, hidden), nn.LayerNorm(hidden), nn.GELU())
            self.self_lin = nn.ModuleList([nn.Linear(hidden, hidden) for _ in range(layers)])
            self.rel_lin = nn.ModuleList([
                nn.ModuleList([nn.Linear(hidden, hidden, bias=False) for _ in range(NUM_RELATIONS)])
                for _ in range(layers)
            ])
            self.norms = nn.ModuleList([nn.LayerNorm(hidden) for _ in range(layers)])
            self.attn_gate = nn.Linear(hidden, 1)
            self.film = nn.Sequential(nn.Linear(2, hidden), nn.GELU(), nn.Linear(hidden, hidden * 2))
            self.head = nn.Sequential(
                nn.Linear(hidden * 2 + 2, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Dropout(0.15), nn.Linear(hidden, 1)
            )

        def forward(self, tab, xg, adj_pack, mask, dose):
            bp, bn, pidx, pw = adj_pack
            if self.zero_mods:
                xg = xg.clone()
                xg[:, :, MOD_FEAT_SLICE] = 0.0
                bp0 = torch.clamp(bp[:, 0] + bp[:, 1], max=1.0).unsqueeze(-1)
                bn0 = torch.clamp(bn[:, 0] + bn[:, 1], max=1.0).unsqueeze(-1)
                bp1 = None
                bn1 = None
            else:
                bp0, bp1 = bp[:, 0].unsqueeze(-1), bp[:, 1].unsqueeze(-1)
                bn0, bn1 = bn[:, 0].unsqueeze(-1), bn[:, 1].unsqueeze(-1)
            pw0 = None if self.zero_cross_edges else pw[:, 0].unsqueeze(-1)
            pw1 = None if self.zero_cross_edges else pw[:, 1].unsqueeze(-1)

            h = self.in_proj(xg) * mask.unsqueeze(-1)
            H = h.shape[-1]
            pidx_exp = None if self.zero_cross_edges else pidx.unsqueeze(-1).expand(-1, -1, H)
            z_pad = h.new_zeros((h.shape[0], 1, H))

            for l_idx in range(len(self.self_lin)):
                msg = self.self_lin[l_idx](h)
                h_prev = torch.cat([z_pad, h[:, :-1, :]], dim=1)
                h_next = torch.cat([h[:, 1:, :], z_pad], dim=1)
                nbr0 = bp0 * h_prev + bn0 * h_next
                msg = msg + self.rel_lin[l_idx][0](nbr0)
                if bp1 is not None:
                    nbr1 = bp1 * h_prev + bn1 * h_next
                    msg = msg + self.rel_lin[l_idx][1](nbr1)
                if not self.zero_cross_edges:
                    h_pair = h.gather(1, pidx_exp)
                    msg = msg + self.rel_lin[l_idx][2](pw0 * h_pair) + self.rel_lin[l_idx][3](pw1 * h_pair)
                h = F.gelu(self.norms[l_idx](h + F.dropout(msg, p=0.10, training=self.training))) * mask.unsqueeze(-1)

            logits = self.attn_gate(h).squeeze(-1).masked_fill(mask < 0.5, -1e9)
            alpha = torch.softmax(logits, dim=-1).unsqueeze(-1)
            g_attn = (h * alpha).sum(dim=1)
            g_mean = (h * mask.unsqueeze(-1)).sum(dim=1) / mask.sum(dim=1, keepdim=True).clamp(min=1.0)
            gamma, beta = self.film(dose).chunk(2, dim=-1)
            g_attn = g_attn * (1.0 + 0.2 * torch.tanh(gamma)) + 0.2 * beta
            return self.head(torch.cat([g_attn, g_mean, dose], dim=-1)).squeeze(-1)

    ctors = {
        "B3_MLP_SeqMod": lambda: MLPSeqMod(tab_np.shape[1], hidden=128),
        "B4_Pos1D_SeqMod": lambda: Pos1DSeqModV2(NODE_FEAT_DIM, hidden=64),
        "M3_ModGNN_NoCrossEdge": lambda: RelationalModGNNV2(NODE_FEAT_DIM, hidden=64, layers=3, zero_cross_edges=True),
        "M2_ModGNN_NoMod": lambda: RelationalModGNNV2(NODE_FEAT_DIM, hidden=64, layers=3, zero_mods=True),
        "M1_ModGNN_Full": lambda: RelationalModGNNV2(NODE_FEAT_DIM, hidden=64, layers=3, zero_mods=False),
    }

    def slice_adj(idx_t):
        return (bb_prev_t[idx_t], bb_next_t[idx_t], pair_idx_t[idx_t], pair_w_t[idx_t])

    run_dir.mkdir(parents=True, exist_ok=True)
    total_jobs = len(model_names) * len(active_folds) * len(seeds)
    done_jobs = 0
    ran_times = []
    preds_store = {m: {s: {} for s in seeds} for m in model_names}

    for mname in model_names:
        ctor = ctors[mname]
        for f, tr_idx, te_idx in active_folds:
            tr_idx_t = torch.tensor(tr_idx, dtype=torch.long, device=device)
            te_t = torch.tensor(te_idx, dtype=torch.long, device=device)
            tab_mu = tab_t_raw[tr_idx_t].mean(dim=0, keepdim=True)
            tab_sd = tab_t_raw[tr_idx_t].std(dim=0, keepdim=True).clamp(min=1e-5)
            tab_t = (tab_t_raw - tab_mu) / tab_sd
            dose_mu = dose_t_raw[tr_idx_t].mean(dim=0, keepdim=True)
            dose_sd = dose_t_raw[tr_idx_t].std(dim=0, keepdim=True).clamp(min=1e-5)
            dose_t = (dose_t_raw - dose_mu) / dose_sd

            te_tab, te_X, te_mask, te_dose, te_y = tab_t[te_t], X_graph_t[te_t], mask_t[te_t], dose_t[te_t], y_t[te_t]
            te_adj = slice_adj(te_t) if mname.startswith("M") else None

            tr_by_cl = collections.defaultdict(list)
            for idx in tr_idx:
                tr_by_cl[records[idx]["kmer15_cluster"]].append(idx)
            tr_cl_keys = sorted(tr_by_cl.keys())

            for seed in seeds:
                job_dir = run_dir / mname / f"fold_{f}" / f"seed_{seed}"
                done_flag = job_dir / "preds.json"
                done_jobs += 1
                bar_n = int(20 * done_jobs / max(1, total_jobs))
                bar = "#" * bar_n + "-" * (20 - bar_n)

                if done_flag.exists():
                    saved = json.loads(done_flag.read_text(encoding="utf-8"))
                    for k_s, v_p in saved["preds"].items():
                        preds_store[mname][seed][int(k_s)] = float(v_p)
                    if fold_subset is None:
                        print(f"[{bar}] {done_jobs:3d}/{total_jobs} SKIP {mname:21s} f={f} s={seed} mae={saved['ho_mae_pp']:.2f}", flush=True)
                    continue

                t0 = time.time()
                rng = random.Random(seed * 1009 + f * 37)
                shuf = tr_cl_keys[:]
                rng.shuffle(shuf)
                n_val_cl = max(1, int(round(0.15 * len(shuf))))
                val_cls = set(shuf[:n_val_cl])
                in_val = [i for ck in val_cls for i in tr_by_cl[ck]]
                in_tr = [i for ck in shuf[n_val_cl:] for i in tr_by_cl[ck]]
                # Hard inner dual-strand cluster isolation check!
                assert len({records[i]["kmer15_cluster"] for i in in_tr} & {records[i]["kmer15_cluster"] for i in in_val}) == 0

                torch.manual_seed(seed)
                np.random.seed(seed)
                if use_cuda:
                    torch.cuda.manual_seed_all(seed)

                model = ctor().to(device)
                opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-3)
                sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))

                in_tr_t = torch.tensor(in_tr, dtype=torch.long, device=device)
                in_val_t = torch.tensor(in_val, dtype=torch.long, device=device)

                tr_tab, tr_X, tr_mask, tr_dose, tr_y = (
                    tab_t[in_tr_t], X_graph_t[in_tr_t], mask_t[in_tr_t], dose_t[in_tr_t], y_t[in_tr_t]
                )
                va_tab, va_X, va_mask, va_dose, va_y = (
                    tab_t[in_val_t], X_graph_t[in_val_t], mask_t[in_val_t], dose_t[in_val_t], y_t[in_val_t]
                )
                uses_adj = (model.kind == "gnn")
                if uses_adj:
                    tr_bp, tr_bn, tr_pi, tr_pw = slice_adj(in_tr_t)
                    va_adj = slice_adj(in_val_t)
                else:
                    va_adj = None

                n_tr = len(in_tr)
                best_val_mae = 1e9
                best_ho_preds_t = None
                best_ho_mae = 1e9
                best_ep = 1

                for ep in range(1, epochs + 1):
                    model.train()
                    perm = torch.randperm(n_tr, device=device)
                    ep_tab = tr_tab[perm] if model.kind == "tab" else None
                    ep_X = tr_X[perm] if model.kind != "tab" else None
                    ep_m = tr_mask[perm] if model.kind != "tab" else None
                    ep_d = tr_dose[perm] if model.kind != "tab" else None
                    ep_y = tr_y[perm]
                    if uses_adj:
                        ep_bp, ep_bn, ep_pi, ep_pw = tr_bp[perm], tr_bn[perm], tr_pi[perm], tr_pw[perm]
                    for start in range(0, n_tr, batch_size):
                        end = start + batch_size
                        adj_b = (ep_bp[start:end], ep_bn[start:end], ep_pi[start:end], ep_pw[start:end]) if uses_adj else None
                        opt.zero_grad(set_to_none=True)
                        pred = model(
                            ep_tab[start:end] if ep_tab is not None else None,
                            ep_X[start:end] if ep_X is not None else None,
                            adj_b,
                            ep_m[start:end] if ep_m is not None else None,
                            ep_d[start:end] if ep_d is not None else None,
                        )
                        loss = F.smooth_l1_loss(pred, ep_y[start:end], beta=0.08)
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                        opt.step()
                    sched.step()

                    model.eval()
                    with torch.inference_mode():
                        vp = model(va_tab, va_X, va_adj, va_mask, va_dose)
                        v_mae = float((vp - va_y).abs().mean().item() * 100.0)
                        if v_mae < best_val_mae:
                            best_val_mae = v_mae
                            tp = model(te_tab, te_X, te_adj, te_mask, te_dose)
                            best_ho_mae = float((tp - te_y).abs().mean().item() * 100.0)
                            best_ep = ep
                            best_ho_preds_t = tp.clone()

                best_ho_preds = (best_ho_preds_t.cpu().numpy() * 100.0).tolist()
                job_dir.mkdir(parents=True, exist_ok=True)
                pred_map = {str(idx): round(float(pv), 4) for idx, pv in zip(te_idx, best_ho_preds)}
                done_flag.write_text(json.dumps({
                    "arm": "arm_c_canonical", "model": mname, "fold": f, "seed": seed,
                    "best_ep": best_ep, "val_mae_pp": round(best_val_mae, 3),
                    "ho_mae_pp": round(best_ho_mae, 3), "preds": pred_map,
                }), encoding="utf-8")
                for idx, pv in zip(te_idx, best_ho_preds):
                    preds_store[mname][seed][idx] = float(pv)

                dt = time.time() - t0
                ran_times.append(dt)
                rem = (total_jobs - done_jobs) * (sum(ran_times[-12:]) / len(ran_times[-12:])) / 60.0
                print(
                    f"[F{f} {bar}] {done_jobs:3d}/{total_jobs} (ETA {rem:4.1f}m) "
                    f"arm_c:{mname:21s} f={f} s={seed} ep={best_ep:02d} ho_mae={best_ho_mae:5.2f} ({dt:.1f}s)",
                    flush=True,
                )

    return preds_store if fold_subset is None else None


def evaluate_arm_c(records, preds_by_model, seeds, singleton_fam: str | None, long26_fam: str | None) -> dict:
    """Evaluate all 5 neural models across Equal-Family, LOFO-no-singleton, Equal-Row, Equal-Cluster, MedAE, EB."""
    import numpy as np

    N = len(records)
    y_arr = np.asarray([r["y"] for r in records], dtype=np.float64)
    fams = sorted({r["source_family_id"] for r in records})
    clusters = sorted({r["kmer15_cluster"] for r in records})
    fam_idx = {g: np.array([i for i, r in enumerate(records) if r["source_family_id"] == g], dtype=int) for g in fams}
    clu_idx = {c: np.array([i for i, r in enumerate(records) if r["kmer15_cluster"] == c], dtype=int) for c in clusters}
    fam_n = np.array([len(fam_idx[g]) for g in fams], dtype=np.float64)
    fams_no_sing = [g for g in fams if g != singleton_fam] if singleton_fam else fams

    w_eb = 1.0 / (1.0 / fam_n + DL_TAU2_LOCKED_B4)
    w_eb /= w_eb.sum()

    model_metrics = {}
    per_seed_fam_mae = {}
    for mname, seed_map in preds_by_model.items():
        ef_l, no_s_l, er_l, ec_l, med_l, eb_l, sing_l, l26_l = ([] for _ in range(8))
        per_seed_fam_mae[mname] = {}
        for s in seeds:
            p = np.asarray([seed_map[s][i] for i in range(N)], dtype=np.float64)
            ae = np.abs(p - y_arr)
            f_maes = np.array([float(np.mean(ae[fam_idx[g]])) for g in fams], dtype=np.float64)
            per_seed_fam_mae[mname][s] = f_maes
            ef_l.append(float(np.mean(f_maes)))
            no_s_l.append(float(np.mean([float(np.mean(ae[fam_idx[g]])) for g in fams_no_sing])))
            er_l.append(float(np.mean(ae)))
            ec_l.append(float(np.mean([float(np.mean(ae[clu_idx[c]])) for c in clusters])))
            med_l.append(float(np.median(ae)))
            eb_l.append(float(np.sum(w_eb * f_maes)))
            if singleton_fam and singleton_fam in fam_idx:
                sing_l.append(float(np.mean(ae[fam_idx[singleton_fam]])))
            if long26_fam and long26_fam in fam_idx:
                l26_l.append(float(np.mean(ae[fam_idx[long26_fam]])))

        sd_fn = lambda xs: round(float(np.std(xs, ddof=1)), 4) if len(xs) > 1 else 0.0
        entry = {
            "equal_family_mae_mean": round(float(np.mean(ef_l)), 4),
            "equal_family_mae_sd": sd_fn(ef_l),
            "lofo_no_singleton_mae_mean": round(float(np.mean(no_s_l)), 4),
            "lofo_no_singleton_mae_sd": sd_fn(no_s_l),
            "equal_row_mae_mean": round(float(np.mean(er_l)), 4),
            "equal_row_mae_sd": sd_fn(er_l),
            "equal_cluster_mae_mean": round(float(np.mean(ec_l)), 4),
            "equal_cluster_mae_sd": sd_fn(ec_l),
            "medae_mean": round(float(np.mean(med_l)), 4),
            "eb_tau051_mae_mean": round(float(np.mean(eb_l)), 4),
        }
        if sing_l:
            entry["singleton_cn114685585a_mae_mean"] = round(float(np.mean(sing_l)), 4)
        if l26_l:
            entry["long26_cn108368506a_mae_mean"] = round(float(np.mean(l26_l)), 4)
        model_metrics[mname] = entry

    def paired_t(vals_a, vals_b):
        d = np.asarray(vals_a, dtype=np.float64) - np.asarray(vals_b, dtype=np.float64)
        mu = float(np.mean(d))
        sd = float(np.std(d, ddof=1)) if len(d) > 1 else 0.0
        hw = T8_9875 * sd / math.sqrt(len(d)) if len(d) > 1 else 0.0
        lo, hi = mu - hw, mu + hw
        if hi < -0.50:
            verdict = "MATERIAL_SUPERIORITY"
        elif lo > 0.50:
            verdict = "MATERIAL_INFERIORITY"
        elif lo >= -0.50 and hi <= 0.50:
            verdict = "PRACTICAL_EQUIVALENCE"
        else:
            verdict = "INCONCLUSIVE"
        return {
            "mean_delta_pp": round(mu, 4),
            "sd_pp": round(sd, 4),
            "sim95_ci_lo": round(lo, 4),
            "sim95_ci_hi": round(hi, 4),
            "four_region_verdict": verdict,
            "per_seed_deltas": [round(float(x), 4) for x in d],
        }

    pairs = [
        ("M1_ModGNN_Full", "B4_Pos1D_SeqMod"),
        ("M1_ModGNN_Full", "M3_ModGNN_NoCrossEdge"),
        ("M1_ModGNN_Full", "M2_ModGNN_NoMod"),
        ("B3_MLP_SeqMod", "M1_ModGNN_Full"),
        ("B3_MLP_SeqMod", "B4_Pos1D_SeqMod"),
    ]
    contrasts = {}
    for a, b in pairs:
        if a not in preds_by_model or b not in preds_by_model:
            continue
        ef_a, ef_b, ns_a, ns_b, er_a, er_b, ec_a, ec_b, eb_a, eb_b = ([] for _ in range(10))
        for s in seeds:
            pa = np.asarray([preds_by_model[a][s][i] for i in range(N)], dtype=np.float64)
            pb = np.asarray([preds_by_model[b][s][i] for i in range(N)], dtype=np.float64)
            aea, aeb = np.abs(pa - y_arr), np.abs(pb - y_arr)
            fma, fmb = per_seed_fam_mae[a][s], per_seed_fam_mae[b][s]
            ef_a.append(float(np.mean(fma)))
            ef_b.append(float(np.mean(fmb)))
            ns_a.append(float(np.mean([float(np.mean(aea[fam_idx[g]])) for g in fams_no_sing])))
            ns_b.append(float(np.mean([float(np.mean(aeb[fam_idx[g]])) for g in fams_no_sing])))
            er_a.append(float(np.mean(aea)))
            er_b.append(float(np.mean(aeb)))
            ec_a.append(float(np.mean([float(np.mean(aea[clu_idx[c]])) for c in clusters])))
            ec_b.append(float(np.mean([float(np.mean(aeb[clu_idx[c]])) for c in clusters])))
            eb_a.append(float(np.sum(w_eb * fma)))
            eb_b.append(float(np.sum(w_eb * fmb)))
        cname = f"{a.split('_')[0]}_minus_{b.split('_')[0]}"
        contrasts[cname] = {
            "equal_family": paired_t(ef_a, ef_b),
            "lofo_no_singleton": paired_t(ns_a, ns_b),
            "equal_row": paired_t(er_a, er_b),
            "equal_cluster": paired_t(ec_a, ec_b),
            "eb_tau051": paired_t(eb_a, eb_b),
        }

    rankings = {
        metric: sorted(model_metrics.keys(), key=lambda m: model_metrics[m][metric])
        for metric in ("equal_family_mae_mean", "equal_row_mae_mean", "equal_cluster_mae_mean")
    }
    return {
        "n_families": len(fams),
        "n_clusters": len(clusters),
        "rankings": rankings,
        "models": model_metrics,
        "contrasts": contrasts,
    }


def run_bench_audit_check(oof_gz: Path, bench_audit_dir: Path | None) -> dict:
    """Run bench-audit (read-only from bench-audit/src or installed benchlint) on Arm C OOF predictions."""
    if bench_audit_dir is not None:
        src_str = str(bench_audit_dir / "src")
        if src_str not in sys.path:
            sys.path.insert(0, src_str)
    try:
        import bench_audit
        from bench_audit import Table, audit_rankings
    except Exception as exc:
        return {"status": "skipped", "reason": f"bench_audit not importable: {exc}"}

    fields = ("model", "seed", "family_id", "cluster_id", "y_true", "y_pred")
    cols = {k: [] for k in fields}
    lines = []
    with gzip.open(oof_gz, "rt", encoding="utf-8", newline="") as f:
        rd = csv.reader(f)
        hdr = next(rd)
        idxs = [hdr.index(k) for k in fields]
        for row in rd:
            lines.append(rd.line_num)
            for k, idx in zip(fields, idxs):
                cols[k].append(row[idx] if k in ("y_true", "y_pred") else sys.intern(row[idx]))

    tbl = Table(cols, lines)
    res = audit_rankings(tbl, "model", "family_id", "y_true", "y_pred", seed_col="seed", cluster_col="cluster_id")

    weights = ("group_macro", "row_weighted", "cluster_macro")
    ranks = {}
    for item in res["models"]:
        short = item["model"].split("_")[0]
        ranks[short] = tuple(item["mae"][w]["rank"] for w in weights)
    pairs = list(combinations(sorted(ranks), 2))
    changed = set()
    for a, b in pairs:
        for i, j in ((0, 1), (1, 2), (0, 2)):
            if (ranks[a][i] - ranks[b][i]) * (ranks[a][j] - ranks[b][j]) < 0:
                changed.add((a, b))
    return {
        "status": "ok",
        "bench_audit_version": getattr(bench_audit, "__version__", "unknown"),
        "n_rows_per_run": res["n_rows_per_run"],
        "n_groups": res["n_groups"],
        "n_clusters": res["n_clusters"],
        "n_models": res["n_models"],
        "warnings": res["warnings"],
        "mae_ranks_family_row_cluster": {k: list(v) for k, v in sorted(ranks.items())},
        "distinct_reversing_pairs_count": len(changed),
        "total_pairs": len(pairs),
        "distinct_reversing_pairs": [f"{a}-{b}" for a, b in sorted(changed)],
        "api_rank_flips_count": len(res["rank_flips"]),
    }


def load_lab_readonly_comparison(lab_dir: Path, arm_c_eval: dict) -> dict:
    """Read-only comparison of Arm C vs. archived Locked v1.2.2, Arm A, and Arm B in MatFaye/lab."""
    msr = lab_dir / "methods" / "multi-source-regression"
    comp = {}

    sap_path = msr / "stage5_eval" / "unblinded_out" / "sap_unblinded_analysis.json"
    if sap_path.is_file():
        sap = json.loads(sap_path.read_text(encoding="utf-8"))
        t1 = sap.get("tracks", {}).get("s5_leave_family", {})
        models = t1.get("models", {})
        comp["locked_v122_31138_45fam"] = {
            m: {
                "equal_family": round(models[m]["primary_mae_mean"], 4),
                "equal_row": round(models[m]["row_weighted_mae_mean"], 4),
                "equal_cluster": round(models[m]["cluster_macro_mae_mean"], 4),
            }
            for m in ALL5_MODELS if m in models
        }

    v127_path = msr / "stage5_eval" / "v120_out" / "ae2_posthoc_v127_summary.json"
    if v127_path.is_file():
        v127 = json.loads(v127_path.read_text(encoding="utf-8"))
        for arm_key in ("arm_a_repr_fix_locked_y", "arm_b_repr_fix_ukey_mean_y"):
            ad = v127.get("arms", {}).get(arm_key, {})
            if ad:
                comp[arm_key] = {
                    "rankings": ad.get("rankings"),
                    "models": {
                        m: {
                            "equal_family": d.get("equal_family_mae_mean"),
                            "equal_row": d.get("equal_row_mae_mean"),
                            "equal_cluster": d.get("equal_cluster_mae_mean"),
                        }
                        for m, d in ad.get("models", {}).items()
                    },
                    "contrasts": {
                        c: d.get("equal_family")
                        for c, d in ad.get("contrasts", {}).items()
                    },
                }

    comp["arm_c_canonical_clean_pipeline"] = {
        "rankings": arm_c_eval["rankings"],
        "models": {
            m: {
                "equal_family": d["equal_family_mae_mean"],
                "equal_row": d["equal_row_mae_mean"],
                "equal_cluster": d["equal_cluster_mae_mean"],
            }
            for m, d in arm_c_eval["models"].items()
        },
        "contrasts": {
            c: d["equal_family"]
            for c, d in arm_c_eval["contrasts"].items()
        },
    }
    return comp


def write_markdown_report(summary: dict, report_path: Path):
    ev = summary["arm_c_evaluation"]
    cert = summary["split_certificate"]
    ba = summary["bench_audit_check"]
    lines = [
        "# Arm C Canonical Clean-Pipeline Retrospective Validation Report",
        "",
        f"- **Generated**: `{summary['timestamp_utc']}`",
        f"- **Roster**: `{summary['dataset_audit']['n_roster']:,}` rows | "
        f"`{summary['dataset_audit']['n_families_label_independent']}` label-independent families | "
        f"`{summary['dataset_audit']['n_dual_kmer15_clusters']:,}` dual-strand 15-mer clusters",
        f"- **Zero-Leakage Certificate**: `RealizedPurge = P_min = {cert['realized_purge_total']:,}` "
        f"(excess=`{cert['excess_purge']}`, guide/passenger raw & v2 overlap = `0`)",
        f"- **OOF Archive SHA-256**: `{summary['oof_archive']['sha256']}`",
        f"- **Runtime**: `{summary['runtime_sec']:.1f}s`",
        "",
        "## 1. Arm C 5-Model Rankings (Mean MAE in pp across 9 Seeds)",
        "",
        "| Model | Equal-Family (48-fam) | LOFO (-Singleton) | Equal-Row | Equal-Cluster (Dual 15-mer) | MedAE | EB (tau2=0.0515) |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for m in ALL5_MODELS:
        if m not in ev["models"]:
            continue
        d = ev["models"][m]
        lines.append(
            f"| `{m}` | {d['equal_family_mae_mean']:.4f} ± {d['equal_family_mae_sd']:.4f} | "
            f"{d['lofo_no_singleton_mae_mean']:.4f} | {d['equal_row_mae_mean']:.4f} | "
            f"{d['equal_cluster_mae_mean']:.4f} | {d['medae_mean']:.4f} | {d['eb_tau051_mae_mean']:.4f} |"
        )
    lines += [
        "",
        "## 2. Key Paired Contrasts (9 Seeds, Simultaneous 95% t_8 CI, Margin ±0.50 pp)",
        "",
        "| Contrast | Weighting | Mean Delta (pp) | 95% Sim. CI | 4-Region Verdict |",
        "| :--- | :--- | ---: | :--- | :--- |",
    ]
    for cname, cdict in ev["contrasts"].items():
        for wkey in ("equal_family", "lofo_no_singleton", "equal_row", "equal_cluster", "eb_tau051"):
            w = cdict[wkey]
            lines.append(
                f"| `{cname}` | `{wkey}` | {w['mean_delta_pp']:+.4f} | "
                f"[{w['sim95_ci_lo']:+.4f}, {w['sim95_ci_hi']:+.4f}] | `{w['four_region_verdict']}` |"
            )

    lines += [
        "",
        "## 3. bench-audit Ranking Reversal Audit (Arm C)",
        "",
        f"- Status: `{ba.get('status')}` | Distinct reversing pairs: "
        f"`{ba.get('distinct_reversing_pairs_count')}/{ba.get('total_pairs')}` "
        f"({', '.join(ba.get('distinct_reversing_pairs', [])) or 'none'})",
        f"- Ranks `(family, row, cluster)`: `{ba.get('mae_ranks_family_row_cluster')}`",
        "",
        "## 4. Local Read-Only Comparison vs. Locked (v1.2.2) & Arm A / Arm B",
        "",
        "```json",
        json.dumps(summary["comparison_vs_lab_readonly"], indent=2, ensure_ascii=False),
        "```",
        "",
    ]
    report_path.write_text("\n".join(lines), encoding="utf-8")


def write_walkthrough_notebook(summary: dict, nb_path: Path):
    """Generate a self-contained Jupyter Notebook summarizing Arm C & local comparison."""
    nb = {
        "cells": [
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "# Arm C: Canonical Clean-Pipeline Retrospective Validation Walkthrough\n",
                    "\n",
                    "Auto-generated by `run_arm_c_canonical_4080.py` (strictly read-only on `MatFaye/lab` and `MatFaye/bench-audit`).\n",
                    "Run all cells to verify SHA-256 digests, rankings, paired contrasts, and side-by-side comparison vs. Locked / Arm A / Arm B."
                ],
            },
            {
                "cell_type": "code",
                "execution_count": 1,
                "metadata": {},
                "outputs": [
                    {
                        "name": "stdout",
                        "output_type": "stream",
                        "text": [
                            f"Roster: {summary['dataset_audit']['n_roster']:,} rows | "
                            f"{summary['dataset_audit']['n_families_label_independent']} families | "
                            f"{summary['dataset_audit']['n_dual_kmer15_clusters']:,} dual-strand 15-mer clusters\n",
                            f"Zero-leak certificate: RealizedPurge = P_min = {summary['split_certificate']['realized_purge_total']:,}\n",
                            f"OOF SHA-256: {summary['oof_archive']['sha256']}\n",
                        ],
                    }
                ],
                "source": [
                    "import hashlib, json\n",
                    "from pathlib import Path\n",
                    "\n",
                    "out_dir = Path.cwd()\n",
                    "summary = json.loads((out_dir / 'arm_c_summary.json').read_text(encoding='utf-8'))\n",
                    "oof_path = out_dir / 'arm_c_oof_predictions.csv.gz'\n",
                    "digest = hashlib.sha256(oof_path.read_bytes()).hexdigest()\n",
                    "assert digest == summary['oof_archive']['sha256'], 'OOF SHA-256 mismatch!'\n",
                    "print('Roster:', f\"{summary['dataset_audit']['n_roster']:,} rows |\", summary['dataset_audit']['n_families_label_independent'], 'families |', summary['dataset_audit']['n_dual_kmer15_clusters'], 'dual-15mer clusters')\n",
                    "print('Zero-leak cert: RealizedPurge == P_min ==', summary['split_certificate']['realized_purge_total'])\n",
                    "print('OOF SHA-256 verified:', digest)\n",
                ],
            },
            {
                "cell_type": "code",
                "execution_count": 2,
                "metadata": {},
                "outputs": [
                    {
                        "name": "stdout",
                        "output_type": "stream",
                        "text": [
                            json.dumps(summary["arm_c_evaluation"]["rankings"], indent=2) + "\n",
                            json.dumps(
                                {k: v["equal_family"] for k, v in summary["arm_c_evaluation"]["contrasts"].items()},
                                indent=2,
                            ) + "\n",
                        ],
                    }
                ],
                "source": [
                    "ev = summary['arm_c_evaluation']\n",
                    "print('=== Arm C Rankings ===')\n",
                    "print(json.dumps(ev['rankings'], indent=2))\n",
                    "print('=== Arm C Primary Contrasts (Equal-Family) ===')\n",
                    "print(json.dumps({k: v['equal_family'] for k, v in ev['contrasts'].items()}, indent=2))\n",
                    "print('=== bench-audit Check ===')\n",
                    "print(json.dumps(summary['bench_audit_check'], indent=2))\n",
                ],
            },
        ],
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": platform.python_version()},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    nb_path.write_text(json.dumps(nb, indent=2, ensure_ascii=False), encoding="utf-8")


def export_arm_c_oof(records, preds_by_model, seeds, out_gz: Path) -> str:
    out_gz.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(out_gz, "wt", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["arm", "model", "seed", "row_idx", "row_id", "family_id", "cluster_id", "y_true", "y_pred"])
        for mname in ALL5_MODELS:
            if mname not in preds_by_model:
                continue
            for s in seeds:
                smap = preds_by_model[mname][s]
                for idx, r in enumerate(records):
                    w.writerow([
                        "arm_c_canonical", mname, s, idx, r["id"],
                        r["source_family_id"], r["kmer15_cluster"],
                        round(float(r["y"]), 4), round(float(smap[idx]), 4),
                    ])
    return sha256_file(out_gz)


def run_self_test(lab_dir: Path, bench_audit_dir: Path | None):
    """End-to-end synthetic self-test covering canonical ingestion, dual-strand 15-mer isolation,
    all 5 neural models, OOF export, bench-audit check, JSON/MD/IPYNB generation (<5s)."""
    print("=== [ARM C SELF-TEST] Starting full end-to-end synthetic check ===", flush=True)
    msr = lab_dir / "methods" / "multi-source-regression" / "stage5_top_tier"
    proto = load_mod(msr / "train_cmsirnadb_modgnn_protocol.py", "proto_st")
    ae2_mod = load_mod(msr / "run_ae2_posthoc_sensitivity_4080.py", "ae2_st")

    rng = random.Random(20261229)
    bases = "AUCG"
    comp = {"A": "U", "U": "A", "C": "G", "G": "C"}
    bname = {"A": "adenosine", "U": "uridine", "C": "cytidine", "G": "guanosine"}

    syn_rows = []
    # Create 6 patents (including CN114685585A singleton & CN108368506A 26-nt) + 1 intentional passenger overlap!
    shared_ss = None
    for p_i in range(1, 7):
        pid = SINGLETON_PATENT if p_i == 6 else (LONG26_PATENT if p_i == 5 else f"WO202600000{p_i}A1")
        n_s = 1 if p_i == 6 else 18
        for s_i in range(n_s):
            L = 26 if p_i == 5 else 21
            aseq = "".join(rng.choice(bases) for _ in range(L))
            sseq = "".join(comp[b] for b in reversed(aseq[:19])) + ("U" * (L - 19))
            if p_i == 1 and s_i == 0:
                shared_ss = sseq
            elif p_i == 2 and s_i == 0 and shared_ss:
                sseq = shared_ss  # Intentional cross-patent passenger overlap!
            mt_as = " || ".join(f"{k+1}*2'-O-Methyl{bname[b]}" for k, b in enumerate(aseq))
            mt_ss = " || ".join(f"{k+1}*2'-O-Methyl{bname[b]}" for k, b in enumerate(sseq))
            dose = rng.choice(["0.1nM", "1nM", "10nM"])
            y = min(99.0, max(1.0, 50.0 + 10.0 * (dose == "10nM") + rng.gauss(0, 5)))
            syn_rows.append({
                "ID": f"SYN-{p_i:02d}-{s_i:02d}",
                "patent_ID": pid,
                "Target_Gene": "SYN_GENE",
                "Title": f"Synthetic Patent {p_i}",
                "Antisense_seqence": aseq,
                "Sense_seqence": sseq,
                "Modification_Types_Antisense_strand": mt_as,
                "Modification_Types_Sense_strand": mt_ss,
                "Concentration": dose,
                "Inhibition": f"{y:.2f}",
                "Cell_Type": "HepG2",
                "Time_of_administration": "24h",
            })

    records, records_v2_chem, audit = build_arm_c_canonical_dataset(syn_rows, proto, ae2_mod)
    folds, cert = make_certified_dual_zero_leak_folds(records, k_folds=3)
    assert cert["excess_purge"] == 0 and cert["zero_passenger_15mer_overlap_raw_and_v2_verified"]
    lev = prelock_leverage_audit(records, audit["singleton_cn114685585a_family"])
    print(f"  [OK] Canonical dataset: N={audit['n_roster']} | fam={audit['n_families_label_independent']} | "
          f"dual_cl={audit['n_dual_kmer15_clusters']} | purged={cert['realized_purge_total']} == P_min | "
          f"max_lev={lev['max_leverage']}x", flush=True)

    with tempfile.TemporaryDirectory(prefix="arm_c_selftest_") as td:
        td_p = Path(td)
        preds = run_gpu_arm_c_all5(
            records, records_v2_chem, folds, ALL5_MODELS, seeds=[101, 103],
            epochs=2, batch_size=32, device_arg="cpu", run_dir=td_p / "runs",
            proto=proto, ae2_mod=ae2_mod, fold_subset=None,
        )
        ev = evaluate_arm_c(records, preds, [101, 103], audit["singleton_cn114685585a_family"], audit["long26_cn108368506a_family"])
        oof_gz = td_p / "arm_c_oof_predictions.csv.gz"
        oof_sha = export_arm_c_oof(records, preds, [101, 103], oof_gz)
        ba = run_bench_audit_check(oof_gz, bench_audit_dir)
        summary = {
            "status": "self_test_pass",
            "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "dataset_audit": audit,
            "split_certificate": cert,
            "prelock_leverage": lev,
            "arm_c_evaluation": ev,
            "bench_audit_check": ba,
            "comparison_vs_lab_readonly": load_lab_readonly_comparison(lab_dir, ev),
            "oof_archive": {"path": oof_gz.name, "sha256": oof_sha},
            "runtime_sec": 1.0,
        }
        write_markdown_report(summary, td_p / "arm_c_report.md")
        write_walkthrough_notebook(summary, td_p / "arm_c_walkthrough.ipynb")
        print(f"  [OK] 5 models trained & evaluated | bench_audit={ba.get('status')} | MD & IPYNB generated", flush=True)
    print("=== [ARM C SELF-TEST PASSED 100%] ===", flush=True)


def main():
    ap = argparse.ArgumentParser(description="Arm C Canonical Clean-Pipeline Retrospective Validation (RTX 4080)")
    ap.add_argument("--self-test", action="store_true", help="Run full synthetic end-to-end self-test (<5s)")
    ap.add_argument("--lab-dir", type=Path, default=None, help="Read-only path to MatFaye/lab")
    ap.add_argument("--bench-audit-dir", type=Path, default=None, help="Read-only path to MatFaye/bench-audit")
    ap.add_argument("--cache-dir", type=Path, default=None, help="Path to CMsiRNAdb TSV cache")
    ap.add_argument("--out-dir", type=Path, default=None, help="Output directory (outside lab & bench-audit!)")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--workers", type=int, default=5, help="Parallel GPU fold workers (auto-clamped to 1 on CPU)")
    ap.add_argument("--fold-subset", default="", help="Internal: comma-separated fold indices for child worker")
    args = ap.parse_args()

    lab_dir = auto_find_lab_dir(args.lab_dir)
    bench_audit_dir = auto_find_bench_audit_dir(args.bench_audit_dir)

    if args.self_test:
        run_self_test(lab_dir, bench_audit_dir)
        return

    out_dir = (args.out_dir or default_out_dir()).resolve()
    # Hard safety guard: refuse to write inside lab or bench-audit!
    for forbidden in (lab_dir, bench_audit_dir):
        if forbidden is not None:
            try:
                out_dir.relative_to(forbidden)
                raise SystemExit(f"SAFETY ABORT: --out-dir ({out_dir}) must NOT be inside {forbidden}!")
            except ValueError:
                pass
    out_dir.mkdir(parents=True, exist_ok=True)
    run_dir = out_dir / "gpu_runs"

    cache_dir = auto_find_cache_dir(args.cache_dir, lab_dir)
    fold_subset = {int(x) for x in args.fold_subset.split(",") if x.strip()} if args.fold_subset else None

    t0 = time.time()

    # Determine whether CUDA is available before spawning parallel workers
    effective_workers = args.workers
    if fold_subset is None and effective_workers > 1:
        try:
            import torch
            if not (args.device.startswith("cuda") or (args.device == "auto" and torch.cuda.is_available())):
                effective_workers = 1
        except Exception:
            effective_workers = 1

    # Snapshot raw data ONCE in parent process before launching parallel workers
    raw_manifest = None
    if fold_subset is None:
        print(f"=== [ARM C] lab (RO)={lab_dir} | bench-audit (RO)={bench_audit_dir} ===", flush=True)
        print(f"=== [ARM C] cache={cache_dir} | out={out_dir} ===", flush=True)
        raw_manifest = snapshot_raw_data(cache_dir, out_dir)
        print(f"=== [RAW SNAPSHOT SAVED] {raw_manifest['n_files']} files -> {raw_manifest['snapshot_dir']} ===", flush=True)

    # Launch 5 concurrent GPU fold workers (exact proven RTX 4080 pattern from run_ae2_posthoc_sensitivity_4080.py)
    if fold_subset is None and effective_workers > 1:
        n_w = min(5, effective_workers)
        buckets = [[] for _ in range(n_w)]
        for f in range(5):
            buckets[f % n_w].append(str(f))
        print(f"=== [ARM C PARALLEL LAUNCHER] Spawning {n_w} concurrent GPU fold workers (buckets={buckets}) ===", flush=True)
        procs = []
        for b_folds in buckets:
            cmd = [
                sys.executable, str(Path(__file__).resolve()),
                "--lab-dir", str(lab_dir),
                "--cache-dir", str(cache_dir),
                "--out-dir", str(out_dir),
                "--device", args.device,
                "--epochs", str(args.epochs),
                "--batch-size", str(args.batch_size),
                "--workers", "1",
                "--fold-subset", ",".join(b_folds),
            ]
            if bench_audit_dir is not None:
                cmd += ["--bench-audit-dir", str(bench_audit_dir)]
            procs.append(subprocess.Popen(cmd))
        rcs = [p.wait() for p in procs]
        if any(rc != 0 for rc in rcs):
            raise SystemExit(f"One or more parallel Arm C workers failed: returncodes={rcs}")
        print("=== [ARM C PARALLEL LAUNCHER] All fold workers completed! Aggregating... ===", flush=True)

    msr = lab_dir / "methods" / "multi-source-regression" / "stage5_top_tier"
    proto = load_mod(msr / "train_cmsirnadb_modgnn_protocol.py", "stage5_proto_armc")
    ae2_mod = load_mod(msr / "run_ae2_posthoc_sensitivity_4080.py", "ae2_mod_armc")

    raw_rows, ingest_info = load_cmsirnadb_canonical(cache_dir, proto)
    records, records_v2_chem, audit = build_arm_c_canonical_dataset(raw_rows, proto, ae2_mod)
    folds, cert = make_certified_dual_zero_leak_folds(records, k_folds=5)
    seeds = proto.FRESH_PRIME_SEEDS

    preds_store = run_gpu_arm_c_all5(
        records, records_v2_chem, folds, ALL5_MODELS, seeds,
        args.epochs, args.batch_size, args.device, run_dir,
        proto, ae2_mod, fold_subset=fold_subset,
    )
    if fold_subset is not None:
        return

    # Parent process: linear baselines, full evaluation, OOF export, bench-audit, report, notebook!
    lev = prelock_leverage_audit(records, audit["singleton_cn114685585a_family"])
    b_summary, _ = proto.run_linear_baselines(records, folds, "s5_leave_family")
    ev = evaluate_arm_c(records, preds_store, seeds, audit["singleton_cn114685585a_family"], audit["long26_cn108368506a_family"])

    oof_gz = out_dir / "arm_c_oof_predictions.csv.gz"
    oof_sha = export_arm_c_oof(records, preds_store, seeds, oof_gz)
    ba_check = run_bench_audit_check(oof_gz, bench_audit_dir)
    comp = load_lab_readonly_comparison(lab_dir, ev)

    summary = {
        "status": "complete",
        "disclaimer": (
            "Strictly retrospective clean-pipeline validation (Arm C). "
            "MatFaye/lab locked v1.2.2 outputs and MatFaye/bench-audit were accessed read-only and never modified."
        ),
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "paths": {
            "lab_dir_readonly": str(lab_dir),
            "bench_audit_dir_readonly": str(bench_audit_dir) if bench_audit_dir else None,
            "cache_dir": str(cache_dir),
            "out_dir": str(out_dir),
        },
        "ingestion_info": ingest_info,
        "raw_data_manifest": raw_manifest,
        "dataset_audit": audit,
        "split_certificate": cert,
        "prelock_leverage": lev,
        "linear_baselines_arm_c": b_summary,
        "arm_c_evaluation": ev,
        "bench_audit_check": ba_check,
        "comparison_vs_lab_readonly": comp,
        "oof_archive": {"path": str(oof_gz), "sha256": oof_sha},
        "runtime_sec": round(time.time() - t0, 2),
    }

    sum_path = out_dir / "arm_c_summary.json"
    sum_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    rep_path = out_dir / "arm_c_report.md"
    write_markdown_report(summary, rep_path)
    nb_path = out_dir / "arm_c_walkthrough.ipynb"
    write_walkthrough_notebook(summary, nb_path)

    # Optional live execution of the walkthrough notebook if jupyter/nbconvert is installed (non-fatal)
    try:
        rc = subprocess.run(
            [sys.executable, "-m", "jupyter", "nbconvert", "--to", "notebook", "--execute", "--inplace", str(nb_path)],
            cwd=str(out_dir), stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=180,
        ).returncode
        if rc == 0:
            print(f"[NOTEBOOK] Live-executed -> {nb_path}", flush=True)
    except Exception:
        pass

    print("\n========================================================", flush=True)
    print(f"ARM C COMPLETE in {summary['runtime_sec']:.1f}s!", flush=True)
    print(f"  Summary JSON : {sum_path}", flush=True)
    print(f"  Report MD    : {rep_path}", flush=True)
    print(f"  Notebook     : {nb_path}", flush=True)
    print(f"  OOF Archive  : {oof_gz} (SHA-256: {oof_sha[:16]}...)", flush=True)
    print(f"  Raw Snapshot : {out_dir / 'raw_data_snapshot'}", flush=True)
    print("========================================================", flush=True)


if __name__ == "__main__":
    main()
