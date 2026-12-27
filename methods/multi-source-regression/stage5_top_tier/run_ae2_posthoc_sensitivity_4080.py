#!/usr/bin/env python3
"""AE2-Triggered Post-Hoc Representation & Deduplication Sensitivity Audit (RTX 4080 CUDA).

Strictly POST HOC exploratory (preserves locked pre-unblinding SAP v1.2.2 outputs untouched).
Directly fixes and quantifies the three forensic code/data findings flagged during AE2 review:

  1. Bug #1 (`parse_strand_chemistry_v2`):
     In locked `train_cmsirnadb_modgnn_protocol.py`, `parse_mod_token(desc, fallback_base=seq[i])`
     prioritized `fallback_base=seq[i]` over `ModMapper` `desc`. On strands with internal
     non-ACGU tokens such as `7*Abasic` in singleton `FAM_10` (`CN114685585A`,
     `058-11-10-11924-20n-XXX-92.43`), `clean_seq` stripped the abasic site (20 vs. 21 nt),
     left-shifting antisense bases 7..20 by 1 nt (11/21 wrong base channels; 10/19 WC instead
     of the true 18/19 WC + 1 Abasic). `parse_strand_chemistry_v2` parses base identity from
     `ModMapper` tokens first (explicitly mapping Abasic/conjugate/linker tokens to 'N') and
     falls back to `clean_seq[i]` only when `ModMapper` is absent or lacks a base token.

  2. Bug #2 (`build_duplex_graph_arrays_v2`):
     Locked `build_duplex_graph_arrays` fixed `as_off = 0` and truncated strands at
     `MAX_STRAND_LEN = 25`, misaligning cross-strand edges (`rel=2,3`) on 1,844/31,139 (5.92%)
     rows---most severely `CN108368506A` (`FAM_06`, 1,605 26/26-nt rows dropping from 19/19 to
     9/19 WC)---affecting `M1_ModGNN_Full`/`M2_ModGNN_NoMod` while leaving edge-free `B4`/`M3`
     unaffected. `build_duplex_graph_arrays_v2` expands `MAX_STRAND_LEN = 27` (`[54, 22]`,
     identical parameter count!) and runs exact 2D antiparallel `(as_off, ss_off)` alignment
     maximizing `(wc_hits, wobble_hits, -as_off, -ss_off)`.

  3. AE2 Deduplication Sensitivity (`ukey` 1,316 differing-inhibition groups):
     Replaces first-row-wins `if ukey not in unit_seen` with exact group mean `Inhibition`
     across each `ukey` analytical-unit group (Arm B), while keeping the exact same 31,138-row
     roster, family map, 15-mer clusters, and Track 1 folds. Also logs full forensic counts for
     raw TSV ID dedup (`43,153 -> 43,078`), `1,316` differing-y groups, and `ukey + duplex_name`.

Two resumable GPU arms on Track 1 (`s5_leave_family`, 5 folds x 9 prime seeds 101..139):
  - Arm A (`repr_fix`): Locked `y` + Bug #1 & #2 fixes (`B4`, `M3`, `M1`, `M2` = 180 fits, ~4-5 min on RTX 4080).
  - Arm B (`repr_fix_ukey_mean`): Mean-aggregated `ukey` `y` + Bug #1 & #2 fixes (`B4`, `M3`, `M1` = 135 fits, ~3-4 min).

Usage:
  # 0. Synthetic pure-CPU self-test (verifies Bug #1 on exact FAM_10, Bug #2 on exact CN108368506A, <1s):
  python3 methods/multi-source-regression/stage5_top_tier/run_ae2_posthoc_sensitivity_4080.py --self-test

  # 1. Pure-CPU forensic audit only (no GPU required, ~15s):
  python3 methods/multi-source-regression/stage5_top_tier/run_ae2_posthoc_sensitivity_4080.py \
      --cache-dir /path/to/cmsirnadb_cache --audit-only

  # 2. Full RTX 4080 CUDA sensitivity run (Arm A + Arm B, resumable, ~12-15 min with --workers 5):
  python3 methods/multi-source-regression/stage5_top_tier/run_ae2_posthoc_sensitivity_4080.py \
      --cache-dir /path/to/cmsirnadb_cache
"""
from __future__ import annotations

import argparse
import collections
import csv
import importlib.util
import json
import math
import random
import re
import statistics
import subprocess
import sys
import time
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
MSR_ROOT = SCRIPT_DIR.parent
PROTO_PATH = SCRIPT_DIR / "train_cmsirnadb_modgnn_protocol.py"
EXT_PATH = SCRIPT_DIR / "run_top_tier_4080_extensions.py"
OOF_PATH = MSR_ROOT / "stage5_eval" / "unblinded_out" / "stage5_oof_predictions.csv.gz"
DEFAULT_OUT = MSR_ROOT / "stage5_eval" / "v120_out" / "ae2_posthoc_sensitivity_4080.json"
DEFAULT_RUN_DIR = SCRIPT_DIR / "outputs" / "ae2_posthoc_runs"

MAX_STRAND_LEN_V2 = 27  # Covers 26/26-nt CN108368506A & 27-nt DsiRNAs without truncation
MAX_NODES_V2 = MAX_STRAND_LEN_V2 * 2
NODE_FEAT_DIM = 22
NUM_RELATIONS = 4
MOD_FEAT_SLICE = slice(5, 16)
T8_9875 = 2.7515236
DL_TAU2_LOCKED_B4 = 0.051497


def load_mod(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------------------
# Fixed Chemistry Parser (Bug #1 Fix) & 2D Duplex Graph Builder (Bug #2 Fix)
# ---------------------------------------------------------------------------

def parse_mod_token_v2(tok_desc: str, fallback_base: str = ""):
    """Parse one CMsiRNAdb ModMapper token with ModMapper-first base extraction.

    Fixes Bug #1: explicitly maps Abasic / conjugate-only / linker tokens to base='N'
    instead of letting `fallback_base = seq[i]` overwrite them and shift downstream bases.
    """
    d = (tok_desc or "").strip()
    dl = d.lower()

    # 1) Sugar chemistry (6 classes, identical layout to locked protocol)
    if "2'-o-methyl" in dl or "2'-ome" in dl or "2'-methoxy" in dl:
        sugar = 1
    elif "2'-fluoro" in dl or "2'-f" in dl:
        sugar = 2
    elif "2'-deoxy" in dl or "deoxy" in dl or d in ("dA", "dT", "dC", "dG", "dU"):
        sugar = 3
    elif any(k in dl for k in ("lna", "locked", "gna", "glycol", "una", "unlocked", "moe", "2'-o-moe", "ena", "bna", "cet")):
        sugar = 4
    elif d in ("A", "U", "C", "G", "T", "") or dl in ("adenosine", "uridine", "cytidine", "guanosine"):
        sugar = 0
    else:
        sugar = 5

    # 2) Phosphate / terminal flags (identical layout to locked protocol)
    is_ps = ("phosphorothioate" in dl) or ("phosphorodithioate" in dl) or ("ps" in dl.split())
    is_vp = ("vinyl" in dl) or ("evp" in dl) or ("5'-p" in dl) or ("phosphonate" in dl)
    is_conj = any(k in dl for k in ("galnac", "l96", "cholesterol", "lipid", "c16", "peg", "conjugat", "ligand"))
    is_abasic = ("abasic" in dl) or ("inverted" in dl) or ("idt" in dl)
    is_po = not is_ps

    # 3) Base identity: parse from ModMapper token FIRST!
    base = ""
    has_nucleoside = False
    if "adenosine" in dl:
        base, has_nucleoside = "A", True
    elif "uridine" in dl or "thymidine" in dl:
        base, has_nucleoside = "U", True
    elif "cytidine" in dl:
        base, has_nucleoside = "C", True
    elif "guanosine" in dl:
        base, has_nucleoside = "G", True
    elif "abasic" in dl or "spacer" in dl or "linker" in dl:
        base, has_nucleoside = "N", True
    elif d in ("A", "U", "T", "C", "G", "dA", "dU", "dT", "dC", "dG"):
        b_ch = d[-1].upper()
        base, has_nucleoside = ("U" if b_ch == "T" else b_ch), True
    elif re.match(r"^(?:d)?([AUTCG])(?:-3'|-5'|[\s\-\(\)]|$)", d):
        m = re.match(r"^(?:d)?([AUTCG])(?:-3'|-5'|[\s\-\(\)]|$)", d)
        b_ch = m.group(1)
        base, has_nucleoside = ("U" if b_ch == "T" else b_ch), True
    elif re.search(r"\b(da|du|dt|dc|dg)\b", dl):
        m = re.search(r"\b(da|du|dt|dc|dg)\b", dl)
        b_ch = m.group(1)[-1].upper()
        base, has_nucleoside = ("U" if b_ch == "T" else b_ch), True
    elif is_conj and not any(k in dl for k in ("aden", "urid", "thym", "cytid", "guan")):
        # Pure conjugate/ligand position (e.g., 3'-GalNAc/L96 cap) with no nucleobase
        base, has_nucleoside = "N", True

    if not has_nucleoside:
        base = fallback_base if fallback_base else "N"

    return base, sugar, (is_po, is_ps, is_vp, is_conj, is_abasic)


def parse_strand_chemistry_v2(seq_raw: str, mod_types_raw: str, clean_seq_fn, max_len: int = MAX_STRAND_LEN_V2):
    """Build per-position strand chemistry list without Bug #1 off-by-1 base shifting."""
    seq = clean_seq_fn(seq_raw)
    pos_map = {}
    if mod_types_raw:
        for part in mod_types_raw.split("||"):
            part = part.strip()
            if "*" in part:
                idx_s, desc = part.split("*", 1)
                idx_s = idx_s.strip()
                if idx_s.isdigit():
                    pos_map[int(idx_s) - 1] = desc.strip()
    max_mod_len = (max(pos_map.keys()) + 1) if pos_map else 0
    L = min(max_len, max(len(seq), max_mod_len))
    same_len = (len(seq) == max_mod_len) or (max_mod_len == 0)
    out = []
    for i in range(L):
        # Only use seq[i] as fallback when pos_map is absent or lengths match cleanly
        fb = seq[i] if (i < len(seq) and (same_len or i not in pos_map)) else ""
        desc = pos_map.get(i, seq[i] if i < len(seq) else "")
        base, sugar, phos = parse_mod_token_v2(desc, fallback_base=fb)
        out.append({"base": base, "sugar": sugar, "phos": phos})
    return out


def build_duplex_graph_arrays_v2(as_chem, ss_chem, is_wc_fn, is_wobble_fn, max_strand_len: int = MAX_STRAND_LEN_V2):
    """Build padded [2*max_strand_len, 22] node features, mask, and 4-relation edges
    using exact 2D antiparallel (as_off, ss_off) duplex core alignment (Bug #2 fix)."""
    max_nodes = max_strand_len * 2
    base_idx = {"A": 0, "U": 1, "C": 2, "G": 3}
    X = [[0.0] * NODE_FEAT_DIM for _ in range(max_nodes)]
    mask = [0.0] * max_nodes
    edges = []

    La = min(len(as_chem), max_strand_len)
    Ls = min(len(ss_chem), max_strand_len)
    for i in range(La):
        c = as_chem[i]
        u = i
        mask[u] = 1.0
        X[u][base_idx.get(c["base"], 4)] = 1.0
        X[u][5 + c["sugar"]] = 1.0
        for p_i, flag in enumerate(c["phos"]):
            X[u][11 + p_i] = 1.0 if flag else 0.0
        X[u][16] = 1.0  # is_antisense
        X[u][17] = i / max(1.0, La - 1.0)
        X[u][18] = 1.0 if 1 <= i <= 7 else 0.0
        X[u][19] = 1.0 if 9 <= i <= 10 else 0.0
        X[u][20] = 1.0 if i == 0 else 0.0
        X[u][21] = 1.0 if i >= max(0, La - 2) else 0.0
        if i + 1 < La:
            rel = 1 if c["phos"][1] else 0
            edges.append((rel, u, u + 1))
            edges.append((rel, u + 1, u))

    offset = max_strand_len
    for j in range(Ls):
        c = ss_chem[j]
        v = offset + j
        mask[v] = 1.0
        X[v][base_idx.get(c["base"], 4)] = 1.0
        X[v][5 + c["sugar"]] = 1.0
        for p_i, flag in enumerate(c["phos"]):
            X[v][11 + p_i] = 1.0 if flag else 0.0
        X[v][16] = 0.0
        X[v][17] = j / max(1.0, Ls - 1.0)
        X[v][20] = 1.0 if j == 0 else 0.0
        X[v][21] = 1.0 if j >= max(0, Ls - 2) else 0.0
        if j + 1 < Ls:
            rel = 1 if c["phos"][1] else 0
            edges.append((rel, v, v + 1))
            edges.append((rel, v + 1, v))

    # 2D antiparallel core search: maximize (wc_hits, wobble_hits, -as_off, -ss_off)
    core = min(19, La, Ls)
    best_wc, best_ao, best_so = 0, 0, 0
    if core >= 12:
        best_key = (-1, -1, -999, -999)
        for ao in range(0, max(1, La - core + 1)):
            for so in range(0, max(1, Ls - core + 1)):
                wc = 0
                wob = 0
                for k in range(core):
                    b1 = as_chem[ao + k]["base"]
                    b2 = ss_chem[so + core - 1 - k]["base"]
                    if is_wc_fn(b1, b2):
                        wc += 1
                    elif is_wobble_fn(b1, b2):
                        wob += 1
                key = (wc, wob, -ao, -so)
                if key > best_key:
                    best_key = key
                    best_wc, best_ao, best_so = wc, ao, so
        for k in range(core):
            u = best_ao + k
            v = offset + best_so + core - 1 - k
            b1 = as_chem[best_ao + k]["base"]
            b2 = ss_chem[best_so + core - 1 - k]["base"]
            rel = 2 if is_wc_fn(b1, b2) else 3
            edges.append((rel, u, v))
            edges.append((rel, v, u))

    return X, mask, edges, (best_wc, core, best_ao, best_so)


def edges_to_compact_arrays(edges, max_nodes: int = MAX_NODES_V2):
    """Encode duplex 4-relation row-normalized adjacency in O(L) memory (bit-exact with dense [4, L, L]).
    - Backbone relations r in {0, 1}: every node connects only to u-1 (bb_prev) and/or u+1 (bb_next).
    - Cross-strand relations r in {2, 3}: every node has at most 1 partner pair_idx[u] with weight pair_w[r-2][u].
    """
    deg = [[0.0] * max_nodes for _ in range(NUM_RELATIONS)]
    raw_prev = [[0.0] * max_nodes for _ in range(2)]
    raw_next = [[0.0] * max_nodes for _ in range(2)]
    pair_idx = [0] * max_nodes
    pair_w = [[0.0] * max_nodes for _ in range(2)]

    seen = set()
    for rel, u, v in edges:
        if (rel, u, v) in seen:
            continue
        seen.add((rel, u, v))
        deg[rel][u] += 1.0
        if rel in (0, 1):
            if v == u - 1:
                raw_prev[rel][u] = 1.0
            elif v == u + 1:
                raw_next[rel][u] = 1.0
        else:
            pair_idx[u] = v
            pair_w[rel - 2][u] = 1.0

    for r in (0, 1):
        for u in range(max_nodes):
            d = deg[r][u]
            if d > 0.0:
                raw_prev[r][u] /= d
                raw_next[r][u] /= d
    for r in (2, 3):
        for u in range(max_nodes):
            d = deg[r][u]
            if d > 0.0:
                pair_w[r - 2][u] /= d
    return raw_prev, raw_next, pair_idx, pair_w


# ---------------------------------------------------------------------------
# Pure-CPU Self-Test (verifies exact FAM_10, WO2023088227A1, CN108368506A cases!)
# ---------------------------------------------------------------------------

def run_self_test():
    proto = load_mod(PROTO_PATH, "stage5_proto_selftest")

    # 1. Exact FAM_10 (CN114685585A, 058-11-10-11924-20n-XXX-92.43) with 7*Abasic!
    fam10_as_seq = "UAGUUCUGGUGCUCUUGGCU"
    fam10_ss_seq = "CCAAGAGCACCAAGAACUA"
    fam10_as_mod = (
        "1*2'-O-Methyl-3'-Phosphorothioate uridine || 2*2'-Fluoro-3'-Phosphorothioate adenosine || "
        "3*2'-O-Methylguanosine || 4*2'-O-Methyluridine || 5*2'-O-Methyluridine || "
        "6*2'-Fluorocytidine || 7*Abasic || 8*2'-O-Methyluridine || 9*2'-O-Methylguanosine || "
        "10*2'-O-Methylguanosine || 11*2'-O-Methyluridine || 12*2'-O-Methylguanosine || "
        "13*2'-O-Methylcytidine || 14*2'-Fluorouridine || 15*2'-O-Methylcytidine || "
        "16*2'-Fluorouridine || 17*2'-O-Methyluridine || 18*2'-O-Methylguanosine || "
        "19*2'-O-Methyl-3'-Phosphorothioate guanosine || 20*2'-O-Methyl-3'-Phosphorothioate cytidine || "
        "21*2'-O-Methyluridine"
    )
    fam10_ss_mod = (
        "1*2'-O-Methyl-3'-Phosphorothioate cytidine || 2*2'-O-Methyl-3'-Phosphorothioate cytidine || "
        "3*2'-O-Methyladenosine || 4*2'-O-Methyladenosine || 5*2'-O-Methylguanosine || "
        "6*2'-O-Methyladenosine || 7*2'-Fluoroguanosine || 8*2'-Fluorocytidine || "
        "9*2'-Fluoroadenosine || 10*2'-O-Methylcytidine || 11*2'-O-Methylcytidine || "
        "12*2'-O-Methyladenosine || 13*2'-O-Methyladenosine || 14*2'-O-Methylguanosine || "
        "15*2'-O-Methyladenosine || 16*2'-O-Methyladenosine || 17*2'-O-Methylcytidine || "
        "18*2'-O-Methyluridine || 19*2'-O-Methyladenosine"
    )
    as_c = parse_strand_chemistry_v2(fam10_as_seq, fam10_as_mod, proto.clean_seq)
    ss_c = parse_strand_chemistry_v2(fam10_ss_seq, fam10_ss_mod, proto.clean_seq)
    as_str = "".join(c["base"] for c in as_c)
    ss_str = "".join(c["base"] for c in ss_c)
    assert as_str == "UAGUUCNUGGUGCUCUUGGCU", f"FAM_10 AS mismatch: {as_str}"
    assert as_c[6]["phos"][4] is True, "FAM_10 pos 7 should be abasic"
    _, _, _, (wc_f10, core_f10, ao_f10, so_f10) = build_duplex_graph_arrays_v2(
        as_c, ss_c, proto.is_wc_pair, proto.is_wobble_pair
    )
    assert (wc_f10, core_f10, ao_f10, so_f10) == (18, 19, 0, 0), f"FAM_10 pairing unexpected: {(wc_f10, core_f10, ao_f10, so_f10)}"

    # 2. Exact WO2023088227A1 short base+PS token: "2*A-3'-Phosphorothioate"
    b, sug, phos = parse_mod_token_v2("A-3'-Phosphorothioate", fallback_base="")
    assert b == "A" and phos[1] is True, f"WO2023088227A1 token failed: {(b, sug, phos)}"

    # 3. Exact CN108368506A 26/26-nt Bug #2 case (previously 9/19 -> now 19/19!)
    cn_as = "UGAGAAUGAGCCUCGAUAACUCUUAU"  # 26 nt
    cn_ss = "UAUAUAGUUAUCGAGGCUCAUUCUCA"  # 26 nt
    cn_ac = parse_strand_chemistry_v2(cn_as, "", proto.clean_seq)
    cn_sc = parse_strand_chemistry_v2(cn_ss, "", proto.clean_seq)
    assert len(cn_ac) == 26 and len(cn_sc) == 26
    _, _, _, (wc_cn, core_cn, ao_cn, so_cn) = build_duplex_graph_arrays_v2(
        cn_ac, cn_sc, proto.is_wc_pair, proto.is_wobble_pair
    )
    assert wc_cn == 19, f"CN108368506A expected 19/19 WC, got {wc_cn}/{core_cn} at {(ao_cn, so_cn)}"

    # 4. Verify compact O(L) backbone+pair representation matches dense [4, 54, 54] adj @ h bit-for-bit!
    _, _, edges_f10, _ = build_duplex_graph_arrays_v2(as_c, ss_c, proto.is_wc_pair, proto.is_wobble_pair)
    dense = [[[0.0] * MAX_NODES_V2 for _ in range(MAX_NODES_V2)] for _ in range(NUM_RELATIONS)]
    for rel, u, v in edges_f10:
        dense[rel][u][v] = 1.0
    for rel in range(NUM_RELATIONS):
        for u in range(MAX_NODES_V2):
            dsum = sum(dense[rel][u])
            if dsum > 0:
                for v in range(MAX_NODES_V2):
                    dense[rel][u][v] /= dsum
    bb_prev, bb_next, pair_idx, pair_w = edges_to_compact_arrays(edges_f10)
    rng = random.Random(42)
    h_vec = [rng.uniform(-1.0, 1.0) for _ in range(MAX_NODES_V2)]
    max_err = 0.0
    for u in range(MAX_NODES_V2):
        # r = 0, 1 backbone
        for r in (0, 1):
            d_val = sum(dense[r][u][v] * h_vec[v] for v in range(MAX_NODES_V2))
            s_val = (bb_prev[r][u] * h_vec[u - 1] if u > 0 else 0.0) + (bb_next[r][u] * h_vec[u + 1] if u + 1 < MAX_NODES_V2 else 0.0)
            max_err = max(max_err, abs(d_val - s_val))
        # r = 2, 3 cross-strand
        for r in (2, 3):
            d_val = sum(dense[r][u][v] * h_vec[v] for v in range(MAX_NODES_V2))
            s_val = pair_w[r - 2][u] * h_vec[pair_idx[u]]
            max_err = max(max_err, abs(d_val - s_val))
    assert max_err < 1e-12, f"Compact sparse-duplex mismatch: {max_err}"

    print("[SELF-TEST PASS]")
    print(f"  1. FAM_10 (CN114685585A)   : AS={as_str} | WC={wc_f10}/{core_f10} at (as_off={ao_f10}, ss_off={so_f10}) [was 10/19]")
    print(f"  2. WO2023088227A1 token    : 'A-3'-Phosphorothioate' -> base={b}, is_ps={phos[1]}")
    print(f"  3. CN108368506A (26/26-nt) : WC={wc_cn}/{core_cn} at (as_off={ao_cn}, ss_off={so_cn}) [was 9/19]")
    print(f"  4. O(L) compact adj parity : max|dense - compact| = {max_err:.2e} (27x less VRAM, exact match)")


# ---------------------------------------------------------------------------
# Pure-CPU Forensic Census on Real CMsiRNAdb Cache
# ---------------------------------------------------------------------------

def run_forensic_audit(cache_dir: Path, proto):
    """Compute exact raw ID dedup, ukey 1,316 groups, and Bug #1/#2 before-vs-after pairing census."""
    bulk_path = cache_dir / "CMsiRNA_data_update.tsv"
    raw_id_audit = {}
    if bulk_path.exists():
        all_rows_cnt = 0
        by_id_list = collections.defaultdict(list)
        with bulk_path.open("r", encoding="utf-8-sig", errors="replace") as f:
            rd = csv.DictReader(f, delimiter="\t")
            fnames = rd.fieldnames or []
            for r in rd:
                all_rows_cnt += 1
                rid = (r.get("ID") or "").strip()
                if rid:
                    by_id_list[rid].append(r)
        dup_ids = {k: v for k, v in by_id_list.items() if len(v) > 1}
        col_conf = collections.Counter()
        for rows in dup_ids.values():
            for col in fnames:
                if len({(r.get(col) or "").strip() for r in rows}) > 1:
                    col_conf[col] += 1
        raw_id_audit = {
            "total_tsv_rows": all_rows_cnt,
            "unique_nonempty_ids": len(by_id_list),
            "duplicate_id_count": len(dup_ids),
            "excess_rows_dropped": sum(len(v) - 1 for v in dup_ids.values()),
            "column_conflicts": dict(col_conf.most_common()),
            "inhibition_conflicts": col_conf.get("Inhibition", 0),
        }

    raw_rows = proto.load_cmsirnadb_merged(cache_dir)
    records, base_audit = proto.build_clean_s5_mod_dataset(raw_rows)
    by_id = {(r.get("ID") or "").strip(): r for r in raw_rows if (r.get("ID") or "").strip()}

    # ukey group mean map (for Arm B) & exact 1,316 differing-inhibition census
    ukey_groups = collections.defaultdict(list)
    ukey_first_id = {}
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
        rid = (r.get("ID") or "").strip()
        if ukey not in ukey_first_id:
            ukey_first_id[ukey] = rid
        ukey_groups[ukey].append((y, rid, (r.get("The_name_of_double_helix") or "").strip()))

    id_to_mean_y = {}
    multi_groups = 0
    diff_y_groups = 0
    diff_name_in_diff_y = 0
    ranges = []
    for uk, items in ukey_groups.items():
        ys = [x[0] for x in items]
        id_to_mean_y[ukey_first_id[uk]] = statistics.mean(ys)
        if len(items) >= 2:
            multi_groups += 1
            if len({round(v, 6) for v in ys}) > 1:
                diff_y_groups += 1
                ranges.append(max(ys) - min(ys))
                if len({x[2] for x in items}) > 1:
                    diff_name_in_diff_y += 1
    ranges.sort()

    # Re-parse chemistry with v2 and compare before-vs-after WC pairing across ALL records!
    wc_old_lt15 = 0
    wc_new_lt15 = 0
    wc_improved_ge2 = 0
    fam10_before_after = {}
    fam06_improved = 0
    fam_wc_improved_ge2 = collections.Counter()
    records_v2_chem = []

    for r in records:
        rr = by_id[r["id"]]
        as_v2 = parse_strand_chemistry_v2(
            rr.get("Antisense_seqence") or "",
            rr.get("Modification_Types_Antisense_strand") or "",
            proto.clean_seq,
        )
        ss_v2 = parse_strand_chemistry_v2(
            rr.get("Sense_seqence") or "",
            rr.get("Modification_Types_Sense_strand") or "",
            proto.clean_seq,
        )
        # Old WC count
        _, _, old_edges = proto.build_duplex_graph_arrays(r["as_chem"], r["ss_chem"])
        old_wc = sum(1 for rel, _, _ in old_edges if rel == 2) // 2
        # New WC count
        _, _, _, (new_wc, core_v2, ao_v2, so_v2) = build_duplex_graph_arrays_v2(
            as_v2, ss_v2, proto.is_wc_pair, proto.is_wobble_pair
        )
        if old_wc < 15:
            wc_old_lt15 += 1
        if new_wc < 15:
            wc_new_lt15 += 1
        if new_wc - old_wc >= 2:
            wc_improved_ge2 += 1
            fam_wc_improved_ge2[r["source_family_id"]] += 1
            if r["source_family_id"] == "FAM_06":
                fam06_improved += 1
        if r["source_family_id"] == "FAM_10":
            fam10_before_after = {
                "id": r["id"],
                "old_as": "".join(c["base"] for c in r["as_chem"]),
                "new_as": "".join(c["base"] for c in as_v2),
                "old_wc": old_wc,
                "new_wc": new_wc,
                "core": core_v2,
                "new_as_off": ao_v2,
                "new_ss_off": so_v2,
            }
        records_v2_chem.append((as_v2, ss_v2))

    forensic = {
        "n_roster": len(records),
        "raw_tsv_id_dedup": raw_id_audit,
        "ukey_dedup_audit": {
            "valid_rows_before_ukey": sum(len(v) for v in ukey_groups.values()),
            "unique_ukey_groups": len(ukey_groups),
            "rows_dropped_by_first_wins": sum(len(v) - 1 for v in ukey_groups.values()),
            "groups_with_ge2_rows": multi_groups,
            "groups_with_differing_y": diff_y_groups,
            "groups_differing_y_and_duplex_name": diff_name_in_diff_y,
            "groups_differing_y_same_duplex_name": diff_y_groups - diff_name_in_diff_y,
            "range_median_pp": round(statistics.median(ranges), 3) if ranges else 0.0,
            "range_mean_pp": round(statistics.mean(ranges), 3) if ranges else 0.0,
            "range_p90_pp": round(ranges[int(0.9 * (len(ranges) - 1))], 3) if ranges else 0.0,
            "range_max_pp": round(ranges[-1], 3) if ranges else 0.0,
        },
        "representation_fix_census": {
            "old_wc_lt15_rows": wc_old_lt15,
            "new_wc_lt15_rows": wc_new_lt15,
            "rows_wc_improved_ge2": wc_improved_ge2,
            "rows_wc_improved_ge2_pct": round(100.0 * wc_improved_ge2 / len(records), 2),
            "fam06_rows_wc_improved_ge2": fam06_improved,
            "per_family_wc_improved_ge2": dict(fam_wc_improved_ge2.most_common()),
            "fam10_before_after": fam10_before_after,
        },
    }
    return records, records_v2_chem, id_to_mean_y, forensic


# ---------------------------------------------------------------------------
# GPU Training & Locked-SAP-Comparable Evaluation (Track 1: s5_leave_family)
# ---------------------------------------------------------------------------

def evaluate_track1_arm(records, y_eval, preds_by_model, seeds):
    """Compute Equal-Family, LOFO FAM_10, FAM_06, Equal-Row, Equal-Cluster, MedAE, and EB contrasts."""
    import numpy as np

    N = len(records)
    y_arr = np.asarray(y_eval, dtype=np.float64)
    fams = sorted({r["source_family_id"] for r in records})
    clusters = sorted({r["kmer15_cluster"] for r in records})
    fam_idx = {g: np.array([i for i, r in enumerate(records) if r["source_family_id"] == g], dtype=int) for g in fams}
    clu_idx = {c: np.array([i for i, r in enumerate(records) if r["kmer15_cluster"] == c], dtype=int) for c in clusters}
    fam_n = np.array([len(fam_idx[g]) for g in fams], dtype=np.float64)
    fams_no10 = [g for g in fams if g != "FAM_10"]

    w_eb_locked = 1.0 / (1.0 / fam_n + DL_TAU2_LOCKED_B4)
    w_eb_locked /= w_eb_locked.sum()

    model_metrics = {}
    per_seed_fam_mae = {}

    for mname, seed_map in preds_by_model.items():
        ef_l, ef_no10_l, er_l, ec_l, med_l, f10_l, f06_l, eb_l = [], [], [], [], [], [], [], []
        per_seed_fam_mae[mname] = {}
        for s in seeds:
            p = np.asarray([seed_map[s][i] for i in range(N)], dtype=np.float64)
            ae = np.abs(p - y_arr)
            f_maes = np.array([float(np.mean(ae[fam_idx[g]])) for g in fams], dtype=np.float64)
            per_seed_fam_mae[mname][s] = f_maes
            ef_l.append(float(np.mean(f_maes)))
            ef_no10_l.append(float(np.mean([float(np.mean(ae[fam_idx[g]])) for g in fams_no10])))
            er_l.append(float(np.mean(ae)))
            ec_l.append(float(np.mean([float(np.mean(ae[clu_idx[c]])) for c in clusters])))
            med_l.append(float(np.median(ae)))
            f10_l.append(float(np.mean(ae[fam_idx["FAM_10"]])))
            f06_l.append(float(np.mean(ae[fam_idx["FAM_06"]])))
            eb_l.append(float(np.sum(w_eb_locked * f_maes)))

        model_metrics[mname] = {
            "equal_family_mae_mean": round(float(np.mean(ef_l)), 4),
            "equal_family_mae_sd": round(float(np.std(ef_l, ddof=1)), 4),
            "lofo_no_fam10_mae_mean": round(float(np.mean(ef_no10_l)), 4),
            "lofo_no_fam10_mae_sd": round(float(np.std(ef_no10_l, ddof=1)), 4),
            "equal_row_mae_mean": round(float(np.mean(er_l)), 4),
            "equal_row_mae_sd": round(float(np.std(er_l, ddof=1)), 4),
            "equal_cluster_mae_mean": round(float(np.mean(ec_l)), 4),
            "equal_cluster_mae_sd": round(float(np.std(ec_l, ddof=1)), 4),
            "medae_mean": round(float(np.mean(med_l)), 4),
            "eb_tau051_mae_mean": round(float(np.mean(eb_l)), 4),
            "fam10_mae_mean": round(float(np.mean(f10_l)), 4),
            "fam10_mae_sd": round(float(np.std(f10_l, ddof=1)), 4),
            "fam06_mae_mean": round(float(np.mean(f06_l)), 4),
            "fam06_mae_sd": round(float(np.std(f06_l, ddof=1)), 4),
            "per_family_mae_mean": {
                g: round(float(np.mean([per_seed_fam_mae[mname][s][gi] for s in seeds])), 4)
                for gi, g in enumerate(fams)
            },
        }

    def paired_t8(vals_a, vals_b):
        d = np.asarray(vals_a, dtype=np.float64) - np.asarray(vals_b, dtype=np.float64)
        mu = float(np.mean(d))
        sd = float(np.std(d, ddof=1))
        hw = T8_9875 * sd / math.sqrt(len(d))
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

    contrasts = {}
    for a, b in [("M1_ModGNN_Full", "B4_Pos1D_SeqMod"), ("M1_ModGNN_Full", "M3_ModGNN_NoCrossEdge"), ("M1_ModGNN_Full", "M2_ModGNN_NoMod")]:
        if a not in preds_by_model or b not in preds_by_model:
            continue
        ef_a, ef_b, no10_a, no10_b, er_a, er_b, ec_a, ec_b, eb_a, eb_b, f10_a, f10_b, f06_a, f06_b = ([] for _ in range(14))
        for s in seeds:
            pa = np.asarray([preds_by_model[a][s][i] for i in range(N)], dtype=np.float64)
            pb = np.asarray([preds_by_model[b][s][i] for i in range(N)], dtype=np.float64)
            aea, aeb = np.abs(pa - y_arr), np.abs(pb - y_arr)
            fma, fmb = per_seed_fam_mae[a][s], per_seed_fam_mae[b][s]
            ef_a.append(float(np.mean(fma)))
            ef_b.append(float(np.mean(fmb)))
            no10_a.append(float(np.mean([float(np.mean(aea[fam_idx[g]])) for g in fams_no10])))
            no10_b.append(float(np.mean([float(np.mean(aeb[fam_idx[g]])) for g in fams_no10])))
            er_a.append(float(np.mean(aea)))
            er_b.append(float(np.mean(aeb)))
            ec_a.append(float(np.mean([float(np.mean(aea[clu_idx[c]])) for c in clusters])))
            ec_b.append(float(np.mean([float(np.mean(aeb[clu_idx[c]])) for c in clusters])))
            eb_a.append(float(np.sum(w_eb_locked * fma)))
            eb_b.append(float(np.sum(w_eb_locked * fmb)))
            f10_a.append(float(np.mean(aea[fam_idx["FAM_10"]])))
            f10_b.append(float(np.mean(aeb[fam_idx["FAM_10"]])))
            f06_a.append(float(np.mean(aea[fam_idx["FAM_06"]])))
            f06_b.append(float(np.mean(aeb[fam_idx["FAM_06"]])))
        per_fam_d = {}
        for gi, g in enumerate(fams):
            dg_seeds = np.array([per_seed_fam_mae[a][s][gi] - per_seed_fam_mae[b][s][gi] for s in seeds], dtype=np.float64)
            per_fam_d[g] = {
                "n_rows": int(len(fam_idx[g])),
                "mean_delta_pp": round(float(np.mean(dg_seeds)), 4),
                "sd_pp": round(float(np.std(dg_seeds, ddof=1)), 4),
            }
        cname = f"{a.split('_')[0]}_minus_{b.split('_')[0]}"
        contrasts[cname] = {
            "equal_family": paired_t8(ef_a, ef_b),
            "lofo_no_fam10": paired_t8(no10_a, no10_b),
            "equal_row": paired_t8(er_a, er_b),
            "equal_cluster": paired_t8(ec_a, ec_b),
            "eb_tau051": paired_t8(eb_a, eb_b),
            "fam10_only": paired_t8(f10_a, f10_b),
            "fam06_only": paired_t8(f06_a, f06_b),
            "per_family_delta_pp": per_fam_d,
        }

    return {
        "family_n_rows": {g: int(len(fam_idx[g])) for g in fams},
        "models": model_metrics,
        "contrasts": contrasts,
    }


def run_gpu_arm(arm_name: str, records, records_v2_chem, y_vals, folds, model_names, seeds, epochs, batch_size, device_arg, run_dir: Path, proto, fold_subset=None):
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
    tag = f"folds={[ft[0] for ft in active_folds]}"
    print(f"\n=== [AE2 POST-HOC GPU fp32] arm={arm_name} | {tag} | device={device} ({dev_name}) | N={len(records):,} | models={model_names} ===", flush=True)

    N = len(records)
    dose_np = np.asarray([[r["log_dose"], r["log_dose"] ** 2] for r in records], dtype=np.float32)
    y_np = np.asarray([y / 100.0 for y in y_vals], dtype=np.float32)

    X_graph_np = np.zeros((N, MAX_NODES_V2, NODE_FEAT_DIM), dtype=np.float32)
    mask_np = np.zeros((N, MAX_NODES_V2), dtype=np.float32)
    bb_prev_np = np.zeros((N, 2, MAX_NODES_V2), dtype=np.float32)
    bb_next_np = np.zeros((N, 2, MAX_NODES_V2), dtype=np.float32)
    pair_idx_np = np.zeros((N, MAX_NODES_V2), dtype=np.int64)
    pair_w_np = np.zeros((N, 2, MAX_NODES_V2), dtype=np.float32)

    for i, (as_v2, ss_v2) in enumerate(records_v2_chem):
        Xg, mg, edges, _ = build_duplex_graph_arrays_v2(as_v2, ss_v2, proto.is_wc_pair, proto.is_wobble_pair)
        X_graph_np[i] = Xg
        mask_np[i] = mg
        bp, bn, pi, pw = edges_to_compact_arrays(edges)
        bb_prev_np[i] = bp
        bb_next_np[i] = bn
        pair_idx_np[i] = pi
        pair_w_np[i] = pw

    X_graph_t = torch.from_numpy(X_graph_np).to(device)
    mask_t = torch.from_numpy(mask_np).to(device)
    bb_prev_t = torch.from_numpy(bb_prev_np).to(device)
    bb_next_t = torch.from_numpy(bb_next_np).to(device)
    pair_idx_t = torch.from_numpy(pair_idx_np).to(device)
    pair_w_t = torch.from_numpy(pair_w_np).to(device)
    dose_t_raw = torch.from_numpy(dose_np).to(device)
    y_t = torch.from_numpy(y_np).to(device)

    class Pos1DSeqModV2(nn.Module):
        uses_adj = False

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

        def forward(self, xg, adj_pack, mask, dose):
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
        uses_adj = True

        def __init__(self, in_dim: int = NODE_FEAT_DIM, hidden: int = 64, layers: int = 3, zero_mods: bool = False, zero_cross_edges: bool = False):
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

        def forward(self, xg, adj_pack, mask, dose):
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
        "B4_Pos1D_SeqMod": lambda: Pos1DSeqModV2(NODE_FEAT_DIM, hidden=64),
        "M2_ModGNN_NoMod": lambda: RelationalModGNNV2(NODE_FEAT_DIM, hidden=64, layers=3, zero_mods=True),
        "M3_ModGNN_NoCrossEdge": lambda: RelationalModGNNV2(NODE_FEAT_DIM, hidden=64, layers=3, zero_cross_edges=True),
        "M1_ModGNN_Full": lambda: RelationalModGNNV2(NODE_FEAT_DIM, hidden=64, layers=3, zero_mods=False),
    }

    def slice_adj(idx_t):
        return (bb_prev_t[idx_t], bb_next_t[idx_t], pair_idx_t[idx_t], pair_w_t[idx_t])

    arm_dir = run_dir / arm_name
    arm_dir.mkdir(parents=True, exist_ok=True)
    total_jobs = len(model_names) * len(active_folds) * len(seeds)
    done_jobs = 0
    ran_times = []
    preds_store = {m: {s: {} for s in seeds} for m in model_names}

    for mname in model_names:
        ctor = ctors[mname]
        for f, tr_idx, te_idx in active_folds:
            tr_idx_t = torch.tensor(tr_idx, dtype=torch.long, device=device)
            te_t = torch.tensor(te_idx, dtype=torch.long, device=device)
            dose_mu = dose_t_raw[tr_idx_t].mean(dim=0, keepdim=True)
            dose_sd = dose_t_raw[tr_idx_t].std(dim=0, keepdim=True).clamp(min=1e-5)
            dose_t = (dose_t_raw - dose_mu) / dose_sd

            te_X, te_mask, te_dose, te_y = X_graph_t[te_t], mask_t[te_t], dose_t[te_t], y_t[te_t]
            te_adj = slice_adj(te_t) if mname != "B4_Pos1D_SeqMod" else None

            tr_by_cl = collections.defaultdict(list)
            for idx in tr_idx:
                tr_by_cl[records[idx]["kmer15_cluster"]].append(idx)
            tr_cl_keys = sorted(tr_by_cl.keys())

            for seed in seeds:
                job_dir = arm_dir / mname / f"fold_{f}" / f"seed_{seed}"
                done_flag = job_dir / "preds.json"
                done_jobs += 1
                bar_n = int(20 * done_jobs / total_jobs)
                bar = "#" * bar_n + "-" * (20 - bar_n)

                if done_flag.exists():
                    saved = json.loads(done_flag.read_text(encoding="utf-8"))
                    for k_s, v_p in saved["preds"].items():
                        preds_store[mname][seed][int(k_s)] = float(v_p)
                    if fold_subset is None:
                        print(f"[{bar}] {done_jobs:3d}/{total_jobs} SKIP {arm_name}:{mname:21s} f={f} s={seed} mae={saved['ho_mae_pp']:.2f}", flush=True)
                    continue

                t0 = time.time()
                rng = random.Random(seed * 1009 + f * 37)
                shuf = tr_cl_keys[:]
                rng.shuffle(shuf)
                n_val_cl = max(1, int(round(0.15 * len(shuf))))
                val_cls = set(shuf[:n_val_cl])
                in_val = [i for ck in val_cls for i in tr_by_cl[ck]]
                in_tr = [i for ck in shuf[n_val_cl:] for i in tr_by_cl[ck]]

                torch.manual_seed(seed)
                np.random.seed(seed)
                if use_cuda:
                    torch.cuda.manual_seed_all(seed)

                model = ctor().to(device)
                opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-3)
                sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))

                in_tr_t = torch.tensor(in_tr, dtype=torch.long, device=device)
                in_val_t = torch.tensor(in_val, dtype=torch.long, device=device)

                tr_X, tr_mask, tr_dose, tr_y = X_graph_t[in_tr_t], mask_t[in_tr_t], dose_t[in_tr_t], y_t[in_tr_t]
                va_X, va_mask, va_dose, va_y = X_graph_t[in_val_t], mask_t[in_val_t], dose_t[in_val_t], y_t[in_val_t]
                if model.uses_adj:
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
                    # Single gather per epoch -> zero-copy contiguous views for all mini-batches!
                    perm = torch.randperm(n_tr, device=device)
                    ep_X, ep_m, ep_d, ep_y = tr_X[perm], tr_mask[perm], tr_dose[perm], tr_y[perm]
                    if model.uses_adj:
                        ep_bp, ep_bn, ep_pi, ep_pw = tr_bp[perm], tr_bn[perm], tr_pi[perm], tr_pw[perm]
                    for start in range(0, n_tr, batch_size):
                        end = start + batch_size
                        adj_b = (ep_bp[start:end], ep_bn[start:end], ep_pi[start:end], ep_pw[start:end]) if model.uses_adj else None
                        opt.zero_grad(set_to_none=True)
                        pred = model(ep_X[start:end], adj_b, ep_m[start:end], ep_d[start:end])
                        loss = F.smooth_l1_loss(pred, ep_y[start:end], beta=0.08)
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                        opt.step()
                    sched.step()

                    model.eval()
                    with torch.inference_mode():
                        vp = model(va_X, va_adj, va_mask, va_dose)
                        v_mae = float((vp - va_y).abs().mean().item() * 100.0)
                        if v_mae < best_val_mae:
                            best_val_mae = v_mae
                            tp = model(te_X, te_adj, te_mask, te_dose)
                            best_ho_mae = float((tp - te_y).abs().mean().item() * 100.0)
                            best_ep = ep
                            best_ho_preds_t = tp.clone()

                best_ho_preds = (best_ho_preds_t.cpu().numpy() * 100.0).tolist()
                job_dir.mkdir(parents=True, exist_ok=True)
                pred_map = {str(idx): round(float(pv), 4) for idx, pv in zip(te_idx, best_ho_preds)}
                done_flag.write_text(json.dumps({
                    "arm": arm_name, "model": mname, "fold": f, "seed": seed,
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
                    f"{arm_name}:{mname:21s} f={f} s={seed} ep={best_ep:02d} ho_mae={best_ho_mae:5.2f} ({dt:.1f}s)",
                    flush=True,
                )

    if fold_subset is not None:
        return None
    return evaluate_track1_arm(records, y_vals, preds_store, seeds)


def main():
    ap = argparse.ArgumentParser(description="AE2 Post-Hoc Representation & Deduplication Sensitivity Audit")
    ap.add_argument("--self-test", action="store_true", help="Run pure-CPU self-test on FAM_10 / WO2023088227A1 / CN108368506A")
    ap.add_argument("--cache-dir", type=Path, help="Directory with CMsiRNA_data_update.tsv")
    ap.add_argument("--audit-only", action="store_true", help="Pure-CPU forensic audit only (skip GPU training)")
    ap.add_argument("--arms", choices=["repr_fix", "ukey_mean", "both"], default="both")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--workers", type=int, default=5, help="Parallel fold workers sharing RTX 4080 (~550MB VRAM each; 5 workers = ~4-5x faster)")
    ap.add_argument("--fold-subset", default="", help="Internal: comma-separated fold indices for child worker")
    ap.add_argument("--run-dir", type=Path, default=DEFAULT_RUN_DIR)
    ap.add_argument("--out-json", type=Path, default=None)
    args = ap.parse_args()

    if args.out_json is None:
        args.out_json = (DEFAULT_OUT.with_name("ae2_forensic_audit_only.json") if args.audit_only else DEFAULT_OUT)

    if args.self_test:
        run_self_test()
        return

    if not args.cache_dir:
        raise SystemExit("Error: --cache-dir is required unless --self-test is passed.")

    t0 = time.time()
    fold_subset = {int(x) for x in args.fold_subset.split(",") if x.strip()} if args.fold_subset else None

    # Parallel 5-fold launcher: saturates RTX 4080 by overlapping 5 independent Python dispatch streams!
    if (not args.audit_only) and (fold_subset is None) and args.workers > 1:
        n_w = min(5, args.workers)
        buckets = [[] for _ in range(n_w)]
        for f in range(5):
            buckets[f % n_w].append(str(f))
        print(f"=== [AE2 PARALLEL LAUNCHER] Launching {n_w} concurrent GPU fold workers on {args.device} (buckets={buckets}) ===", flush=True)
        procs = []
        for b_folds in buckets:
            cmd = [
                sys.executable, str(Path(__file__).resolve()),
                "--cache-dir", str(args.cache_dir),
                "--arms", args.arms,
                "--device", args.device,
                "--epochs", str(args.epochs),
                "--batch-size", str(args.batch_size),
                "--workers", "1",
                "--fold-subset", ",".join(b_folds),
                "--run-dir", str(args.run_dir),
                "--out-json", str(args.out_json),
            ]
            procs.append(subprocess.Popen(cmd))
        failed = [p.wait() for p in procs]
        if any(rc != 0 for rc in failed):
            raise SystemExit(f"One or more parallel workers failed: returncodes={failed}")
        print("=== [AE2 PARALLEL LAUNCHER] All fold workers finished! Aggregating final JSON... ===", flush=True)

    proto = load_mod(PROTO_PATH, "stage5_proto")
    records, records_v2_chem, id_to_mean_y, forensic = run_forensic_audit(args.cache_dir, proto)

    if fold_subset is None:
        print("=== [AE2 FORENSIC CENSUS] ===", flush=True)
        print(json.dumps(forensic, indent=2, ensure_ascii=False), flush=True)

    out_payload = {
        "status": "audit_only" if args.audit_only else "complete",
        "post_hoc_disclaimer": (
            "Strictly post hoc exploratory sensitivity audit triggered by AE2 review; "
            "locked pre-unblinding SAP v1.2.2 outputs remain unmodified."
        ),
        "forensic_census": forensic,
        "arms": {},
    }

    if not args.audit_only:
        folds_t1 = proto.make_zero_leak_folds(records, "s5_leave_family", k_folds=5)
        seeds = proto.FRESH_PRIME_SEEDS
        y_locked = [r["y"] for r in records]
        y_ukey_mean = [id_to_mean_y[r["id"]] for r in records]

        if args.arms in ("repr_fix", "both"):
            res_a = run_gpu_arm(
                "arm_a_repr_fix_locked_y",
                records, records_v2_chem, y_locked, folds_t1,
                ["B4_Pos1D_SeqMod", "M3_ModGNN_NoCrossEdge", "M1_ModGNN_Full", "M2_ModGNN_NoMod"],
                seeds, args.epochs, args.batch_size, args.device, args.run_dir, proto, fold_subset=fold_subset,
            )
            if res_a is not None:
                out_payload["arms"]["arm_a_repr_fix_locked_y"] = res_a
        if args.arms in ("ukey_mean", "both"):
            res_b = run_gpu_arm(
                "arm_b_repr_fix_ukey_mean_y",
                records, records_v2_chem, y_ukey_mean, folds_t1,
                ["B4_Pos1D_SeqMod", "M3_ModGNN_NoCrossEdge", "M1_ModGNN_Full"],
                seeds, args.epochs, args.batch_size, args.device, args.run_dir, proto, fold_subset=fold_subset,
            )
            if res_b is not None:
                out_payload["arms"]["arm_b_repr_fix_ukey_mean_y"] = res_b

    if fold_subset is None:
        out_payload["runtime_sec"] = round(time.time() - t0, 2)
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(out_payload, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\n=== Saved AE2 post-hoc sensitivity results -> {args.out_json} ({out_payload['runtime_sec']:.1f}s) ===", flush=True)


if __name__ == "__main__":
    main()
