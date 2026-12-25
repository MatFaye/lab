#!/usr/bin/env python3
"""Stage 5: Modification-Aware Multi-Relational Duplex GNN (`ModGNN`) vs.
Feature-Matched Structure-Free Baselines on Clean 13-Gene `CMsiRNAdb` (`S5_mod`).

Implements the constructive "After the Data Contract" validation benchmark for our
unified single-paper storyline (zero feature asymmetry & zero 15-mer tiling leakage):
  1. Pillar 3 (Contract `S5_mod`): Merges complete official `CMsiRNAdb` bulk + 12 valid
     per-gene TSVs by unique `ID`, enforces convertible nM molar dose, physical
     inhibition in [0, 100], and modification-preserving analytical-unit deduplication.
  2. Pillar 1 (`source_family_id` + 15-mer clustering): Clusters overlapping patents into
     `source_family_id` groups via Union-Find AND clusters antisense sequences via shared
     15-mer Union-Find (`kmer15_cluster`), enforcing ZERO exact antisense leak AND ZERO
     >=15-nt sliding-window tiling leak across train/val/test folds.
  3. Pillar 2 (Bipartite Connectivity Gate): Builds `source_family_id x norm_dose`
     bipartite graph and restricts evaluation to the giant connected component.
  4. Pillar 4 (Fair 6-Model Ablation Ladder, 9 Fresh Prime Seeds 101..139):
     - `B0_ConstMedian`         : Train-fold median baseline
     - `B1_DoseSeq_Ridge`       : Modification-blind linear baseline (dose + seq)
     - `B2_DoseSeqMod_Ridge`    : Modification-aware linear baseline (72-dim dose+seq+mod)
     - `B3_MLP_SeqMod`          : 72-dim summary modification-aware MLP (9 seeds)
     - `B4_Pos1D_SeqMod`        : IDENTICAL [50, 22] per-position 1D-CNN + FiLM dose, ZERO graph edges (9 seeds)
     - `M2_ModGNN_NoMod`        : Duplex GNN with chemical mod channels zeroed (9 seeds)
     - `M3_ModGNN_NoCrossEdge`  : [50, 22] + PO/PS backbone edges ONLY, cross-strand pair edges ablated (9 seeds)
     - `M1_ModGNN_Full`         : Full [50, 22] + all 4 relational edges (PO, PS, WC, Wobble/Mismatch; 9 seeds)

Two pre-registered evaluation tracks (both 5-fold CV, 0 exact antisense leak):
  - Track A (`s5_leave_family`): Leave-`source_family_id`-out 5-fold CV on the
    giant connected component (hard cross-patent extrapolation).
  - Track B (`s5_within_family_target`): Target-antisense-grouped 5-fold CV
    within the giant connected component (isolates sequence + chemical-modification
    generalization when assay/patent shifts are controlled).

Usage:
    # 0. Synthetic smoke test (AGENTS.md compliant, <2 sec, no real data touched):
    python3 work/2026-12-23/stage5_modgnn/train_cmsirnadb_modgnn_protocol.py --self-test

    # 1. Pure-Python baselines + S5_mod audit (runs on any CPU without PyTorch):
    python3 work/2026-12-23/stage5_modgnn/train_cmsirnadb_modgnn_protocol.py \
        --cache-dir .cache/cmsirnadb --baselines-only

    # 2. Full RTX 4080 GPU 9-fresh-seed neural arena (resumable, ~6-10 min on RTX 4080):
    python work/2026-12-23/stage5_modgnn/train_cmsirnadb_modgnn_protocol.py \
        --cache-dir .cache/cmsirnadb --device auto --epochs 40 --batch-size 256
"""
import argparse
import collections
import csv
import glob
import json
import math
import os
import random
import re
import statistics
import sys
import tempfile
import time
from pathlib import Path

FRESH_PRIME_SEEDS = [101, 103, 107, 109, 113, 127, 131, 137, 139]
MAX_STRAND_LEN = 25   # 25 AS + 25 SS = 50 nodes max per siRNA duplex
MAX_NODES = MAX_STRAND_LEN * 2

# Node feature layout (dim = 22):
#   [0:5]   base one-hot: A, U/T, C, G, other
#   [5:11]  2'-sugar chemistry: 2'-OH (RNA), 2'-OMe, 2'-F, 2'-Deoxy (DNA), LNA/GNA/UNA/MOE, other_mod
#   [11:16] phosphate / terminal chemistry: PO, 3'-PS, 5'-VP/EVP, conjugate/GalNAc/lipid, abasic/inverted
#   [16:22] positional geometry: is_antisense, norm_pos, is_seed(2-8 AS), is_cleavage(10-11 AS), is_5p_end, is_3p_overhang
NODE_FEAT_DIM = 22
NUM_RELATIONS = 4  # 0: BACKBONE_PO, 1: BACKBONE_PS, 2: BASEPAIR_WC, 3: BASEPAIR_WOBBLE_OR_MISMATCH
MOD_FEAT_SLICE = slice(5, 16)  # Zeroed in M2_ModGNN_NoMod ablation


# ---------------------------------------------------------------------------
# Pure-Python utilities (Union-Find, Parsing, Exact Ridge, Two-Level Bootstrap)
# ---------------------------------------------------------------------------

class UnionFind:
    def __init__(self):
        self.p = {}

    def find(self, x):
        self.p.setdefault(x, x)
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[rb] = ra


def norm_conc_nm(raw: str):
    if not raw:
        return None, None, False
    s = raw.strip().replace(" ", "").replace("μ", "u").replace("µ", "u")
    if not s or s.lower() in {"na", "n/a", "nan", "none", "null", "-", "unknown"}:
        return None, None, False
    m = re.match(r"^([0-9]*\.?[0-9]+(?:[eE][+-]?[0-9]+)?)(pM|nM|uM|mM|M|ng/mL|ug/mL|mg/kg|ug/kg|n|u|p)$", s, re.I)
    if not m:
        return s.lower(), None, False
    val = float(m.group(1))
    u = m.group(2).lower()
    mult = {"pm": 1e-3, "p": 1e-3, "nm": 1.0, "n": 1.0, "um": 1e3, "u": 1e3, "mm": 1e6, "m": 1e9}
    if u in mult:
        nm = val * mult[u]
        if nm <= 0:
            return None, None, False
        return f"{nm:.6g}_nM", nm, True
    return f"{val:g}_{u}", None, False


def parse_float(s):
    if s is None:
        return None
    s = str(s).strip().replace("%", "")
    if not s or s.lower() in {"na", "n/a", "nan", "none", "null", "-"}:
        return None
    try:
        v = float(s)
        return v if math.isfinite(v) else None
    except ValueError:
        return None


def clean_seq(raw: str) -> str:
    s = (raw or "").strip().upper().replace("T", "U")
    return re.sub(r"[^ACGU]", "", s)


def parse_mod_token(tok_desc: str, fallback_base: str = ""):
    """Map one CMsiRNAdb ModMapper position annotation to structured chemistry flags."""
    d = (tok_desc or "").strip()
    dl = d.lower()

    # 1) Base identity
    base = fallback_base
    if not base:
        if "adenosine" in dl or d == "A" or re.search(r"\bda\b", dl):
            base = "A"
        elif "uridine" in dl or "thymidine" in dl or d in ("U", "T") or re.search(r"\bdt\b", dl):
            base = "U"
        elif "cytidine" in dl or d == "C" or re.search(r"\bdc\b", dl):
            base = "C"
        elif "guanosine" in dl or d == "G" or re.search(r"\bdg\b", dl):
            base = "G"
        else:
            base = "N"

    # 2) 2'-sugar chemistry (mutually exclusive 6 classes)
    if "2'-o-methyl" in dl or "2'-ome" in dl or "2'-methoxy" in dl:
        sugar = 1  # 2'-OMe
    elif "2'-fluoro" in dl or "2'-f" in dl:
        sugar = 2  # 2'-F
    elif "2'-deoxy" in dl or "deoxy" in dl or d in ("dA", "dT", "dC", "dG"):
        sugar = 3  # 2'-Deoxy (DNA)
    elif any(k in dl for k in ("lna", "locked", "gna", "glycol", "una", "unlocked", "moe", "2'-o-moe", "ena", "bna", "cet")):
        sugar = 4  # LNA/GNA/UNA/MOE
    elif d in ("A", "U", "C", "G", "T", "") or dl in ("adenosine", "uridine", "cytidine", "guanosine"):
        sugar = 0  # unmodified 2'-OH RNA
    else:
        sugar = 5  # other modified sugar/base

    # 3) Phosphate / terminal chemistry (multi-hot flags)
    is_ps = ("phosphorothioate" in dl) or ("phosphorodithioate" in dl) or ("ps" in dl.split())
    is_vp = ("vinyl" in dl) or ("evp" in dl) or ("5'-p" in dl) or ("phosphonate" in dl)
    is_conj = any(k in dl for k in ("galnac", "l96", "cholesterol", "lipid", "c16", "peg", "conjugat", "ligand"))
    is_abasic = ("abasic" in dl) or ("inverted" in dl) or ("idt" in dl)
    is_po = not is_ps

    return base, sugar, (is_po, is_ps, is_vp, is_conj, is_abasic)


def parse_strand_chemistry(seq_raw: str, mod_types_raw: str):
    """Return list of per-position dicts up to MAX_STRAND_LEN."""
    seq = clean_seq(seq_raw)
    pos_map = {}
    if mod_types_raw:
        for part in mod_types_raw.split("||"):
            part = part.strip()
            if "*" in part:
                idx_s, desc = part.split("*", 1)
                idx_s = idx_s.strip()
                if idx_s.isdigit():
                    pos_map[int(idx_s) - 1] = desc.strip()
    L = min(MAX_STRAND_LEN, max(len(seq), max(pos_map.keys()) + 1 if pos_map else 0))
    out = []
    for i in range(L):
        fb = seq[i] if i < len(seq) else ""
        desc = pos_map.get(i, fb)
        base, sugar, phos = parse_mod_token(desc, fb)
        out.append({"base": base, "sugar": sugar, "phos": phos})
    return out


def is_wc_pair(b1: str, b2: str) -> bool:
    return (b1, b2) in {("A", "U"), ("U", "A"), ("G", "C"), ("C", "G")}


def is_wobble_pair(b1: str, b2: str) -> bool:
    return (b1, b2) in {("G", "U"), ("U", "G")}


def extract_tabular_features(r, as_chem, ss_chem, log_dose: float):
    """Return (seq_only_vec, seq_plus_mod_vec) for fair linear & MLP baselines."""
    aseq = clean_seq(r.get("Antisense_seqence") or "")
    sseq = clean_seq(r.get("Sense_seqence") or "")
    La = max(1, len(aseq))
    Ls = max(1, len(sseq))

    gc_a = (aseq.count("G") + aseq.count("C")) / La
    au5_a = (aseq[:4].count("A") + aseq[:4].count("U")) / max(1, min(4, La))
    gc3_a = (aseq[-4:].count("G") + aseq[-4:].count("C")) / max(1, min(4, La))
    seed_gc = (aseq[1:8].count("G") + aseq[1:8].count("C")) / max(1, min(7, max(1, La - 1)))
    p1_u = 1.0 if aseq[:1] == "U" else 0.0
    p1_a = 1.0 if aseq[:1] == "A" else 0.0
    p10_a = 1.0 if len(aseq) >= 10 and aseq[9] in ("A", "U") else 0.0
    gc_s = (sseq.count("G") + sseq.count("C")) / Ls if sseq else gc_a
    # Dinucleotide composition on antisense (16 features)
    di_keys = [a + b for a in "ACGU" for b in "ACGU"]
    di_cnt = collections.Counter(aseq[i:i + 2] for i in range(max(0, len(aseq) - 1)))
    di_den = max(1, len(aseq) - 1)
    di_vec = [di_cnt[k] / di_den for k in di_keys]

    seq_vec = [log_dose, log_dose * log_dose, float(La) / 25.0, float(Ls) / 25.0,
               gc_a, gc_s, au5_a, gc3_a, seed_gc, p1_u, p1_a, p10_a] + di_vec  # 28 dims

    # Modification profile vector (both global strand fractions + critical-region fractions!)
    def _mod_summary(chem):
        n = max(1, len(chem))
        sug_fracs = [sum(1 for c in chem if c["sugar"] == s) / n for s in range(6)]
        ps_frac = sum(1 for c in chem if c["phos"][1]) / n
        vp_any = 1.0 if any(c["phos"][2] for c in chem) else 0.0
        conj_any = 1.0 if any(c["phos"][3] for c in chem) else 0.0
        abasic_any = 1.0 if any(c["phos"][4] for c in chem) else 0.0
        # Positional sub-regions: 5' end (0:2), seed (1:8), central/cleavage (8:12), 3' tail (12:)
        reg_ome, reg_f, reg_ps = [], [], []
        for lo, hi in [(0, 2), (1, 8), (8, 12), (12, n)]:
            sub = chem[lo:hi]
            m = max(1, len(sub))
            reg_ome.append(sum(1 for c in sub if c["sugar"] == 1) / m)
            reg_f.append(sum(1 for c in sub if c["sugar"] == 2) / m)
            reg_ps.append(sum(1 for c in sub if c["phos"][1]) / m)
        return sug_fracs + [ps_frac, vp_any, conj_any, abasic_any] + reg_ome + reg_f + reg_ps  # 22 dims

    mod_vec = _mod_summary(as_chem) + _mod_summary(ss_chem)  # 44 dims
    return seq_vec, seq_vec + mod_vec  # 28 dims vs 72 dims


def build_duplex_graph_arrays(as_chem, ss_chem):
    """Build padded dense node features [MAX_NODES, 22], mask [MAX_NODES],
    and 4-relation adjacency [4, MAX_NODES, MAX_NODES] for pure batched GPU GNN."""
    base_idx = {"A": 0, "U": 1, "C": 2, "G": 3}
    X = [[0.0] * NODE_FEAT_DIM for _ in range(MAX_NODES)]
    mask = [0.0] * MAX_NODES
    # Store sparse edge tuples (rel, u, v) to keep Python build super fast
    edges = []

    La = len(as_chem)
    Ls = len(ss_chem)
    for i, c in enumerate(as_chem):
        u = i
        mask[u] = 1.0
        X[u][base_idx.get(c["base"], 4)] = 1.0
        X[u][5 + c["sugar"]] = 1.0
        for p_i, flag in enumerate(c["phos"]):
            X[u][11 + p_i] = 1.0 if flag else 0.0
        X[u][16] = 1.0  # is_antisense
        X[u][17] = i / max(1.0, La - 1.0)
        X[u][18] = 1.0 if 1 <= i <= 7 else 0.0   # seed pos 2..8
        X[u][19] = 1.0 if 9 <= i <= 10 else 0.0  # AGO2 cleavage pos 10..11
        X[u][20] = 1.0 if i == 0 else 0.0        # 5' anchor
        X[u][21] = 1.0 if i >= max(0, La - 2) else 0.0  # 3' overhang
        if i + 1 < La:
            rel = 1 if c["phos"][1] else 0  # PS vs PO backbone linkage
            edges.append((rel, u, u + 1))
            edges.append((rel, u + 1, u))

    offset = MAX_STRAND_LEN
    for j, c in enumerate(ss_chem):
        v = offset + j
        mask[v] = 1.0
        X[v][base_idx.get(c["base"], 4)] = 1.0
        X[v][5 + c["sugar"]] = 1.0
        for p_i, flag in enumerate(c["phos"]):
            X[v][11 + p_i] = 1.0 if flag else 0.0
        X[v][16] = 0.0  # sense strand
        X[v][17] = j / max(1.0, Ls - 1.0)
        X[v][20] = 1.0 if j == 0 else 0.0
        X[v][21] = 1.0 if j >= max(0, Ls - 2) else 0.0
        if j + 1 < Ls:
            rel = 1 if c["phos"][1] else 0
            edges.append((rel, v, v + 1))
            edges.append((rel, v + 1, v))

    # Antiparallel duplex base-pairing edges (19-nt canonical core alignment: AS[0..core-1] <-> SS[core-1..0])
    core = min(19, La, Ls)
    if core >= 12:
        # Find best antiparallel offset by maximizing Watson-Crick matches
        best_off, best_hits = 0, -1
        for off in range(0, max(1, Ls - core + 1)):
            hits = sum(
                1 for k in range(core)
                if is_wc_pair(as_chem[k]["base"], ss_chem[off + core - 1 - k]["base"])
            )
            if hits > best_hits:
                best_hits = hits
                best_off = off
        for k in range(core):
            u = k
            v = offset + best_off + core - 1 - k
            b1, b2 = as_chem[k]["base"], ss_chem[best_off + core - 1 - k]["base"]
            rel = 2 if is_wc_pair(b1, b2) else 3  # WC vs Wobble/Mismatch
            edges.append((rel, u, v))
            edges.append((rel, v, u))

    return X, mask, edges


def rankdata(xs):
    pairs = sorted(enumerate(xs), key=lambda p: p[1])
    ranks = [0.0] * len(xs)
    i = 0
    while i < len(pairs):
        j = i
        while j + 1 < len(pairs) and pairs[j + 1][1] == pairs[i][1]:
            j += 1
        avg_r = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            ranks[pairs[k][0]] = avg_r
        i = j + 1
    return ranks


def spearman(x, y):
    if len(x) < 3:
        return float("nan")
    rx, ry = rankdata(x), rankdata(y)
    mx, my = statistics.mean(rx), statistics.mean(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den = math.sqrt(sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry))
    return num / den if den > 0 else 0.0


def solve_linear(A, b):
    n = len(b)
    M = [row[:] + [b[i]] for i, row in enumerate(A)]
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(M[r][col]))
        M[col], M[piv] = M[piv], M[col]
        d = M[col][col]
        if abs(d) < 1e-12:
            d = 1e-12
        inv = 1.0 / d
        for j in range(col, n + 1):
            M[col][j] *= inv
        for r in range(n):
            if r != col and M[r][col] != 0.0:
                f = M[r][col]
                for j in range(col, n + 1):
                    M[r][j] -= f * M[col][j]
    return [M[i][n] for i in range(n)]


def fit_predict_ridge(X_tr, y_tr, X_te, lam=25.0):
    try:
        import numpy as np
        Xtr = np.asarray(X_tr, dtype=np.float64)
        ytr = np.asarray(y_tr, dtype=np.float64)
        Xte = np.asarray(X_te, dtype=np.float64)
        mu = Xtr.mean(axis=0, keepdims=True)
        sd = Xtr.std(axis=0, keepdims=True)
        sd = np.where(sd > 1e-12, sd, 1.0)
        Xs = (Xtr - mu) / sd
        ym = float(ytr.mean())
        A = Xs.T @ Xs + lam * np.eye(Xs.shape[1], dtype=np.float64)
        b = Xs.T @ (ytr - ym)
        w = np.linalg.solve(A, b)
        return (ym + ((Xte - mu) / sd) @ w).tolist()
    except ImportError:
        pass
    n, p = len(X_tr), len(X_tr[0])
    means = [sum(X_tr[i][j] for i in range(n)) / n for j in range(p)]
    stds = []
    for j in range(p):
        v = sum((X_tr[i][j] - means[j]) ** 2 for i in range(n)) / n
        stds.append(math.sqrt(v) if v > 1e-12 else 1.0)
    y_mean = sum(y_tr) / n
    XtX = [[0.0] * p for _ in range(p)]
    Xty = [0.0] * p
    for i in range(n):
        xs = [(X_tr[i][j] - means[j]) / stds[j] for j in range(p)]
        yc = y_tr[i] - y_mean
        for j in range(p):
            xj = xs[j]
            if xj == 0.0:
                continue
            Xty[j] += xj * yc
            rj = XtX[j]
            for k in range(j, p):
                rj[k] += xj * xs[k]
    for j in range(p):
        XtX[j][j] += lam
        for k in range(j):
            XtX[j][k] = XtX[k][j]
    w = solve_linear(XtX, Xty)
    return [y_mean + sum(((x[j] - means[j]) / stds[j]) * w[j] for j in range(p)) for x in X_te]


def two_level_bootstrap_delta_ci(err_a_by_seed, err_b_by_seed, clusters, B=3000, paired=True, rng_seed=20261224):
    """Two-level bootstrap 95% CI for mean(err_a) - mean(err_b) across (sequence_clusters x seeds).
    err_a_by_seed, err_b_by_seed: list of length S (seeds), each a list of length N (per-row abs errors).
    Negative delta => model A has LOWER MAE (better) than model B.
    """
    S = len(err_a_by_seed)
    assert S == len(err_b_by_seed) and S >= 1
    cl_idx = collections.defaultdict(list)
    for idx, c in enumerate(clusters):
        cl_idx[c].append(idx)
    cl_keys = sorted(cl_idx.keys())
    C = len(cl_keys)
    # Precompute cluster sums and counts per seed for fast O(B * (S + C)) resampling
    cnts = [len(cl_idx[k]) for k in cl_keys]
    sum_a = [[sum(err_a_by_seed[s][i] for i in cl_idx[k]) for k in cl_keys] for s in range(S)]
    sum_b = [[sum(err_b_by_seed[s][i] for i in cl_idx[k]) for k in cl_keys] for s in range(S)]
    rng = random.Random(rng_seed)
    deltas = []
    for _ in range(B):
        sa = [rng.randrange(S) for _ in range(S)]
        sb = sa if paired else [rng.randrange(S) for _ in range(S)]
        cs = [rng.randrange(C) for _ in range(C)]
        tot_n = sum(cnts[c] for c in cs)
        ma = sum(sum_a[s][c] for s in sa for c in cs) / (S * tot_n)
        mb = sum(sum_b[s][c] for s in sb for c in cs) / (S * tot_n)
        deltas.append(ma - mb)
    deltas.sort()
    lo = deltas[int(0.025 * B)]
    hi = deltas[int(0.975 * B)]
    pt = (sum(sum(sum_a[s]) for s in range(S)) - sum(sum(sum_b[s]) for s in range(S))) / (S * len(clusters))
    return round(pt, 3), round(lo, 3), round(hi, 3)


# ---------------------------------------------------------------------------
# Stage 5 Data Ingestion: Official 13-Gene CMsiRNAdb -> S5_mod + 4 Pillars
# ---------------------------------------------------------------------------

def load_cmsirnadb_merged(cache_dir: Path):
    by_id = {}
    paths = []
    bulk = cache_dir / "CMsiRNA_data_update.tsv"
    if bulk.exists():
        paths.append(bulk)
    gdir = cache_dir / "genes"
    if gdir.is_dir():
        paths.extend(sorted(gdir.glob("*.tsv")))
    # Also allow flat directory with *.tsv
    for p in sorted(cache_dir.glob("patent_dataset_*.tsv")):
        if p not in paths:
            paths.append(p)
    if not paths:
        raise FileNotFoundError(
            f"No CMsiRNAdb TSV files found in {cache_dir}. Run:\n"
            f"  python3 work/2026-12-23/stage5_modgnn/fetch_cmsirnadb_official.py --out-dir {cache_dir}"
        )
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
                rid = (r.get("ID") or "").strip()
                if rid and rid not in by_id:
                    by_id[rid] = r
    return list(by_id.values())


def build_clean_s5_mod_dataset(raw_rows):
    """Apply Pillar 3 (S5_mod) + Pillar 1 (source_family_id) + Pillar 2 (connected component)."""
    # 1) Pillar 3: S5_mod (convertible nM molar dose + inhibition in [0,100] + mod-preserving dedup)
    unit_seen = {}
    for r in raw_rows:
        pid = (r.get("patent_ID") or "").strip()
        aseq = clean_seq(r.get("Antisense_seqence") or "")
        sseq = clean_seq(r.get("Sense_seqence") or "")
        c_str, nm, is_molar = norm_conc_nm(r.get("Concentration") or "")
        y = parse_float(r.get("Inhibition"))
        if not (pid and len(aseq) >= 15 and is_molar and nm and nm > 0 and y is not None and 0.0 <= y <= 100.0):
            continue
        mod_as = (r.get("Modification_Types_Antisense_strand") or r.get("Modifications_AntiSense_strand") or "").strip()
        mod_ss = (r.get("Modification_Types_Sense_strand") or r.get("Modifications_sense_strand") or "").strip()
        ukey = (
            pid, aseq, sseq, mod_as, mod_ss, c_str,
            (r.get("Cell_Type") or "").strip().lower(),
            (r.get("Time_of_administration") or "").strip().lower(),
        )
        if ukey not in unit_seen:
            unit_seen[ukey] = (r, pid, aseq, sseq, c_str, nm, y)

    s5_items = list(unit_seen.values())

    # 2) Pillar 1: Cluster overlapping patents into source_family_id via Union-Find
    uf_fam = UnionFind()
    seq_pids = collections.defaultdict(set)
    seqval_pids = collections.defaultdict(set)
    title_pids = collections.defaultdict(set)
    all_pids = set()
    for r, pid, aseq, _, _, _, y in s5_items:
        all_pids.add(pid)
        uf_fam.find(pid)
        seq_pids[aseq].add(pid)
        seqval_pids[(aseq, round(y, 2))].add(pid)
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
    for s in seqval_pids.values():
        if len(s) > 1:
            sp = sorted(s)
            for p in sp[1:]:
                uf_fam.union(sp[0], p)
    for s in title_pids.values():
        if len(s) > 1:
            sp = sorted(s)
            for p in sp[1:]:
                uf_fam.union(sp[0], p)

    fam_members = collections.defaultdict(list)
    for pid in sorted(all_pids):
        fam_members[uf_fam.find(pid)].append(pid)
    root_to_fam_id = {root: f"FAM_{idx:02d}" for idx, root in enumerate(sorted(fam_members.keys()), 1)}
    pid_to_fam = {pid: root_to_fam_id[uf_fam.find(pid)] for pid in all_pids}

    # 3) Pillar 2: Bipartite connectivity on (source_family_id x norm_dose) -> keep giant connected component
    uf_bip = UnionFind()
    for _, pid, _, _, c_str, _, _ in s5_items:
        uf_bip.union(("F", pid_to_fam[pid]), ("D", c_str))
    comp_fams = collections.defaultdict(set)
    for fam in set(pid_to_fam.values()):
        comp_fams[uf_bip.find(("F", fam))].add(fam)
    giant_fams = max(comp_fams.values(), key=len) if comp_fams else set()

    # Count matched modification pairs (same patent + same antisense + same dose + diff mod)
    raw_patents_before = sorted({(r.get("patent_ID") or "").strip() for r in raw_rows if (r.get("patent_ID") or "").strip()})
    seq_mod_sets = collections.defaultdict(set)
    records = []
    for r, pid, aseq, sseq, c_str, nm, y in s5_items:
        fam = pid_to_fam[pid]
        if fam not in giant_fams:
            continue
        as_chem = parse_strand_chemistry(r.get("Antisense_seqence") or "", r.get("Modification_Types_Antisense_strand") or "")
        ss_chem = parse_strand_chemistry(r.get("Sense_seqence") or "", r.get("Modification_Types_Sense_strand") or "")
        log_d = math.log10(nm)
        seq_vec, seq_mod_vec = extract_tabular_features(r, as_chem, ss_chem, log_d)
        mod_sig = tuple((c["sugar"], c["phos"][1], c["phos"][2]) for c in as_chem)
        seq_mod_sets[(fam, aseq, c_str)].add(mod_sig)
        records.append({
            "id": (r.get("ID") or "").strip(),
            "patent_id": pid,
            "source_family_id": fam,
            "gene": (r.get("Target_Gene") or "").strip(),
            "antisense": aseq,
            "dose_nm": nm,
            "log_dose": log_d,
            "y": y,
            "as_chem": as_chem,
            "ss_chem": ss_chem,
            "seq_vec": seq_vec,
            "seq_mod_vec": seq_mod_vec,
        })

    # Shared 15-mer Union-Find clustering across all unique antisense sequences
    # Prevents 1-6 nt shifted tiling walks from leaking across train/val/test folds!
    uniq_seqs = sorted({x["antisense"] for x in records})
    uf_kmer = UnionFind()
    kmer_first = {}
    KMER = 15
    for seq in uniq_seqs:
        uf_kmer.find(seq)
        if len(seq) >= KMER:
            for pos in range(len(seq) - KMER + 1):
                km = seq[pos:pos + KMER]
                if km in kmer_first:
                    uf_kmer.union(seq, kmer_first[km])
                else:
                    kmer_first[km] = seq
    kmer_roots = sorted({uf_kmer.find(s) for s in uniq_seqs})
    root_to_cid = {rt: f"KM15_{idx:05d}" for idx, rt in enumerate(kmer_roots, 1)}
    seq_to_cid = {s: root_to_cid[uf_kmer.find(s)] for s in uniq_seqs}
    for x in records:
        x["kmer15_cluster"] = seq_to_cid[x["antisense"]]

    n_mod_swap_groups = sum(1 for v in seq_mod_sets.values() if len(v) >= 2)
    n_mod_swap_rows = sum(len(v) for v in seq_mod_sets.values() if len(v) >= 2)
    audit = {
        "raw_merged_rows": len(raw_rows),
        "raw_patents_before_filter": len(raw_patents_before),
        "s5_mod_rows": len(s5_items),
        "s5_mod_patents": len(all_pids),
        "source_families": len(fam_members),
        "bipartite_components": len(comp_fams),
        "giant_comp_families": len(giant_fams),
        "giant_comp_rows": len(records),
        "unique_antisense_in_giant": len(uniq_seqs),
        "kmer15_clusters_in_giant": len(kmer_roots),
        "same_seq_dose_diff_mod_groups": n_mod_swap_groups,
        "same_seq_dose_diff_mod_rows": n_mod_swap_rows,
    }
    return records, audit


def make_zero_leak_folds(records, track: str, k_folds: int = 5):
    """Build 5 balanced folds with strict zero exact-antisense AND zero shared-15mer leakage.
    - `s5_leave_family`: group by `source_family_id`, then purge any train rows sharing
      a 15-mer cluster with test (guaranteed 0 exact leak AND 0 >=15-nt tiling leak!).
    - `s5_within_family_target`: group by shared 15-mer Union-Find cluster (`kmer15_cluster`),
      isolating sequence + modification generalization without shifted-window tiling leakage.
    """
    if track == "s5_leave_family":
        grp_key = lambda x: x["source_family_id"]
    elif track == "s5_within_family_target":
        grp_key = lambda x: x["kmer15_cluster"]
    else:
        raise ValueError(f"Unknown track: {track}")

    grp_cnt = collections.Counter(grp_key(x) for x in records)
    sorted_grps = sorted(grp_cnt.keys(), key=lambda g: (-grp_cnt[g], g))
    k = min(k_folds, len(sorted_grps))
    loads = [0] * k
    g2f = {}
    for g in sorted_grps:
        f = min(range(k), key=lambda i: loads[i])
        g2f[g] = f
        loads[f] += grp_cnt[g]

    folds = []
    for f in range(k):
        te_idx = [i for i, x in enumerate(records) if g2f[grp_key(x)] == f]
        te_clusters = {records[i]["kmer15_cluster"] for i in te_idx}
        tr_idx = [
            i for i, x in enumerate(records)
            if g2f[grp_key(x)] != f and records[i]["kmer15_cluster"] not in te_clusters
        ]
        # Hard zero-leak assertion (both exact antisense and >=15-nt sliding window)
        assert len({records[i]["antisense"] for i in tr_idx} & {records[i]["antisense"] for i in te_idx}) == 0
        assert len({records[i]["kmer15_cluster"] for i in tr_idx} & te_clusters) == 0
        folds.append((f, tr_idx, te_idx))
    return folds


def run_linear_baselines(records, folds, track: str):
    """Run exact B0_ConstMedian, B1_DoseSeq_Ridge, B2_DoseSeqMod_Ridge with both pooled & within-fold rho."""
    out_preds = {
        "B0_ConstMedian": {},
        "B1_DoseSeq_Ridge": {},
        "B2_DoseSeqMod_Ridge": {},
    }
    fold_rhos = {m: [] for m in out_preds}
    for f, tr_idx, te_idx in folds:
        y_tr = [records[i]["y"] for i in tr_idx]
        y_te = [records[i]["y"] for i in te_idx]
        med = statistics.median(y_tr)
        X1_tr = [records[i]["seq_vec"] for i in tr_idx]
        X1_te = [records[i]["seq_vec"] for i in te_idx]
        X2_tr = [records[i]["seq_mod_vec"] for i in tr_idx]
        X2_te = [records[i]["seq_mod_vec"] for i in te_idx]
        p1 = fit_predict_ridge(X1_tr, y_tr, X1_te, lam=25.0)
        p2 = fit_predict_ridge(X2_tr, y_tr, X2_te, lam=50.0)
        fold_rhos["B0_ConstMedian"].append(0.0)
        fold_rhos["B1_DoseSeq_Ridge"].append(spearman(y_te, p1))
        fold_rhos["B2_DoseSeqMod_Ridge"].append(spearman(y_te, p2))
        for idx, pred1, pred2 in zip(te_idx, p1, p2):
            out_preds["B0_ConstMedian"][idx] = med
            out_preds["B1_DoseSeq_Ridge"][idx] = pred1
            out_preds["B2_DoseSeqMod_Ridge"][idx] = pred2

    summary = []
    all_idx = sorted(out_preds["B0_ConstMedian"].keys())
    y_all = [records[i]["y"] for i in all_idx]
    cl_all = [records[i]["kmer15_cluster"] for i in all_idx]
    err_b1 = [[abs(out_preds["B1_DoseSeq_Ridge"][i] - records[i]["y"]) for i in all_idx]]
    err_b2 = [[abs(out_preds["B2_DoseSeqMod_Ridge"][i] - records[i]["y"]) for i in all_idx]]
    d_mod, lo_mod, hi_mod = two_level_bootstrap_delta_ci(err_b2, err_b1, cl_all, B=2000, paired=True)

    for mname in ("B0_ConstMedian", "B1_DoseSeq_Ridge", "B2_DoseSeqMod_Ridge"):
        preds = [out_preds[mname][i] for i in all_idx]
        abs_e = [abs(p - y) for p, y in zip(preds, y_all)]
        mae = sum(abs_e) / len(y_all)
        medae = statistics.median(abs_e)
        rmse = math.sqrt(sum((p - y) ** 2 for p, y in zip(preds, y_all)) / len(y_all))
        rho = spearman(y_all, preds)
        f_rho = statistics.mean(fold_rhos[mname])
        summary.append({
            "track": track,
            "model": mname,
            "n_seeds": 1,
            "n_eval": len(y_all),
            "mae_pp": round(mae, 3),
            "medae_pp": round(medae, 3),
            "sd_mae_pp": 0.0,
            "rmse_pp": round(rmse, 3),
            "spearman_rho": round(rho, 4),
            "fold_mean_rho": round(f_rho, 4),
            "early_stop_gap_pp": 0.0,
            "delta_vs_B2_paired_ci": "Anchor (0.00)" if mname == "B2_DoseSeqMod_Ridge" else (
                f"{-d_mod:+.2f} [{-hi_mod:+.2f}, {-lo_mod:+.2f}]" if mname == "B1_DoseSeq_Ridge" else "—"
            ),
        })
    return summary, out_preds


# ---------------------------------------------------------------------------
# PyTorch VRAM-Resident Batched Models (Fair 5-Model Ablation Ladder!)
#   B3_MLP_SeqMod         : 72-dim summary MLP
#   B4_Pos1D_SeqMod       : IDENTICAL [50, 22] per-position 1D-CNN + FiLM dose (ZERO graph edges!)
#   M2_ModGNN_NoMod       : Duplex GNN with chemical modification channels zeroed
#   M3_ModGNN_NoCrossEdge : [50, 22] + PO/PS backbone edges ONLY (cross-strand basepair edges ablated!)
#   M1_ModGNN_Full        : Full [50, 22] + all 4 typed edges (PO, PS, WC, Wobble/Mismatch)
# ---------------------------------------------------------------------------

def run_torch_neural_arena(records, folds, track: str, seeds, epochs: int, batch_size: int,
                           device_arg: str, run_dir: Path, baseline_preds):
    import numpy as np
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    if device_arg == "auto":
        if torch.cuda.is_available():
            device = torch.device("cuda:0")
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            device = torch.device("mps")
        else:
            device = torch.device("cpu")
    else:
        device = torch.device(device_arg)
    dev_name = torch.cuda.get_device_name(0) if device.type == "cuda" else str(device)
    print(f"[STAGE5 GPU] track={track} | device={device} ({dev_name}) | N={len(records)} | seeds={len(seeds)} | epochs={epochs}")

    # Pre-build VRAM-resident tensors ONCE for the entire dataset (Stage 4 Pitfall #2 lesson!)
    N = len(records)
    tab_np = np.asarray([r["seq_mod_vec"] for r in records], dtype=np.float32)
    dose_np = np.asarray([[r["log_dose"], r["log_dose"] ** 2] for r in records], dtype=np.float32)
    y_np = np.asarray([r["y"] / 100.0 for r in records], dtype=np.float32)

    X_graph_np = np.zeros((N, MAX_NODES, NODE_FEAT_DIM), dtype=np.float32)
    mask_np = np.zeros((N, MAX_NODES), dtype=np.float32)
    adj_np = np.zeros((N, NUM_RELATIONS, MAX_NODES, MAX_NODES), dtype=np.float32)

    for i, r in enumerate(records):
        Xg, mg, edges = build_duplex_graph_arrays(r["as_chem"], r["ss_chem"])
        X_graph_np[i] = Xg
        mask_np[i] = mg
        for rel, u, v in edges:
            adj_np[i, rel, u, v] = 1.0
        deg = adj_np[i].sum(axis=-1, keepdims=True)
        adj_np[i] = np.where(deg > 0, adj_np[i] / np.maximum(deg, 1.0), 0.0)

    X_graph_t = torch.from_numpy(X_graph_np).to(device)
    mask_t = torch.from_numpy(mask_np).to(device)
    adj_t = torch.from_numpy(adj_np).to(device)
    tab_t_raw = torch.from_numpy(tab_np).to(device)
    dose_t_raw = torch.from_numpy(dose_np).to(device)
    y_t = torch.from_numpy(y_np).to(device)

    class MLPSeqMod(nn.Module):
        def __init__(self, in_dim: int, hidden: int = 128):
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(in_dim, hidden),
                nn.LayerNorm(hidden),
                nn.GELU(),
                nn.Dropout(0.15),
                nn.Linear(hidden, hidden // 2),
                nn.LayerNorm(hidden // 2),
                nn.GELU(),
                nn.Dropout(0.10),
                nn.Linear(hidden // 2, 1),
            )

        def forward(self, tab, xg, adj, mask, dose):
            return self.net(tab).squeeze(-1)

    class Pos1DSeqMod(nn.Module):
        """Feature-matched structure-free control eating IDENTICAL [50, 22] per-position input + FiLM dose,
        with ZERO graph edges (3-layer per-strand 1D-CNN + attention/mean dual readout)."""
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
                nn.Linear(hidden * 2 + 2, hidden),
                nn.LayerNorm(hidden),
                nn.GELU(),
                nn.Dropout(0.15),
                nn.Linear(hidden, 1),
            )

        def forward(self, tab, xg, adj, mask, dose):
            h = self.in_proj(xg) * mask.unsqueeze(-1)
            # Process antisense [0:25] and sense [25:50] independently with 1D conv (no cross-strand edges)
            for conv, ln in zip((self.conv1, self.conv2, self.conv3), self.norms):
                h_as = conv(h[:, :MAX_STRAND_LEN, :].transpose(1, 2)).transpose(1, 2)
                h_ss = conv(h[:, MAX_STRAND_LEN:, :].transpose(1, 2)).transpose(1, 2)
                msg = torch.cat([h_as, h_ss], dim=1)
                h = F.gelu(ln(h + F.dropout(msg, p=0.10, training=self.training))) * mask.unsqueeze(-1)

            logits = self.attn_gate(h).squeeze(-1).masked_fill(mask < 0.5, -1e9)
            alpha = torch.softmax(logits, dim=-1).unsqueeze(-1)
            g_attn = (h * alpha).sum(dim=1)
            g_mean = (h * mask.unsqueeze(-1)).sum(dim=1) / mask.sum(dim=1, keepdim=True).clamp(min=1.0)
            gamma, beta = self.film(dose).chunk(2, dim=-1)
            g_attn = g_attn * (1.0 + 0.2 * torch.tanh(gamma)) + 0.2 * beta
            return self.head(torch.cat([g_attn, g_mean, dose], dim=-1)).squeeze(-1)

    class RelationalModGNN(nn.Module):
        """Pure batched PyTorch Multi-Relational Duplex GNN with FiLM dose conditioning."""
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
                nn.Linear(hidden * 2 + 2, hidden),
                nn.LayerNorm(hidden),
                nn.GELU(),
                nn.Dropout(0.15),
                nn.Linear(hidden, 1),
            )

        def forward(self, tab, xg, adj, mask, dose):
            adj_use = adj
            if self.zero_mods:
                xg = xg.clone()
                xg[:, :, MOD_FEAT_SLICE] = 0.0
                adj_use = adj_use.clone()
                adj_use[:, 0] = torch.clamp(adj_use[:, 0] + adj_use[:, 1], max=1.0)
                adj_use[:, 1] = 0.0
            if self.zero_cross_edges:
                adj_use = adj_use.clone()
                adj_use[:, 2] = 0.0
                adj_use[:, 3] = 0.0

            h = self.in_proj(xg) * mask.unsqueeze(-1)
            for l_idx in range(len(self.self_lin)):
                msg = self.self_lin[l_idx](h)
                for r_idx in range(NUM_RELATIONS):
                    nbr = torch.bmm(adj_use[:, r_idx], h)
                    msg = msg + self.rel_lin[l_idx][r_idx](nbr)
                h = F.gelu(self.norms[l_idx](h + F.dropout(msg, p=0.10, training=self.training)))
                h = h * mask.unsqueeze(-1)

            logits = self.attn_gate(h).squeeze(-1).masked_fill(mask < 0.5, -1e9)
            alpha = torch.softmax(logits, dim=-1).unsqueeze(-1)
            g_attn = (h * alpha).sum(dim=1)
            g_mean = (h * mask.unsqueeze(-1)).sum(dim=1) / mask.sum(dim=1, keepdim=True).clamp(min=1.0)
            gamma, beta = self.film(dose).chunk(2, dim=-1)
            g_attn = g_attn * (1.0 + 0.2 * torch.tanh(gamma)) + 0.2 * beta
            feat = torch.cat([g_attn, g_mean, dose], dim=-1)
            return self.head(feat).squeeze(-1)

    model_specs = [
        ("B3_MLP_SeqMod", lambda: MLPSeqMod(tab_np.shape[1], hidden=128)),
        ("B4_Pos1D_SeqMod", lambda: Pos1DSeqMod(NODE_FEAT_DIM, hidden=64)),
        ("M2_ModGNN_NoMod", lambda: RelationalModGNN(NODE_FEAT_DIM, hidden=64, layers=3, zero_mods=True)),
        ("M3_ModGNN_NoCrossEdge", lambda: RelationalModGNN(NODE_FEAT_DIM, hidden=64, layers=3, zero_cross_edges=True)),
        ("M1_ModGNN_Full", lambda: RelationalModGNN(NODE_FEAT_DIM, hidden=64, layers=3, zero_mods=False)),
    ]

    track_dir = run_dir / track
    track_dir.mkdir(parents=True, exist_ok=True)
    total_jobs = len(model_specs) * len(folds) * len(seeds)
    done_jobs = 0
    t_start = time.time()
    ran_times = []

    preds_store = {m: {s: {} for s in seeds} for m, _ in model_specs}
    gaps_store = {m: [] for m, _ in model_specs}

    for mname, ctor in model_specs:
        for f, tr_idx, te_idx in folds:
            tr_idx_t = torch.tensor(tr_idx, dtype=torch.long, device=device)
            tab_mu = tab_t_raw[tr_idx_t].mean(dim=0, keepdim=True)
            tab_sd = tab_t_raw[tr_idx_t].std(dim=0, keepdim=True).clamp(min=1e-5)
            dose_mu = dose_t_raw[tr_idx_t].mean(dim=0, keepdim=True)
            dose_sd = dose_t_raw[tr_idx_t].std(dim=0, keepdim=True).clamp(min=1e-5)
            tab_t = (tab_t_raw - tab_mu) / tab_sd
            dose_t = (dose_t_raw - dose_mu) / dose_sd

            # Group within-train validation by 15-mer cluster (zero exact & zero >=15-nt leak!)
            tr_by_cl = collections.defaultdict(list)
            for idx in tr_idx:
                tr_by_cl[records[idx]["kmer15_cluster"]].append(idx)
            tr_cl_keys = sorted(tr_by_cl.keys())

            for seed in seeds:
                job_dir = track_dir / mname / f"fold_{f}" / f"seed_{seed}"
                done_flag = job_dir / "preds.json"
                done_jobs += 1
                bar_n = int(20 * done_jobs / total_jobs)
                bar = "#" * bar_n + "-" * (20 - bar_n)

                if done_flag.exists():
                    saved = json.loads(done_flag.read_text(encoding="utf-8"))
                    for k_s, v_p in saved["preds"].items():
                        preds_store[mname][seed][int(k_s)] = float(v_p)
                    gaps_store[mname].append(float(saved["early_stop_gap_pp"]))
                    print(f"[{bar}] {done_jobs:3d}/{total_jobs} SKIP {mname:21s} fold={f} seed={seed} mae={saved['ho_mae_pp']:.2f}", flush=True)
                    continue

                t0 = time.time()
                rng = random.Random(seed * 1009 + f * 37)
                shuf = tr_cl_keys[:]
                rng.shuffle(shuf)
                n_val_cl = max(1, int(round(0.15 * len(shuf))))
                val_cls = set(shuf[:n_val_cl])
                in_val = [i for c_k in val_cls for i in tr_by_cl[c_k]]
                in_tr = [i for c_k in shuf[n_val_cl:] for i in tr_by_cl[c_k]]
                assert len({records[i]["kmer15_cluster"] for i in in_tr} & {records[i]["kmer15_cluster"] for i in in_val}) == 0

                torch.manual_seed(seed)
                np.random.seed(seed)
                if device.type == "cuda":
                    torch.cuda.manual_seed_all(seed)

                model = ctor().to(device)
                opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-3)
                sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))

                in_tr_t = torch.tensor(in_tr, dtype=torch.long, device=device)
                in_val_t = torch.tensor(in_val, dtype=torch.long, device=device)
                te_t = torch.tensor(te_idx, dtype=torch.long, device=device)

                best_val_mae = 1e9
                best_ho_preds = None
                best_ho_mae = 1e9
                oracle_ho_mae = 1e9
                best_ep = 1
                ep_rows = []

                for ep in range(1, epochs + 1):
                    model.train()
                    perm = in_tr_t[torch.randperm(len(in_tr_t), device=device)]
                    for start in range(0, len(perm), batch_size):
                        b = perm[start:start + batch_size]
                        opt.zero_grad(set_to_none=True)
                        pred = model(tab_t[b], X_graph_t[b], adj_t[b], mask_t[b], dose_t[b])
                        loss = F.smooth_l1_loss(pred, y_t[b], beta=0.08)
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                        opt.step()
                    sched.step()

                    model.eval()
                    with torch.no_grad():
                        vp = model(tab_t[in_val_t], X_graph_t[in_val_t], adj_t[in_val_t], mask_t[in_val_t], dose_t[in_val_t])
                        v_mae = float((vp - y_t[in_val_t]).abs().mean().item() * 100.0)
                        tp = model(tab_t[te_t], X_graph_t[te_t], adj_t[te_t], mask_t[te_t], dose_t[te_t])
                        ho_mae = float((tp - y_t[te_t]).abs().mean().item() * 100.0)
                        if ho_mae < oracle_ho_mae:
                            oracle_ho_mae = ho_mae
                        if v_mae < best_val_mae:
                            best_val_mae = v_mae
                            best_ho_mae = ho_mae
                            best_ep = ep
                            best_ho_preds = (tp.detach().cpu().numpy() * 100.0).tolist()
                        ep_rows.append((ep, round(v_mae, 3), round(ho_mae, 3)))

                gap = max(0.0, best_ho_mae - oracle_ho_mae)
                job_dir.mkdir(parents=True, exist_ok=True)
                pred_map = {str(idx): round(float(pv), 4) for idx, pv in zip(te_idx, best_ho_preds)}
                done_flag.write_text(json.dumps({
                    "track": track, "model": mname, "fold": f, "seed": seed,
                    "best_ep": best_ep, "val_mae_pp": round(best_val_mae, 3),
                    "ho_mae_pp": round(best_ho_mae, 3), "oracle_ho_mae_pp": round(oracle_ho_mae, 3),
                    "early_stop_gap_pp": round(gap, 3),
                    "preds": pred_map,
                }), encoding="utf-8")
                with (job_dir / "epoch_diagnostics.csv").open("w", newline="", encoding="utf-8") as ef:
                    w = csv.writer(ef)
                    w.writerow(["epoch", "val_mae_pp", "holdout_mae_pp"])
                    w.writerows(ep_rows)

                for idx, pv in zip(te_idx, best_ho_preds):
                    preds_store[mname][seed][idx] = float(pv)
                gaps_store[mname].append(gap)

                dt = time.time() - t0
                ran_times.append(dt)
                rem = (total_jobs - done_jobs) * (sum(ran_times[-12:]) / len(ran_times[-12:])) / 60.0
                print(
                    f"[{bar}] {done_jobs:3d}/{total_jobs} (ETA {rem:4.1f}m) "
                    f"{mname:21s} fold={f} seed={seed} ep={best_ep:02d} ho_mae={best_ho_mae:5.2f} gap=+{gap:4.2f} ({dt:.1f}s)",
                    flush=True,
                )

    # Summarize neural models + strict two-level (kmer15_cluster x seeds) paired & unpaired 95% CIs
    all_idx = sorted(preds_store["M1_ModGNN_Full"][seeds[0]].keys())
    y_all = [records[i]["y"] for i in all_idx]
    cl_all = [records[i]["kmer15_cluster"] for i in all_idx]
    err_b2_ref = [[abs(baseline_preds["B2_DoseSeqMod_Ridge"][i] - records[i]["y"]) for i in all_idx] for _ in seeds]

    err_by_model = {}
    neural_summary = []
    for mname, _ in model_specs:
        seed_maes, seed_medaes, seed_rmses, seed_rhos, seed_fold_rhos, seed_errs = [], [], [], [], [], []
        for s in seeds:
            ps = [preds_store[mname][s][i] for i in all_idx]
            errs = [abs(p - y) for p, y in zip(ps, y_all)]
            seed_errs.append(errs)
            seed_maes.append(sum(errs) / len(errs))
            seed_medaes.append(statistics.median(errs))
            seed_rmses.append(math.sqrt(sum((p - y) ** 2 for p, y in zip(ps, y_all)) / len(y_all)))
            seed_rhos.append(spearman(y_all, ps))
            fr = [spearman([records[i]["y"] for i in te_i], [preds_store[mname][s][i] for i in te_i]) for _, _, te_i in folds]
            seed_fold_rhos.append(statistics.mean(fr))
        err_by_model[mname] = seed_errs
        d_b2, lo_b2, hi_b2 = two_level_bootstrap_delta_ci(seed_errs, err_b2_ref, cl_all, B=3000, paired=True)
        neural_summary.append({
            "track": track,
            "model": mname,
            "n_seeds": len(seeds),
            "n_eval": len(y_all),
            "mae_pp": round(statistics.mean(seed_maes), 3),
            "medae_pp": round(statistics.mean(seed_medaes), 3),
            "sd_mae_pp": round(statistics.stdev(seed_maes), 3) if len(seed_maes) > 1 else 0.0,
            "rmse_pp": round(statistics.mean(seed_rmses), 3),
            "spearman_rho": round(statistics.mean(seed_rhos), 4),
            "fold_mean_rho": round(statistics.mean(seed_fold_rhos), 4),
            "early_stop_gap_pp": round(statistics.mean(gaps_store[mname]), 3),
            "delta_vs_B2_paired_ci": f"{d_b2:+.2f} [{lo_b2:+.2f}, {hi_b2:+.2f}]",
        })

    # Pre-registered fair ablation head-to-head comparisons (paired & unpaired two-level 95% CIs)
    comparisons = [
        ("M1_ModGNN_Full", "B4_Pos1D_SeqMod", "Pure graph topology vs identical [50,22] 1D-CNN (ModGNN vs Pos1D)"),
        ("M1_ModGNN_Full", "M3_ModGNN_NoCrossEdge", "Pure cross-strand basepair/mismatch edge value (Full vs NoCrossEdge)"),
        ("M1_ModGNN_Full", "M2_ModGNN_NoMod", "Chemical-modification encoding value inside GNN (Full vs NoMod)"),
        ("B4_Pos1D_SeqMod", "B3_MLP_SeqMod", "Per-position [50,22] encoding vs 72-dim summary (Pos1D vs Summary MLP)"),
        ("M1_ModGNN_Full", "B2_DoseSeqMod_Ridge", "ModGNN vs linear modification baseline (ModGNN vs Ridge)"),
        ("B4_Pos1D_SeqMod", "B2_DoseSeqMod_Ridge", "Per-position 1D-CNN vs linear baseline (Pos1D vs Ridge)"),
    ]
    ci_rows = []
    for ma, mb, desc in comparisons:
        ea = err_by_model[ma]
        eb = err_b2_ref if mb == "B2_DoseSeqMod_Ridge" else err_by_model[mb]
        dp, lp, hp = two_level_bootstrap_delta_ci(ea, eb, cl_all, B=3000, paired=True)
        du, lu, hu = two_level_bootstrap_delta_ci(ea, eb, cl_all, B=3000, paired=False)
        verdict = (
            "SIGNIFICANT_WIN (A beats B on BOTH paired & unpaired CIs)"
            if (hp < 0 and hu < 0)
            else ("SIGNIFICANT_LOSS (A worse than B)" if (lp > 0 and lu > 0) else "NULL / NO_SIGNIFICANT_DIFFERENCE")
        )
        ci_rows.append({
            "track": track,
            "model_A": ma,
            "model_B": mb,
            "comparison": desc,
            "delta_pp": dp,
            "paired_ci_95": f"[{lp:+.2f}, {hp:+.2f}]",
            "unpaired_ci_95": f"[{lu:+.2f}, {hu:+.2f}]",
            "verdict": verdict,
        })
    print(f"[STAGE5 DONE] track={track} in {(time.time()-t_start)/60:.1f} min")
    return neural_summary, ci_rows


# ---------------------------------------------------------------------------
# Synthetic Self-Test (AGENTS.md compliant)
# ---------------------------------------------------------------------------

def run_synthetic_self_test():
    """Verify full parsing, S5_mod contract, 0-leak folding, Ridge, and optional PyTorch ModGNN on synthetic data."""
    print("=== Stage 5 Synthetic Self-Test ===")
    rng = random.Random(42)
    bases = "AUCG"
    mods_templates = [
        ("2'-O-Methyl", "2'-O-Methyl-3'-Phosphorothioate"),
        ("2'-Fluoro", "2'-Fluoro-3'-Phosphorothioate"),
        ("2'-Deoxy", "2'-Deoxy-3'-Phosphorothioate"),
    ]
    bname = {"A": "adenosine", "U": "uridine", "C": "cytidine", "G": "guanosine"}
    comp = {"A": "U", "U": "A", "C": "G", "G": "C"}

    syn_rows = []
    for p_i in range(1, 7):
        pid = f"WO202600000{p_i}A1"
        for s_i in range(25):
            aseq = "".join(rng.choice(bases) for _ in range(21))
            sseq = "".join(comp[b] for b in reversed(aseq[:19])) + "UU"
            t_idx = (p_i + s_i) % len(mods_templates)
            m_reg, m_ps = mods_templates[t_idx]
            mt_as = " || ".join(
                f"{k+1}*{m_ps if k < 2 else m_reg} {bname[b]}" for k, b in enumerate(aseq)
            )
            mt_ss = " || ".join(
                f"{k+1}*{m_ps if k < 2 else m_reg} {bname[b]}" for k, b in enumerate(sseq)
            )
            dose = rng.choice(["0.1nM", "1nM", "10nM"])
            y = min(99.0, max(1.0, 50.0 + 15.0 * (dose == "10nM") + 12.0 * (t_idx == 1) + rng.gauss(0, 5)))
            syn_rows.append({
                "ID": f"SYN-{p_i}-{s_i}",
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

    records, audit = build_clean_s5_mod_dataset(syn_rows)
    assert audit["giant_comp_rows"] == len(syn_rows) == 150
    folds = make_zero_leak_folds(records, "s5_leave_family", k_folds=3)
    b_sum, b_preds = run_linear_baselines(records, folds, "s5_leave_family")
    print(f"  [OK] Synthetic S5_mod audit: {audit['giant_comp_rows']} rows, {audit['source_families']} families, 0 leaks")
    for row in b_sum:
        print(f"  [OK] {row['model']:20s} MAE={row['mae_pp']:.2f} rho={row['spearman_rho']:+.3f}")

    try:
        import torch  # noqa: F401
        with tempfile.TemporaryDirectory() as td:
            n_sum, ci_rows = run_torch_neural_arena(
                records, folds, "s5_leave_family", seeds=[101, 103],
                epochs=2, batch_size=32, device_arg="auto",
                run_dir=Path(td), baseline_preds=b_preds,
            )
            for row in n_sum:
                print(f"  [OK] Torch {row['model']:21s} MAE={row['mae_pp']:.2f}")
            assert len(ci_rows) == 6
    except ImportError:
        print("  [NOTE] PyTorch not installed in this Python; pure-Python S5_mod + 15-mer + Ridge verified OK.")
    print("=== Stage 5 Synthetic Self-Test PASSED ===")


def main():
    repo_root = Path(__file__).resolve().parents[3]
    default_out = Path(__file__).resolve().parent / "tables"
    default_runs = Path(__file__).resolve().parent / "gpu_runs_s5"

    ap = argparse.ArgumentParser(description="Stage 5: Modification-Aware GNN Benchmark on CMsiRNAdb S5_mod")
    ap.add_argument("--self-test", action="store_true", help="Run synthetic self-test and exit")
    ap.add_argument("--cache-dir", type=str, default=str(repo_root / ".cache" / "cmsirnadb"))
    ap.add_argument("--out-dir", type=str, default=str(default_out))
    ap.add_argument("--run-dir", type=str, default=str(default_runs))
    ap.add_argument("--tracks", nargs="+", default=["s5_leave_family", "s5_within_family_target"])
    ap.add_argument("--seeds", type=int, nargs="+", default=FRESH_PRIME_SEEDS)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--device", type=str, default="auto")
    ap.add_argument("--baselines-only", action="store_true", help="Run only pure-Python S5_mod audit & linear baselines")
    args = ap.parse_args()

    if args.self_test:
        run_synthetic_self_test()
        return

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_rows = load_cmsirnadb_merged(Path(args.cache_dir))
    records, audit = build_clean_s5_mod_dataset(raw_rows)

    print("=== Stage 5 Clean S5_mod Corpus Audit ===")
    for k, v in audit.items():
        print(f"  {k:34s}: {v}")
    (out_dir / "stage5_s5_mod_corpus_audit.json").write_text(
        json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    all_summary = []
    all_cis = []
    for track in args.tracks:
        folds = make_zero_leak_folds(records, track, k_folds=5)
        b_sum, b_preds = run_linear_baselines(records, folds, track)
        all_summary.extend(b_sum)
        print(f"\n--- Track: {track} (5-fold, 0 exact & 0 >=15-nt leak) ---")
        for r in b_sum:
            print(
                f"  {r['model']:22s} | MAE={r['mae_pp']:6.2f} | MedAE={r['medae_pp']:6.2f} | "
                f"RMSE={r['rmse_pp']:6.2f} | pooled_ρ={r['spearman_rho']:+.4f} | fold_ρ={r['fold_mean_rho']:+.4f} | vs B2: {r['delta_vs_B2_paired_ci']}"
            )

        if not args.baselines_only:
            n_sum, ci_rows = run_torch_neural_arena(
                records, folds, track, args.seeds, args.epochs, args.batch_size,
                args.device, Path(args.run_dir), b_preds,
            )
            all_summary.extend(n_sum)
            all_cis.extend(ci_rows)

    sum_csv = out_dir / "stage5_modgnn_benchmark_summary.csv"
    with sum_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(all_summary[0].keys()))
        w.writeheader()
        w.writerows(all_summary)
    print(f"\n[SAVED] {sum_csv}")

    if all_cis:
        ci_csv = out_dir / "stage5_modgnn_head2head_two_level_ci.csv"
        with ci_csv.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(all_cis[0].keys()))
            w.writeheader()
            w.writerows(all_cis)
        print(f"[SAVED] {ci_csv}")
        print("\n=== Stage 5 Pre-Registered Head-to-Head Verdict ===")
        for r in all_cis:
            print(f"  {r['track']:23s} | {r['model_A']:15s} vs {r['model_B']:19s} | Δ={r['delta_pp']:+.2f} | Paired={r['paired_ci_95']} | Unpaired={r['unpaired_ci_95']} -> {r['verdict']}")


if __name__ == "__main__":
    main()
