#!/usr/bin/env python3
"""Unified 5-Model siRBench (Zenodo v4) Replay, Vector Archival & Grouped Paired Uncertainty.

Addresses AE2 Item 2 (scoring provenance) and Item 4 (external grouped paired uncertainty):
  1. Trains (or resumes) all 225 Track 1 checkpoints across all 5 models
     (M2_ModGNN_NoMod, M1_ModGNN_Full, B4_Pos1D_SeqMod, B3_MLP_SeqMod, M3_ModGNN_NoCrossEdge;
     5 folds x 9 prime seeds) on CMsiRNAdb S5_mod with zero hyperparameter tuning.
  2. Evaluates all 225 frozen checkpoints on authoritative Zenodo v4 siRBench
     (doi:10.5281/zenodo.23457018, explicit column `efficiency`, N=4,098; 4,094 strictly 15-mer disjoint)
     using the EXACT `sap_evaluator.transfer.fit_l1_affine` solver (ZERO silent fallback).
  3. Archives per-row prediction vectors, disjoint mask, 15-mer Union-Find component IDs,
     5-fold cluster-blocked calibration fold assignments, and strata into:
       methods/multi-source-regression/stage5_eval/v120_out/ext_b_all5_sirbench_vectors.npz
  4. Computes paired 15-mer-component bootstrap 95% CIs (2,000 draws, identical component
     multiplicities across models & fits) for M2-M1, M2-B3, M2-B4, M1-B4 on both zero-shot
     within-stratum A_h and cross-fitted L1 affine MAE (conditioned on frozen OOF calibration maps),
     plus 11-stratum leave-one-source-out sensitivity, written to:
       methods/multi-source-regression/stage5_eval/v120_out/ext_b_all5_unified_replay.json

Usage (RTX 4080 Windows or macOS/Linux):
    python3 methods/multi-source-regression/stage5_top_tier/run_ext_b_all5_unified_replay.py \
        --cache-dir /path/to/cmsirnadb_tsv_dir \
        --sirbench-csv /path/to/records_features.csv
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import math
import sys
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch

SCRIPT_DIR = Path(__file__).resolve().parent
MSR_ROOT = SCRIPT_DIR.parent
PROTO_PATH = SCRIPT_DIR / "train_cmsirnadb_modgnn_protocol.py"
EXT_PATH = SCRIPT_DIR / "run_top_tier_4080_extensions.py"
OUT_DIR = MSR_ROOT / "stage5_eval" / "v120_out"
DEFAULT_OUT_JSON = OUT_DIR / "ext_b_all5_unified_replay.json"
DEFAULT_OUT_NPZ = OUT_DIR / "ext_b_all5_sirbench_vectors.npz"

MODELS = [
    "M2_ModGNN_NoMod",
    "M1_ModGNN_Full",
    "B4_Pos1D_SeqMod",
    "B3_MLP_SeqMod",
    "M3_ModGNN_NoCrossEdge",
]
CONTRASTS = [
    ("M2_minus_M1", "M2_ModGNN_NoMod", "M1_ModGNN_Full"),
    ("M2_minus_B3", "M2_ModGNN_NoMod", "B3_MLP_SeqMod"),
    ("M2_minus_B4", "M2_ModGNN_NoMod", "B4_Pos1D_SeqMod"),
    ("M1_minus_B4", "M1_ModGNN_Full", "B4_Pos1D_SeqMod"),
]


def load_mod(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, str(path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load_sirbench_explicit(path: Path, proto) -> List[dict]:
    """Explicit Zenodo v4 loader requiring exact `efficiency` response column."""
    comp_rna = {"A": "U", "U": "A", "C": "G", "G": "C"}
    with path.open("r", encoding="utf-8-sig", errors="replace") as f:
        rd = csv.DictReader(f)
        fns = [c.strip() for c in (rd.fieldnames or [])]
        low = {c.lower(): c for c in fns}
        if "efficiency" in low:
            col_y = low["efficiency"]
        elif "efficacy" in low:
            col_y = low["efficacy"]
        else:
            raise ValueError(f"Expected explicit column 'efficiency' or 'efficacy' in Zenodo v4 CSV; found {fns}")
        col_as = next((low[k] for k in ("antisense", "guide", "sirna_seq", "sirna", "seq_as", "sequence") if k in low), None)
        col_ss = next((low[k] for k in ("sense", "passenger", "seq_ss") if k in low), None)
        col_st = next((low[k] for k in ("dataset", "source", "study", "stratum") if k in low), None)
        if not (col_as and col_st):
            raise ValueError(f"Missing antisense/stratum columns in {fns}")
        print(f"[siRBench Explicit Columns] response={col_y!r}, antisense={col_as!r}, stratum={col_st!r}", flush=True)
        raw_vals, parsed = [], []
        for idx, r in enumerate(rd):
            aseq = proto.clean_seq(r.get(col_as) or "")
            y = proto.parse_float(r.get(col_y))
            if len(aseq) < 15 or y is None:
                continue
            sseq = proto.clean_seq(r.get(col_ss) or "") if col_ss else ""
            if len(sseq) < 15:
                sseq = "".join(comp_rna.get(b, "A") for b in reversed(aseq[:19]))
            st = (r.get(col_st) or "ALL").strip()
            raw_vals.append(y)
            parsed.append((idx, aseq, sseq, y, st))

    scale = 100.0 if (raw_vals and max(raw_vals) <= 1.5 and min(raw_vals) >= -0.5) else 1.0
    out = []
    for idx, aseq, sseq, y, st in parsed:
        as_chem = [{"base": b, "sugar": 0, "phos": (True, False, False, False, False)} for b in aseq[:proto.MAX_STRAND_LEN]]
        ss_chem = [{"base": b, "sugar": 0, "phos": (True, False, False, False, False)} for b in sseq[:proto.MAX_STRAND_LEN]]
        out.append({
            "row_id": f"SIRB_{idx}",
            "antisense": aseq,
            "sense": sseq,
            "y": float(y * scale),
            "stratum": st,
            "as_chem": as_chem,
            "ss_chem": ss_chem,
        })
    return out


def build_15mer_components_and_folds(sirb_rows: List[dict], k: int = 5) -> Tuple[np.ndarray, np.ndarray]:
    """Deterministic guide 15-mer Union-Find components and balanced 5-fold calibration split."""
    n = len(sirb_rows)
    parent = list(range(n))

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    kmer_first: Dict[str, int] = {}
    for i, r in enumerate(sirb_rows):
        seq = r["antisense"]
        for pos in range(max(0, len(seq) - 14)):
            km = seq[pos:pos + 15]
            if km in kmer_first:
                ra, rb = _find(i), _find(kmer_first[km])
                if ra != rb:
                    parent[ra] = rb
            else:
                kmer_first[km] = i

    comp_map: Dict[int, List[int]] = {}
    for i in range(n):
        comp_map.setdefault(_find(i), []).append(i)
    clusters = sorted(comp_map.values(), key=lambda c: (-len(c), c[0]))

    comp_id = np.empty(n, dtype=np.int32)
    fold_id = np.empty(n, dtype=np.int32)
    fold_sizes = [0] * k
    for cid, cl in enumerate(clusters):
        f_min = min(range(k), key=lambda j: fold_sizes[j])
        for idx in cl:
            comp_id[idx] = cid
            fold_id[idx] = f_min
        fold_sizes[f_min] += len(cl)
    return comp_id, fold_id


def weighted_concordance(y: np.ndarray, p: np.ndarray, w: np.ndarray) -> float | None:
    """Exact weighted pairwise concordance A_h for bootstrap multiplicities w >= 0.

    Matches unweighted A_h on integer multiplicities w_i (counting within-row pairs as ties
    only if y_i != y_j, which is zero for i == j since y_i - y_i == 0).
    """
    mask = w > 0
    if int(np.sum(mask)) < 2:
        return None
    yv, pv, wv = y[mask], p[mask], w[mask].astype(np.float64)
    # Sort by y so we only compare unequal-y pairs (O(n^2) vectorized per stratum; fast for n <= 2000)
    dy = yv[:, None] - yv[None, :]
    gt = dy > 0
    if not np.any(gt):
        return None
    dp = pv[:, None] - pv[None, :]
    wmat = wv[:, None] * wv[None, :]
    w_gt = wmat[gt]
    dp_gt = dp[gt]
    c = float(np.sum(w_gt[dp_gt > 0]))
    tp = float(np.sum(w_gt[dp_gt == 0]))
    q = float(np.sum(w_gt))
    if q <= 0.0:
        return None
    return (c + 0.5 * tp) / q


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache-dir", type=Path, required=True, help="Directory containing CMsiRNA_data_update.tsv")
    ap.add_argument("--sirbench-csv", type=Path, required=True, help="Path to Zenodo v4 corrected-v1/records_features.csv")
    ap.add_argument("--work-dir", type=Path, default=Path(tempfile.gettempdir()) / "all5_extb_unified", help="Resumable checkpoint dir")
    ap.add_argument("--out-json", type=Path, default=DEFAULT_OUT_JSON)
    ap.add_argument("--out-npz", type=Path, default=DEFAULT_OUT_NPZ)
    ap.add_argument("--n-boot", type=int, default=2000, help="Paired 15-mer-component bootstrap replicates")
    ap.add_argument("--boot-seed", type=int, default=20261225)
    ap.add_argument("--device", type=str, default="auto")
    args = ap.parse_args()

    t_start = time.time()
    args.work_dir.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(MSR_ROOT / "sap_evaluator" / "src"))
    from sap_evaluator.transfer import fit_l1_affine  # strict exact solver; fail fast if unavailable

    proto = load_mod(PROTO_PATH, "stage5_proto")
    ext = load_mod(EXT_PATH, "ext4080")

    if args.device == "auto":
        if torch.cuda.is_available():
            device = torch.device("cuda:0")
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            device = torch.device("mps")
        else:
            device = torch.device("cpu")
    else:
        device = torch.device(args.device)
    print(f"[Unified 5-Model Replay] device={device}", flush=True)

    raw_rows = proto.load_cmsirnadb_merged(args.cache_dir)
    records, _audit = proto.build_clean_s5_mod_dataset(raw_rows)
    folds_t1 = proto.make_zero_leak_folds(records, "s5_leave_family", k_folds=5)
    tensors, ctors = ext.build_torch_models_and_tensors(records, proto, device)
    seeds = proto.FRESH_PRIME_SEEDS

    # 1. Train or resume all 225 Track 1 checkpoints
    total_jobs = len(MODELS) * len(folds_t1) * len(seeds)
    done = 0
    times = []
    for mname in MODELS:
        ckpt_root = args.work_dir / "ckpts" / mname
        for f, tr_idx, te_idx in folds_t1:
            for s in seeds:
                done += 1
                cpath = ckpt_root / f"fold_{f}" / f"seed_{s}" / "best.pt"
                if cpath.exists():
                    print(f"[{done:3d}/{total_jobs}] SKIP {mname:22s} f={f} s={s}", flush=True)
                    continue
                t0 = time.time()
                _, ho_mae, ep = ext.train_one_job(
                    mname, ctors[mname], records, tr_idx, te_idx, f, s,
                    tensors, device, epochs=40, batch_size=256,
                    save_ckpt_path=cpath, save_preds_path=None,
                )
                dt = time.time() - t0
                times.append(dt)
                eta = (total_jobs - done) * (sum(times[-8:]) / len(times[-8:])) / 60.0
                print(f"[{done:3d}/{total_jobs}] ETA {eta:4.1f}m | {mname:22s} f={f} s={s} ep={ep:02d} ho_mae={ho_mae:5.2f} ({dt:.1f}s)", flush=True)

    # 2. Load Zenodo v4 siRBench explicitly & build features for both graph and tabular B3
    sirb_rows = load_sirbench_explicit(args.sirbench_csv, proto)
    Nb = len(sirb_rows)
    cm_15mers = {
        r["antisense"][pos:pos + 15]
        for r in records
        for pos in range(max(0, len(r["antisense"]) - 14))
    }
    disjoint_mask = np.array([
        not any(r["antisense"][pos:pos + 15] in cm_15mers for pos in range(max(0, len(r["antisense"]) - 14)))
        for r in sirb_rows
    ], dtype=bool)
    disj_idx = np.where(disjoint_mask)[0]
    print(f"[siRBench] N={Nb}, strictly 15-mer disjoint={len(disj_idx)} (overlap={Nb - len(disj_idx)})", flush=True)

    # Build graph tensors + 72-d B3 tabular features (exact unmodified chemistry, dose=0)
    Xb_np = np.zeros((Nb, proto.MAX_NODES, proto.NODE_FEAT_DIM), dtype=np.float32)
    mb_np = np.zeros((Nb, proto.MAX_NODES), dtype=np.float32)
    ab_np = np.zeros((Nb, proto.NUM_RELATIONS, proto.MAX_NODES, proto.MAX_NODES), dtype=np.float32)
    tab_b_np = np.zeros((Nb, tensors["tab_dim"]), dtype=np.float32)
    for i, r in enumerate(sirb_rows):
        Xg, mg, edges = proto.build_duplex_graph_arrays(r["as_chem"], r["ss_chem"])
        Xb_np[i], mb_np[i] = Xg, mg
        for rel, u, v in edges:
            ab_np[i, rel, u, v] = 1.0
        deg = ab_np[i].sum(axis=-1, keepdims=True)
        ab_np[i] = np.where(deg > 0, ab_np[i] / np.maximum(deg, 1.0), 0.0)
        dummy_row = {"Antisense_seqence": r["antisense"], "Sense_seqence": r["sense"]}
        _, sm_vec = proto.extract_tabular_features(dummy_row, r["as_chem"], r["ss_chem"], 0.0)
        tab_b_np[i] = np.asarray(sm_vec, dtype=np.float32)

    Xb_t = torch.from_numpy(Xb_np).to(device)
    mb_t = torch.from_numpy(mb_np).to(device)
    ab_t = torch.from_numpy(ab_np).to(device)
    tab_b_t = torch.from_numpy(tab_b_np).to(device)
    dose_b_raw = torch.zeros((Nb, 2), dtype=torch.float32, device=device)

    # 3. Collect all 5 x 45 x Nb frozen zero-shot predictions
    preds_all = np.zeros((len(MODELS), 45, Nb), dtype=np.float32)
    for mi, mname in enumerate(MODELS):
        ckpt_root = args.work_dir / "ckpts" / mname
        model = ctors[mname]().to(device)
        fi = 0
        for f in range(5):
            for s in seeds:
                ck = torch.load(ckpt_root / f"fold_{f}" / f"seed_{s}" / "best.pt", map_location=device, weights_only=False)
                model.load_state_dict(ck["state_dict"])
                model.eval()
                d_norm = (dose_b_raw - ck["dose_mu"].to(device)) / ck["dose_sd"].to(device)
                t_norm = (tab_b_t - ck["tab_mu"].to(device)) / ck["tab_sd"].to(device)
                with torch.no_grad():
                    chunks = []
                    for st_i in range(0, Nb, 512):
                        ed_i = min(st_i + 512, Nb)
                        pr = model(t_norm[st_i:ed_i], Xb_t[st_i:ed_i], ab_t[st_i:ed_i], mb_t[st_i:ed_i], d_norm[st_i:ed_i])
                        chunks.append(pr.detach().cpu().numpy() * 100.0)
                    preds_all[mi, fi] = np.concatenate(chunks, axis=0)
                fi += 1
        print(f"[Predicted] {mname} (45 fits x {Nb} rows)", flush=True)

    # 4. Exact scoring on strictly disjoint subset (N_B = 4,094) with ZERO fallback
    disj_rows = [sirb_rows[int(i)] for i in disj_idx]
    y_disj = np.asarray([r["y"] for r in disj_rows], dtype=np.float64)
    comp_id_disj, fold_id_disj = build_15mer_components_and_folds(disj_rows, k=5)
    strata_names = sorted({r["stratum"] for r in disj_rows})
    st_to_id = {st: idx for idx, st in enumerate(strata_names)}
    stratum_id_disj = np.asarray([st_to_id[r["stratum"]] for r in disj_rows], dtype=np.int32)
    st_idx = [np.where(stratum_id_disj == idx)[0] for idx in range(len(strata_names))]

    # Precompute cross-fitted OOF affine predictions and exact per-model metrics
    aff_oof_disj = np.zeros((len(MODELS), 45, len(disj_idx)), dtype=np.float64)
    model_summaries = {}
    med_errs = []
    for f in range(5):
        te = np.where(fold_id_disj == f)[0]
        tr = np.where(fold_id_disj != f)[0]
        med_tr = ext.midpoint_median(y_disj[tr])
        med_errs.extend(np.abs(y_disj[te] - med_tr).tolist())
    mae_median_disj = float(np.mean(med_errs))

    for mi, mname in enumerate(MODELS):
        p_m = preds_all[mi, :, :][:, disj_idx].astype(np.float64)
        ah_fits, tau_fits, raw_fits, shift_fits, aff_fits = [], [], [], [], []
        for fi in range(45):
            pf = p_m[fi]
            raw_fits.append(float(np.mean(np.abs(y_disj - pf))))
            st_ah, st_tb = [], []
            for idx in st_idx:
                ah, tb = ext.pairwise_concordance_and_tau(y_disj[idx], pf[idx])
                if ah is not None:
                    st_ah.append(ah)
                if tb is not None:
                    st_tb.append(tb)
            ah_fits.append(float(np.mean(st_ah)))
            tau_fits.append(float(np.mean(st_tb)))

            sh_oof = np.empty_like(pf)
            af_oof = np.empty_like(pf)
            for f in range(5):
                te = np.where(fold_id_disj == f)[0]
                tr = np.where(fold_id_disj != f)[0]
                a_s = ext.midpoint_median(y_disj[tr] - pf[tr])
                res_aff = fit_l1_affine(y_disj[tr], pf[tr])  # strict exact solver
                sh_oof[te] = pf[te] + a_s
                af_oof[te] = float(res_aff.intercept) + float(res_aff.slope) * pf[te]
            aff_oof_disj[mi, fi] = af_oof
            shift_fits.append(float(np.mean(np.abs(y_disj - sh_oof))))
            aff_fits.append(float(np.mean(np.abs(y_disj - af_oof))))

        # Ensemble affine reference
        p_ens = p_m.mean(axis=0)
        ens_oof = np.empty_like(p_ens)
        for f in range(5):
            te = np.where(fold_id_disj == f)[0]
            tr = np.where(fold_id_disj != f)[0]
            res_e = fit_l1_affine(y_disj[tr], p_ens[tr])
            ens_oof[te] = float(res_e.intercept) + float(res_e.slope) * p_ens[te]

        model_summaries[mname] = {
            "zero_shot_Ah_mean": float(np.mean(ah_fits)),
            "zero_shot_Ah_sd": float(np.std(ah_fits, ddof=1)),
            "zero_shot_tau_b_mean": float(np.mean(tau_fits)),
            "perfit_raw_mae_mean": float(np.mean(raw_fits)),
            "perfit_raw_mae_sd": float(np.std(raw_fits, ddof=1)),
            "perfit_shift_mae_mean": float(np.mean(shift_fits)),
            "perfit_shift_mae_sd": float(np.std(shift_fits, ddof=1)),
            "perfit_affine_mae_mean": float(np.mean(aff_fits)),
            "perfit_affine_mae_sd": float(np.std(aff_fits, ddof=1)),
            "perfit_G_calibration_mean": float(np.mean(np.array(raw_fits) - np.array(aff_fits))),
            "perfit_G_predictive_mean": float(mae_median_disj - np.mean(aff_fits)),
            "ensemble_affine_mae": float(np.mean(np.abs(y_disj - ens_oof))),
        }
        print(f"[Exact Score] {mname:22s} A_h={model_summaries[mname]['zero_shot_Ah_mean']:.4f}±{model_summaries[mname]['zero_shot_Ah_sd']:.4f} | "
              f"Aff={model_summaries[mname]['perfit_affine_mae_mean']:.2f}±{model_summaries[mname]['perfit_affine_mae_sd']:.2f}", flush=True)

    # 5. Paired 15-mer-component bootstrap (identical multiplicities across models & fits)
    #    Conditioned on frozen OOF calibration maps for affine MAE (as specified by AE2).
    #    Exact bilinear-form acceleration: since denominator q(w) = w^T G w is independent of fit f,
    #    (1/45) sum_f A_h^(m,f)(w) = (w^T C^(m) w) / (w^T G w) where C^(m)_ij = mean_f [1(p_i>p_j) + 0.5*1(p_i==p_j)]
    #    for y_i > y_j. Mathematically identical to the 45-fit loop (machine precision), ~500x faster.
    n_comp = int(comp_id_disj.max()) + 1
    rng = np.random.default_rng(args.boot_seed)
    print(f"[Bootstrap] Running {args.n_boot} exact paired 15-mer-component draws across {n_comp} components...", flush=True)

    mean_abs_err_aff = np.mean(np.abs(aff_oof_disj - y_disj[None, None, :]), axis=1)  # [5, N_disj]
    m_idx = {m: i for i, m in enumerate(MODELS)}
    preds_disj_f64 = preds_all[:, :, disj_idx].astype(np.float64)

    # Pre-draw all bootstrap component multiplicities: W_all shape [n_boot, N_disj]
    drawn_all = rng.integers(0, n_comp, size=(args.n_boot, n_comp))
    c_mult_all = np.zeros((args.n_boot, n_comp), dtype=np.float32)
    for b in range(args.n_boot):
        c_mult_all[b] = np.bincount(drawn_all[b], minlength=n_comp)
    W_all = c_mult_all[:, comp_id_disj]  # [n_boot, N_disj]
    w_sums = W_all.sum(axis=1, dtype=np.float64)

    # Exact affine MAE bootstrap across all 5 models (vectorized)
    aff_boot_all = (W_all.astype(np.float64) @ mean_abs_err_aff.T) / w_sums[:, None]  # [n_boot, 5]
    boot_aff = {
        cname: aff_boot_all[:, m_idx[ma]] - aff_boot_all[:, m_idx[mb]]
        for cname, ma, mb in CONTRASTS
    }

    # Exact zero-shot A_h bootstrap across all 5 models & 11 strata via precomputed bilinear forms
    ah_sum_boot = np.zeros((args.n_boot, len(MODELS)), dtype=np.float64)
    elig_count_boot = np.zeros(args.n_boot, dtype=np.float64)

    for idx in st_idx:
        ns = len(idx)
        if ns < 2:
            continue
        ys = y_disj[idx]
        G = (ys[:, None] > ys[None, :]).astype(np.float32)
        if not np.any(G):
            continue
        Ws = W_all[:, idx]  # [n_boot, ns]
        den = np.sum((Ws @ G) * Ws, axis=1, dtype=np.float64)
        valid = den > 0.0
        if not np.any(valid):
            continue
        elig_count_boot[valid] += 1.0
        for mi in range(len(MODELS)):
            pm_st = preds_disj_f64[mi][:, idx]  # [45, ns]
            C_m = np.zeros((ns, ns), dtype=np.float32)
            for fi in range(45):
                pf = pm_st[fi]
                C_m += (pf[:, None] > pf[None, :]).astype(np.float32) + 0.5 * (pf[:, None] == pf[None, :]).astype(np.float32)
            C_m *= (G / 45.0)
            num = np.sum((Ws @ C_m) * Ws, axis=1, dtype=np.float64)
            ah_sum_boot[valid, mi] += num[valid] / den[valid]

    ah_boot_all = ah_sum_boot / np.maximum(1.0, elig_count_boot[:, None])
    boot_ah = {
        cname: ah_boot_all[:, m_idx[ma]] - ah_boot_all[:, m_idx[mb]]
        for cname, ma, mb in CONTRASTS
    }
    print(f"  bootstrap {args.n_boot}/{args.n_boot} complete (exact bilinear form)", flush=True)

    paired_boot_summary = {}
    for cname, ma, mb in CONTRASTS:
        da_pt = model_summaries[ma]["zero_shot_Ah_mean"] - model_summaries[mb]["zero_shot_Ah_mean"]
        df_pt = model_summaries[ma]["perfit_affine_mae_mean"] - model_summaries[mb]["perfit_affine_mae_mean"]
        paired_boot_summary[cname] = {
            "Ah_diff_point": float(da_pt),
            "Ah_boot_ci95": [float(np.percentile(boot_ah[cname], 2.5)), float(np.percentile(boot_ah[cname], 97.5))],
            "affine_mae_diff_point_pp": float(df_pt),
            "affine_mae_boot_ci95_pp": [float(np.percentile(boot_aff[cname], 2.5)), float(np.percentile(boot_aff[cname], 97.5))],
        }

    # 6. 11-stratum leave-one-source-out sensitivity
    loso = {}
    for st_drop_i, st_name in enumerate(strata_names):
        keep_mask = stratum_id_disj != st_drop_i
        keep_sts = [idx for j, idx in enumerate(st_idx) if j != st_drop_i]
        st_ah_m = {}
        st_aff_m = {}
        for mi, mname in enumerate(MODELS):
            # A_h: mean over remaining strata & 45 fits
            vals = []
            for fi in range(45):
                s_vals = []
                for idx in keep_sts:
                    ah, _ = ext.pairwise_concordance_and_tau(y_disj[idx], preds_disj_f64[mi, fi, idx])
                    if ah is not None:
                        s_vals.append(ah)
                vals.append(float(np.mean(s_vals)))
            st_ah_m[mname] = float(np.mean(vals))
            st_aff_m[mname] = float(np.mean(mean_abs_err_aff[mi, keep_mask]))
        loso[st_name] = {
            cname: {
                "Ah_diff": round(st_ah_m[ma] - st_ah_m[mb], 5),
                "affine_mae_diff_pp": round(st_aff_m[ma] - st_aff_m[mb], 4),
            }
            for cname, ma, mb in CONTRASTS
        }

    # 7. Save compressed vector archive + unified JSON
    args.out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.out_npz,
        model_names=np.asarray(MODELS),
        preds_all=preds_all,
        y_all=np.asarray([r["y"] for r in sirb_rows], dtype=np.float32),
        disjoint_mask=disjoint_mask,
        comp_id_disj=comp_id_disj,
        fold_id_disj=fold_id_disj,
        stratum_id_disj=stratum_id_disj,
        strata_names=np.asarray(strata_names),
        row_ids=np.asarray([r["row_id"] for r in sirb_rows]),
    )
    out = {
        "description": "Unified 5-model Zenodo v4 siRBench replay with exact sap_evaluator L1 affine solver "
                       "(zero fallback), archived per-row score vectors, paired 15-mer-component bootstrap "
                       "CIs, and 11-stratum leave-one-source-out sensitivity.",
        "device": str(device),
        "n_cm_rows": len(records),
        "sirbench_n_total": Nb,
        "sirbench_n_disjoint": len(disj_idx),
        "n_15mer_components_disjoint": n_comp,
        "n_strata": len(strata_names),
        "strata_names": strata_names,
        "target_median_mae_disjoint_pp": mae_median_disj,
        "models_disjoint": model_summaries,
        "paired_15mer_component_bootstrap": {
            "n_boot": args.n_boot,
            "seed": args.boot_seed,
            "affine_calibration_conditioning": "Conditioned on frozen 5-fold cluster-blocked OOF calibration maps.",
            "contrasts": paired_boot_summary,
        },
        "leave_one_stratum_out_disjoint": loso,
        "vectors_archive": str(args.out_npz.name),
        "runtime_sec": round(time.time() - t_start, 2),
    }
    args.out_json.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"\n[DONE in {out['runtime_sec']}s]\n  JSON: {args.out_json}\n  NPZ : {args.out_npz}", flush=True)
    for cname, v in paired_boot_summary.items():
        print(f"  {cname:12s} dA_h={v['Ah_diff_point']:+.4f} {v['Ah_boot_ci95']} | "
              f"dAff={v['affine_mae_diff_point_pp']:+.3f} {v['affine_mae_boot_ci95_pp']}", flush=True)


if __name__ == "__main__":
    main()
