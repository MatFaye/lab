#!/usr/bin/env python3
"""Gold-Standard Top-Tier RTX 4080 Extensions for the Independent Methodology Paper:
  - Extension A (Gold Standard, 270 GPU jobs, ~30-35 min):
      Neural Controlled Audit Intervention on B3_MLP_SeqMod, B4_Pos1D_SeqMod, AND M1_ModGNN_Full
      (covering the headline M1 - B4 contrast AND B4 - B3) on the IDENTICAL Track 1 outer test set I,
      with BOTH Original (unpurged) AND mandatory 9-seed Matched_removal (equal non-overlapping
      training-size control) arms to obtain the exact decomposition:
          B_purge = B_matched (incremental overlap-targeted removal effect) + B_size (training-size shrinkage).
  - Extension B (135 GPU jobs, ~30 min):
      Benchmark B (siRBench, 4,098 unmodified records) Frozen Zero-Shot Transfer &
      Strictly Separate 5-Fold Cross-Fitted L1 Recalibration (SAP §§12-13):
        - Re-trains Track 1 M1_ModGNN_Full, M2_ModGNN_NoMod, B4_Pos1D_SeqMod saving .pt checkpoints
          AND reports exact max|diff| vs. prior 450-run OOF MAE (never claiming unverified "exact").
        - Computes strict cross-panel 15-mer overlap exclusion count prominently alongside Table B1.
        - Scores all 45 frozen fits separately before averaging; separates Table B1 (strict zero-shot:
          within-stratum A_h, Kendall tau_b, raw MAE as reference) from
          Table B2 (strictly separate 5-fold cross-fitted L1 shift-only & affine recalibration).

All runs are 100% resumable and import exact feature/model logic from train_cmsirnadb_modgnn_protocol.py.
"""
from __future__ import annotations

import argparse
import collections
import csv
import importlib.util
import json
import math
import platform
import random
import sys
import time
import urllib.request
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

T_CRIT_975 = 2.75152360  # t_{8, 0.9875}
COMP_RNA = {"A": "U", "U": "A", "C": "G", "G": "C"}


def load_stage5_module(script_path: Path):
    spec = importlib.util.spec_from_file_location("stage5_proto", str(script_path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load Stage 5 protocol script from {script_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def make_unpurged_and_matched_leave_family_folds(records, k_folds: int = 5):
    """Build exact Track 1 outer test folds te_idx alongside:
       - tr_orig: family-exclusive WITHOUT 15-mer purging
       - tr_purged: family-exclusive WITH 15-mer purging
       - non_overlap_pool: rows in tr_orig that do NOT share 15-mer with te_idx (i.e. tr_purged)
       - overlap_pool: rows in tr_orig that DO share 15-mer with te_idx (size = n_purged)
    """
    grp_cnt = collections.Counter(x["source_family_id"] for x in records)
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
        te_idx = [i for i, x in enumerate(records) if g2f[x["source_family_id"]] == f]
        te_clusters = {records[i]["kmer15_cluster"] for i in te_idx}
        tr_orig = [i for i, x in enumerate(records) if g2f[x["source_family_id"]] != f]
        tr_purged = [i for i in tr_orig if records[i]["kmer15_cluster"] not in te_clusters]
        tr_overlap = [i for i in tr_orig if records[i]["kmer15_cluster"] in te_clusters]
        assert len(tr_purged) + len(tr_overlap) == len(tr_orig)
        folds.append((f, tr_orig, tr_purged, tr_overlap, te_idx))
    return folds


def build_matched_removal_train(tr_purged: List[int], tr_overlap: List[int], seed: int, fold: int) -> List[int]:
    """Matched-removal control arm: retain ALL overlapping rows (tr_overlap) and remove an
    EQUAL number n_drop = len(tr_overlap) of non-overlapping rows from tr_purged, matching
    total training size len(tr_purged) exactly while preserving cluster overlap exposure."""
    n_drop = len(tr_overlap)
    rng = random.Random(seed * 7919 + fold * 131 + 20261224)
    pool = tr_purged[:]
    rng.shuffle(pool)
    kept_non_overlap = pool[n_drop:] if n_drop < len(pool) else []
    tr_matched = sorted(tr_overlap + kept_non_overlap)
    assert len(tr_matched) == len(tr_purged)
    return tr_matched


def build_torch_models_and_tensors(records, proto, device):
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    N = len(records)
    MAX_NODES = proto.MAX_NODES
    MAX_STRAND_LEN = proto.MAX_STRAND_LEN
    NODE_FEAT_DIM = proto.NODE_FEAT_DIM
    NUM_RELATIONS = proto.NUM_RELATIONS
    MOD_FEAT_SLICE = proto.MOD_FEAT_SLICE

    tab_np = np.asarray([r["seq_mod_vec"] for r in records], dtype=np.float32)
    dose_np = np.asarray([[r["log_dose"], r["log_dose"] ** 2] for r in records], dtype=np.float32)
    y_np = np.asarray([r["y"] / 100.0 for r in records], dtype=np.float32)

    X_graph_np = np.zeros((N, MAX_NODES, NODE_FEAT_DIM), dtype=np.float32)
    mask_np = np.zeros((N, MAX_NODES), dtype=np.float32)
    adj_np = np.zeros((N, NUM_RELATIONS, MAX_NODES, MAX_NODES), dtype=np.float32)

    for i, r in enumerate(records):
        Xg, mg, edges = proto.build_duplex_graph_arrays(r["as_chem"], r["ss_chem"])
        X_graph_np[i] = Xg
        mask_np[i] = mg
        for rel, u, v in edges:
            adj_np[i, rel, u, v] = 1.0
        deg = adj_np[i].sum(axis=-1, keepdims=True)
        adj_np[i] = np.where(deg > 0, adj_np[i] / np.maximum(deg, 1.0), 0.0)

    tensors = {
        "X_graph": torch.from_numpy(X_graph_np).to(device),
        "mask": torch.from_numpy(mask_np).to(device),
        "adj": torch.from_numpy(adj_np).to(device),
        "tab_raw": torch.from_numpy(tab_np).to(device),
        "dose_raw": torch.from_numpy(dose_np).to(device),
        "y": torch.from_numpy(y_np).to(device),
        "tab_dim": tab_np.shape[1],
    }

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

    ctors = {
        "B3_MLP_SeqMod": lambda: MLPSeqMod(tensors["tab_dim"], hidden=128),
        "B4_Pos1D_SeqMod": lambda: Pos1DSeqMod(NODE_FEAT_DIM, hidden=64),
        "M2_ModGNN_NoMod": lambda: RelationalModGNN(NODE_FEAT_DIM, hidden=64, layers=3, zero_mods=True),
        "M3_ModGNN_NoCrossEdge": lambda: RelationalModGNN(NODE_FEAT_DIM, hidden=64, layers=3, zero_cross_edges=True),
        "M1_ModGNN_Full": lambda: RelationalModGNN(NODE_FEAT_DIM, hidden=64, layers=3, zero_mods=False),
    }
    return tensors, ctors


def train_one_job(
    mname: str,
    ctor,
    records,
    tr_idx: List[int],
    te_idx: List[int],
    f: int,
    seed: int,
    tensors: dict,
    device,
    epochs: int,
    batch_size: int,
    save_ckpt_path: Optional[Path] = None,
    save_preds_path: Optional[Path] = None,
):
    import torch
    import torch.nn.functional as F

    tr_idx_t = torch.tensor(tr_idx, dtype=torch.long, device=device)
    tab_mu = tensors["tab_raw"][tr_idx_t].mean(dim=0, keepdim=True)
    tab_sd = tensors["tab_raw"][tr_idx_t].std(dim=0, keepdim=True).clamp(min=1e-5)
    dose_mu = tensors["dose_raw"][tr_idx_t].mean(dim=0, keepdim=True)
    dose_sd = tensors["dose_raw"][tr_idx_t].std(dim=0, keepdim=True).clamp(min=1e-5)
    tab_t = (tensors["tab_raw"] - tab_mu) / tab_sd
    dose_t = (tensors["dose_raw"] - dose_mu) / dose_sd

    tr_by_cl = collections.defaultdict(list)
    for idx in tr_idx:
        tr_by_cl[records[idx]["kmer15_cluster"]].append(idx)
    tr_cl_keys = sorted(tr_by_cl.keys())

    rng = random.Random(seed * 1009 + f * 37)
    shuf = tr_cl_keys[:]
    rng.shuffle(shuf)
    n_val_cl = max(1, int(round(0.15 * len(shuf))))
    val_cls = set(shuf[:n_val_cl])
    in_val = [i for c_k in val_cls for i in tr_by_cl[c_k]]
    in_tr = [i for c_k in shuf[n_val_cl:] for i in tr_by_cl[c_k]]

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
    best_ep = 1
    best_state = None

    for ep in range(1, epochs + 1):
        model.train()
        perm = in_tr_t[torch.randperm(len(in_tr_t), device=device)]
        for start in range(0, len(perm), batch_size):
            b = perm[start:start + batch_size]
            opt.zero_grad(set_to_none=True)
            pred = model(tab_t[b], tensors["X_graph"][b], tensors["adj"][b], tensors["mask"][b], dose_t[b])
            loss = F.smooth_l1_loss(pred, tensors["y"][b], beta=0.08)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()

        model.eval()
        with torch.no_grad():
            vp = model(tab_t[in_val_t], tensors["X_graph"][in_val_t], tensors["adj"][in_val_t], tensors["mask"][in_val_t], dose_t[in_val_t])
            v_mae = float((vp - tensors["y"][in_val_t]).abs().mean().item() * 100.0)
            if v_mae < best_val_mae:
                best_val_mae = v_mae
                best_ep = ep
                tp = model(tab_t[te_t], tensors["X_graph"][te_t], tensors["adj"][te_t], tensors["mask"][te_t], dose_t[te_t])
                best_ho_mae = float((tp - tensors["y"][te_t]).abs().mean().item() * 100.0)
                best_ho_preds = (tp.detach().cpu().numpy() * 100.0).tolist()
                if save_ckpt_path is not None:
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    pred_map = {str(idx): round(float(pv), 4) for idx, pv in zip(te_idx, best_ho_preds)}
    if save_preds_path is not None:
        save_preds_path.parent.mkdir(parents=True, exist_ok=True)
        save_preds_path.write_text(json.dumps({
            "model": mname, "fold": f, "seed": seed,
            "best_ep": best_ep, "val_mae_pp": round(best_val_mae, 4),
            "ho_mae_pp": round(best_ho_mae, 4), "preds": pred_map,
        }), encoding="utf-8")

    if save_ckpt_path is not None:
        save_ckpt_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "model": mname, "fold": f, "seed": seed, "best_ep": best_ep,
            "val_mae_pp": best_val_mae, "ho_mae_pp": best_ho_mae,
            "state_dict": best_state,
            "tab_mu": tab_mu.detach().cpu(), "tab_sd": tab_sd.detach().cpu(),
            "dose_mu": dose_mu.detach().cpu(), "dose_sd": dose_sd.detach().cpu(),
        }, save_ckpt_path)

    return pred_map, best_ho_mae, best_ep


# ---------------------------------------------------------------------------
# Extension A (Gold Standard): 3-Arm Neural Audit (B3, B4, M1)
#   Original + Mandatory 9-Seed Matched_removal vs. Existing Purged
# ---------------------------------------------------------------------------

def run_extension_a(records, tensors, ctors, device, seeds, epochs, batch_size,
                    existing_run_dir: Path, out_dir: Path):
    print("\n================ EXTENSION A (GOLD STANDARD): 3-Arm Neural Audit (B3, B4, M1; 270 jobs) ================")
    folds_info = make_unpurged_and_matched_leave_family_folds(records, k_folds=5)
    models_a = ["B3_MLP_SeqMod", "B4_Pos1D_SeqMod", "M1_ModGNN_Full"]
    arms_to_run = ["original", "matched"]
    total = len(arms_to_run) * len(models_a) * len(folds_info) * len(seeds)
    done = 0
    times = []

    arm_preds = {arm: {m: {s: {} for s in seeds} for m in models_a} for arm in ("original", "matched", "purged")}

    for arm in arms_to_run:
        arm_dir = out_dir / f"ext_a_{arm}"
        for mname in models_a:
            for f, tr_orig, tr_purged, tr_overlap, te_idx in folds_info:
                for s in seeds:
                    done += 1
                    pfile = arm_dir / mname / f"fold_{f}" / f"seed_{s}" / "preds.json"
                    if pfile.exists():
                        saved = json.loads(pfile.read_text(encoding="utf-8"))
                        for k_s, vp in saved["preds"].items():
                            arm_preds[arm][mname][s][int(k_s)] = float(vp)
                        print(f"[ExtA-{arm[:4]} {done:3d}/{total}] SKIP {mname:16s} f={f} s={s} mae={saved['ho_mae_pp']:.2f}", flush=True)
                        continue
                    tr_use = tr_orig if arm == "original" else build_matched_removal_train(tr_purged, tr_overlap, s, f)
                    t0 = time.time()
                    pmap, ho_mae, ep = train_one_job(
                        mname, ctors[mname], records, tr_use, te_idx, f, s,
                        tensors, device, epochs, batch_size,
                        save_ckpt_path=None, save_preds_path=pfile,
                    )
                    for k_s, vp in pmap.items():
                        arm_preds[arm][mname][s][int(k_s)] = float(vp)
                    dt = time.time() - t0
                    times.append(dt)
                    eta = (total - done) * (sum(times[-10:]) / len(times[-10:])) / 60.0
                    print(f"[ExtA-{arm[:4]} {done:3d}/{total}] ETA {eta:4.1f}m | {mname:16s} f={f} s={s} ep={ep:02d} ho_mae={ho_mae:5.2f} ({dt:.1f}s)", flush=True)

    # Load existing Purged Track 1 predictions
    for mname in models_a:
        for f in range(5):
            for s in seeds:
                pfile = existing_run_dir / "s5_leave_family" / mname / f"fold_{f}" / f"seed_{s}" / "preds.json"
                if not pfile.exists():
                    raise FileNotFoundError(f"Missing existing Purged prediction file: {pfile}")
                saved = json.loads(pfile.read_text(encoding="utf-8"))
                for k_s, vp in saved["preds"].items():
                    arm_preds["purged"][mname][s][int(k_s)] = float(vp)

    # Evaluate M1 - B4 (headline) and B4 - B3 across Original, Matched (9-seed), and Purged
    all_idx = sorted(arm_preds["original"]["B3_MLP_SeqMod"][seeds[0]].keys())
    fams = sorted({records[i]["source_family_id"] for i in all_idx})
    fam_rows = {fam: [i for i in all_idx if records[i]["source_family_id"] == fam] for fam in fams}
    contrasts_a = [
        ("M1_minus_B4", "M1_ModGNN_Full", "B4_Pos1D_SeqMod"),
        ("B4_minus_B3", "B4_Pos1D_SeqMod", "B3_MLP_SeqMod"),
        ("M1_minus_B3", "M1_ModGNN_Full", "B3_MLP_SeqMod"),
    ]

    def eval_contrast(pred_dict, ma: str, mb: str):
        out = {"macro": [], "row_w": [], "medae": []}
        for s in seeds:
            ea = {i: abs(pred_dict[ma][s][i] - records[i]["y"]) for i in all_idx}
            eb = {i: abs(pred_dict[mb][s][i] - records[i]["y"]) for i in all_idx}
            out["macro"].append(float(np.mean([np.mean([ea[i] - eb[i] for i in fam_rows[g]]) for g in fams])))
            out["row_w"].append(float(np.mean([ea[i] - eb[i] for i in all_idx])))
            out["medae"].append(float(np.median(list(ea.values())) - np.median(list(eb.values()))))
        return out

    def stats_vec(v):
        arr = np.asarray(v, dtype=np.float64)
        mu = float(arr.mean())
        sd = float(arr.std(ddof=1)) if len(arr) > 1 else 0.0
        half = T_CRIT_975 * sd / np.sqrt(len(arr))
        return {"mean": mu, "sd": sd, "ci95": [mu - half, mu + half]}

    summary = {}
    md = ["# Extension A (Gold Standard) — 3-Arm Neural Controlled Audit Intervention (`Original` / `Matched` / `Purged`)\n"]
    md.append(f"- Fixed common outer test set: $N={len(all_idx)}$, $G={len(fams)}$ families, {len(seeds)} prime seeds.")
    md.append("- Exact decomposition: $\\mathcal B_{\\mathrm{purge}} = \\Delta_{\\mathrm{purged}} - \\Delta_{\\mathrm{original}} = \\mathcal B_{\\mathrm{matched}} + \\mathcal B_{\\mathrm{size}}$, where $\\mathcal B_{\\mathrm{matched}} = \\Delta_{\\mathrm{purged}} - \\Delta_{\\mathrm{matched}}$.\n")

    for cname, ma, mb in contrasts_a:
        md.append(f"## Contrast: `{cname}` (`{ma} − {mb}`)\n")
        md.append("| Metric | `Original` $\\Delta_0$ | `Matched` $\\Delta_m$ | `Purged` $\\Delta_1$ | $\\mathcal B_{\\mathrm{purge}}$ (Total) | $\\mathcal B_{\\mathrm{matched}}$ (95% CI) | $\\mathcal B_{\\mathrm{size}}$ |")
        md.append("|---|---:|---:|---:|---:|---|---:|")
        v0 = eval_contrast(arm_preds["original"], ma, mb)
        vm = eval_contrast(arm_preds["matched"], ma, mb)
        v1 = eval_contrast(arm_preds["purged"], ma, mb)
        summary[cname] = {}
        for met, label in [("macro", "Family-Macro MAE"), ("row_w", "Row-Weighted MAE"), ("medae", "MedAE")]:
            s0, sm, s1 = stats_vec(v0[met]), stats_vec(vm[met]), stats_vec(v1[met])
            b_purge = stats_vec([a - b for a, b in zip(v1[met], v0[met])])
            b_match = stats_vec([a - b for a, b in zip(v1[met], vm[met])])
            b_size = stats_vec([a - b for a, b in zip(vm[met], v0[met])])
            summary[cname][met] = {
                "original": s0, "matched": sm, "purged": s1,
                "B_purge": b_purge, "B_matched": b_match, "B_size": b_size,
            }
            md.append(
                f"| **{label}** | {s0['mean']:+.4f} ± {s0['sd']:.4f} | {sm['mean']:+.4f} ± {sm['sd']:.4f} | {s1['mean']:+.4f} ± {s1['sd']:.4f} | "
                f"{b_purge['mean']:+.4f} | **{b_match['mean']:+.4f}** ([{b_match['ci95'][0]:+.4f}, {b_match['ci95'][1]:+.4f}]) | {b_size['mean']:+.4f} |"
            )
        md.append("")

    (out_dir / "ext_a_neural_audit_summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    (out_dir / "ext_a_neural_audit_results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n".join(md))
    return summary


# ---------------------------------------------------------------------------
# Extension B: Benchmark B (siRBench) Checkpoints + Frozen Transfer & L1 Recalibration
# ---------------------------------------------------------------------------

def discover_or_fetch_sirbench(sirbench_arg: Optional[Path], search_roots: List[Path], cache_dir: Path) -> Path:
    if sirbench_arg and sirbench_arg.exists():
        return sirbench_arg
    for root in search_roots:
        if not root.exists():
            continue
        for pat in ("*sirbench*.csv", "*siRBench*.csv", "*sirbench*.tsv", "*siRBench*.tsv"):
            hits = [p for p in root.rglob(pat) if p.is_file() and p.stat().st_size > 10000]
            if hits:
                return sorted(hits, key=lambda p: -p.stat().st_size)[0]
    cache_dir.mkdir(parents=True, exist_ok=True)
    api_url = "https://api.github.com/repos/dimostzim/siRBench/git/trees/main?recursive=1"
    req = urllib.request.Request(api_url, headers={"User-Agent": "Mozilla/5.0 (compatible; siRBench-Eval)"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        tree = json.loads(resp.read().decode("utf-8")).get("tree", [])
    candidates = [
        t["path"] for t in tree
        if t.get("type") == "blob" and t["path"].lower().endswith((".csv", ".tsv"))
        and any(k in t["path"].lower() for k in ("sirbench", "dataset", "benchmark", "all", "data"))
    ]
    if not candidates:
        raise FileNotFoundError("Could not auto-locate siRBench CSV in dimostzim/siRBench; pass --sirbench-csv manually.")
    best_path = sorted(candidates, key=lambda s: (0 if "sirbench" in s.lower() else 1, len(s)))[0]
    raw_url = f"https://raw.githubusercontent.com/dimostzim/siRBench/main/{best_path}"
    dest = cache_dir / Path(best_path).name
    req2 = urllib.request.Request(raw_url, headers={"User-Agent": "Mozilla/5.0 (compatible; siRBench-Eval)"})
    with urllib.request.urlopen(req2, timeout=60) as resp2:
        dest.write_bytes(resp2.read())
    print(f"[FETCHED siRBench] {raw_url} -> {dest} ({dest.stat().st_size:,} B)")
    return dest


def load_sirbench_records(path: Path, proto):
    delim = "\t" if path.suffix.lower() == ".tsv" else ","
    with path.open("r", encoding="utf-8-sig", errors="replace") as f:
        rd = csv.DictReader(f, delimiter=delim)
        fns = [c.strip() for c in (rd.fieldnames or [])]
        low = {c.lower(): c for c in fns}

        def pick(keys):
            for k in keys:
                if k in low:
                    return low[k]
            for k in keys:
                for lc, orig in low.items():
                    if k in lc:
                        return orig
            return None

        col_as = pick(["antisense", "guide", "sirna_seq", "sirna", "seq_as", "sequence"])
        col_ss = pick(["sense", "passenger", "seq_ss"])
        col_y = pick(["efficiency", "efficacy", "inhibition", "knockdown", "activity", "label", "target_val", "y"])
        col_st = pick(["dataset", "source", "study", "gene", "cell_line", "stratum", "group"])
        if not (col_as and col_y):
            raise ValueError(f"Unrecognized siRBench columns in {path}: {fns}")

        raw_vals = []
        parsed = []
        for idx, r in enumerate(rd):
            aseq = proto.clean_seq(r.get(col_as) or "")
            y = proto.parse_float(r.get(col_y))
            if len(aseq) < 15 or y is None:
                continue
            sseq = proto.clean_seq(r.get(col_ss) or "") if col_ss else ""
            if len(sseq) < 15:
                core = aseq[:19]
                sseq = "".join(COMP_RNA.get(b, "A") for b in reversed(core))
            stratum = (r.get(col_st) or "ALL").strip() if col_st else "ALL"
            raw_vals.append(y)
            parsed.append((idx, aseq, sseq, y, stratum))

    scale = 100.0 if (raw_vals and max(raw_vals) <= 1.5 and min(raw_vals) >= -0.5) else 1.0
    out = []
    for idx, aseq, sseq, y, stratum in parsed:
        as_chem = [{"base": b, "sugar": 0, "phos": (True, False, False, False, False)} for b in aseq[:proto.MAX_STRAND_LEN]]
        ss_chem = [{"base": b, "sugar": 0, "phos": (True, False, False, False, False)} for b in sseq[:proto.MAX_STRAND_LEN]]
        out.append({
            "row_id": f"SIRB_{idx}",
            "antisense": aseq,
            "sense": sseq,
            "y": y * scale,
            "stratum": stratum,
            "as_chem": as_chem,
            "ss_chem": ss_chem,
        })
    return out


def pairwise_concordance_and_tau(y: np.ndarray, p: np.ndarray) -> Tuple[Optional[float], Optional[float]]:
    n = len(y)
    if n < 2:
        return None, None
    c = d = tp = ty = 0
    for i in range(n - 1):
        dy = y[i + 1:] - y[i]
        dp = p[i + 1:] - p[i]
        ne_y = dy != 0
        # Outcome-only ties exclude joint ties (dy == 0 and dp == 0) per Kendall's tau-b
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
    a_h = (c + 0.5 * tp) / q
    den = math.sqrt(q * (c + d + ty))
    tau_b = (c - d) / den if den > 0 else None
    return float(a_h), (float(tau_b) if tau_b is not None else None)


def midpoint_median(arr: np.ndarray) -> float:
    s = np.sort(arr)
    n = len(s)
    return float(s[n // 2]) if n % 2 == 1 else float(0.5 * (s[n // 2 - 1] + s[n // 2]))


def fit_l1_affine_nonneg(p: np.ndarray, y: np.ndarray) -> Tuple[float, float]:
    try:
        from sap_evaluator.transfer import fit_l1_affine  # type: ignore
        res = fit_l1_affine(y, p)
        return float(res.intercept), float(res.slope)
    except Exception:
        pass
    cand_b = {0.0}
    n = len(p)
    if n <= 600:
        for i in range(n):
            dp = p[i + 1:] - p[i]
            nz = dp != 0
            if np.any(nz):
                sl = (y[i + 1:][nz] - y[i]) / dp[nz]
                for v in sl[sl >= 0.0]:
                    cand_b.add(float(v))
    else:
        coarse = np.linspace(0.0, 2.5, 101)
        best_c, best_l = 0.0, float('inf')
        for v in coarse:
            res = y - v * p
            a = midpoint_median(res)
            l = float(np.sum(np.abs(res - a)))
            if l < best_l:
                best_l, best_c = l, float(v)
        for v in np.linspace(max(0.0, best_c - 0.03), best_c + 0.03, 121):
            cand_b.add(float(v))
    best_loss = float("inf")
    best_b = 0.0
    best_a = midpoint_median(y)
    for b in sorted(cand_b):
        res = y - b * p
        a = midpoint_median(res)
        loss = float(np.sum(np.abs(res - a)))
        if loss < best_loss - 1e-10:
            best_loss, best_b, best_a = loss, b, a
    return best_a, best_b


def score_sirbench_predictions(sirb_rows, preds_by_fit: List[np.ndarray], label: str) -> dict:
    strata = sorted({r["stratum"] for r in sirb_rows})
    st_idx = {st: np.asarray([i for i, r in enumerate(sirb_rows) if r["stratum"] == st], dtype=np.int64) for st in strata}
    y_all = np.asarray([r["y"] for r in sirb_rows], dtype=np.float64)

    ah_fits, tau_fits, raw_mae_fits = [], [], []
    for p in preds_by_fit:
        raw_mae_fits.append(float(np.mean(np.abs(y_all - p))))
        st_ah, st_tau = [], []
        for st in strata:
            idx = st_idx[st]
            ah, tb = pairwise_concordance_and_tau(y_all[idx], p[idx])
            if ah is not None:
                st_ah.append(ah)
            if tb is not None:
                st_tau.append(tb)
        ah_fits.append(float(np.mean(st_ah)) if st_ah else float("nan"))
        tau_fits.append(float(np.mean(st_tau)) if st_tau else float("nan"))

    p_mean = np.mean(np.stack(preds_by_fit, axis=0), axis=0)
    # SAP-compliant 15-mer Union-Find cluster-blocked 5-fold CV (zero 15-mer leakage across calibration folds)
    n_sb = len(sirb_rows)
    parent = list(range(n_sb))
    def _find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    kmer_first = {}
    for i, r in enumerate(sirb_rows):
        seq = r['antisense']
        for pos in range(max(0, len(seq) - 14)):
            km = seq[pos:pos + 15]
            if km in kmer_first:
                ra, rb = _find(i), _find(kmer_first[km])
                if ra != rb:
                    parent[ra] = rb
            else:
                kmer_first[km] = i
    comp_map = {}
    for i in range(n_sb):
        comp_map.setdefault(_find(i), []).append(i)
    clusters = sorted(comp_map.values(), key=lambda c: (-len(c), c[0]))
    k = 5
    fold_ids = [[] for _ in range(k)]
    fold_sizes = [0] * k
    for cl in clusters:
        f_min = min(range(k), key=lambda j: fold_sizes[j])
        fold_ids[f_min].extend(cl)
        fold_sizes[f_min] += len(cl)
    raw_errs, shift_errs, aff_errs, med_errs = [], [], [], []
    for f in range(k):
        te = np.asarray(fold_ids[f], dtype=np.int64)
        tr = np.asarray([i for j in range(k) if j != f for i in fold_ids[j]], dtype=np.int64)
        a_shift = midpoint_median(y_all[tr] - p_mean[tr])
        a_aff, b_aff = fit_l1_affine_nonneg(p_mean[tr], y_all[tr])
        med_tr = midpoint_median(y_all[tr])
        raw_errs.extend(np.abs(y_all[te] - p_mean[te]).tolist())
        shift_errs.extend(np.abs(y_all[te] - (p_mean[te] + a_shift)).tolist())
        aff_errs.extend(np.abs(y_all[te] - (a_aff + b_aff * p_mean[te])).tolist())
        med_errs.extend(np.abs(y_all[te] - med_tr).tolist())

    mae_raw = float(np.mean(raw_errs))
    mae_shift = float(np.mean(shift_errs))
    mae_aff = float(np.mean(aff_errs))
    mae_med = float(np.mean(med_errs))

    # SAP-compliant per-fit 15-mer cluster-blocked 5-fold L1 recalibration (45 fits scored individually)
    pf_raw, pf_shift, pf_aff, pf_gcal, pf_gpred = [], [], [], [], []
    for p_fit in preds_by_fit:
        r_e, s_e, a_e, m_e = [], [], [], []
        for f in range(k):
            te = np.asarray(fold_ids[f], dtype=np.int64)
            tr = np.asarray([i for j in range(k) if j != f for i in fold_ids[j]], dtype=np.int64)
            a_s = midpoint_median(y_all[tr] - p_fit[tr])
            a_f, b_f = fit_l1_affine_nonneg(p_fit[tr], y_all[tr])
            m_tr = midpoint_median(y_all[tr])
            r_e.extend(np.abs(y_all[te] - p_fit[te]).tolist())
            s_e.extend(np.abs(y_all[te] - (p_fit[te] + a_s)).tolist())
            a_e.extend(np.abs(y_all[te] - (a_f + b_f * p_fit[te])).tolist())
            m_e.extend(np.abs(y_all[te] - m_tr).tolist())
        mr, ms, ma, mm = float(np.mean(r_e)), float(np.mean(s_e)), float(np.mean(a_e)), float(np.mean(m_e))
        pf_raw.append(mr); pf_shift.append(ms); pf_aff.append(ma)
        pf_gcal.append(mr - ma); pf_gpred.append(mm - ma)
    print(f'[PER-FIT 15mer-blocked 5-fold | {label}] Raw={np.mean(pf_raw):.2f}+/-{np.std(pf_raw,ddof=1):.2f} | Shift={np.mean(pf_shift):.2f}+/-{np.std(pf_shift,ddof=1):.2f} | Aff={np.mean(pf_aff):.2f}+/-{np.std(pf_aff,ddof=1):.2f} | G_cal={np.mean(pf_gcal):+.2f} | G_pred={np.mean(pf_gpred):+.2f} (Med={mae_med:.2f})', flush=True)
    return {
        'perfit_raw_mae_mean': float(np.mean(pf_raw)),
        'perfit_raw_mae_sd': float(np.std(pf_raw, ddof=1)),
        'perfit_shift_mae_mean': float(np.mean(pf_shift)),
        'perfit_shift_mae_sd': float(np.std(pf_shift, ddof=1)),
        'perfit_affine_mae_mean': float(np.mean(pf_aff)),
        'perfit_affine_mae_sd': float(np.std(pf_aff, ddof=1)),
        'perfit_G_calibration_mean': float(np.mean(pf_gcal)),
        'perfit_G_predictive_mean': float(np.mean(pf_gpred)),
        "subset": label,
        "n_rows": len(sirb_rows),
        "n_strata": len(strata),
        "zero_shot_Ah_mean": float(np.nanmean(ah_fits)),
        "zero_shot_Ah_sd": float(np.nanstd(ah_fits, ddof=1)) if len(ah_fits) > 1 else 0.0,
        "zero_shot_tau_b_mean": float(np.nanmean(tau_fits)),
        "zero_shot_raw_mae_mean": float(np.mean(raw_mae_fits)),
        "supervised_raw_mae": mae_raw,
        "supervised_shift_mae": mae_shift,
        "supervised_affine_mae": mae_aff,
        "supervised_median_mae": mae_med,
        "G_calibration": mae_raw - mae_aff,
        "G_predictive": mae_med - mae_aff,
    }


def run_extension_b(records, proto, tensors, ctors, device, seeds, epochs, batch_size,
                    existing_run_dir: Path, sirbench_csv: Optional[Path], search_roots: List[Path], out_dir: Path):
    import torch

    print("\n================ EXTENSION B: Benchmark B (siRBench) Checkpoints + Frozen Transfer (135 jobs) ================")
    folds_t1 = proto.make_zero_leak_folds(records, "s5_leave_family", k_folds=5)
    models_b = ["M1_ModGNN_Full", "M2_ModGNN_NoMod", "B4_Pos1D_SeqMod"]
    ckpt_root = out_dir / "ext_b_checkpoints"
    total = len(models_b) * len(folds_t1) * len(seeds)
    done = 0
    times = []
    repro_diffs = []

    for mname in models_b:
        for f, tr_idx, te_idx in folds_t1:
            for s in seeds:
                done += 1
                cpath = ckpt_root / mname / f"fold_{f}" / f"seed_{s}" / "best.pt"
                if cpath.exists():
                    ck = torch.load(cpath, map_location="cpu", weights_only=False)
                    ho_mae = float(ck["ho_mae_pp"])
                    print(f"[ExtB {done:3d}/{total}] SKIP {mname:18s} f={f} s={s} ho_mae={ho_mae:.2f}", flush=True)
                else:
                    t0 = time.time()
                    _, ho_mae, ep = train_one_job(
                        mname, ctors[mname], records, tr_idx, te_idx, f, s,
                        tensors, device, epochs, batch_size,
                        save_ckpt_path=cpath, save_preds_path=None,
                    )
                    dt = time.time() - t0
                    times.append(dt)
                    eta = (total - done) * (sum(times[-8:]) / len(times[-8:])) / 60.0
                    print(f"[ExtB {done:3d}/{total}] ETA {eta:4.1f}m | {mname:18s} f={f} s={s} ep={ep:02d} ho_mae={ho_mae:5.2f} ({dt:.1f}s)", flush=True)

                # Verify reproduction precision vs prior 450-run OOF MAE (report exact max|diff|!)
                prior_p = existing_run_dir / "s5_leave_family" / mname / f"fold_{f}" / f"seed_{s}" / "preds.json"
                if prior_p.exists():
                    prior_mae = float(json.loads(prior_p.read_text(encoding="utf-8"))["ho_mae_pp"])
                    repro_diffs.append(abs(ho_mae - prior_mae))

    max_repro_diff = max(repro_diffs) if repro_diffs else float("nan")
    mean_repro_diff = float(np.mean(repro_diffs)) if repro_diffs else float("nan")
    print(f"[ExtB Repro Audit] Compared {len(repro_diffs)}/135 fits vs prior 450-run grid: max|diff|={max_repro_diff:.4f} pp, mean|diff|={mean_repro_diff:.4f} pp")

    sb_path = discover_or_fetch_sirbench(sirbench_csv, search_roots, out_dir / "sirbench_cache")
    sirb_rows = load_sirbench_records(sb_path, proto)
    print(f"[siRBench] Loaded {len(sirb_rows)} records from {sb_path}")

    # Mandatory cross-panel 15-mer overlap check against CMsiRNAdb
    cm_15mers = set()
    for r in records:
        seq = r["antisense"]
        for pos in range(max(0, len(seq) - 14)):
            cm_15mers.add(seq[pos:pos + 15])
    disjoint_idx = []
    for i, r in enumerate(sirb_rows):
        seq = r["antisense"]
        if not any(seq[pos:pos + 15] in cm_15mers for pos in range(max(0, len(seq) - 14))):
            disjoint_idx.append(i)
    n_overlap = len(sirb_rows) - len(disjoint_idx)
    print(f"[siRBench Cross-Panel Overlap] 15-mer disjoint: {len(disjoint_idx)}/{len(sirb_rows)} (overlap={n_overlap}, {100.0*n_overlap/max(1,len(sirb_rows)):.2f}%)")

    Nb = len(sirb_rows)
    Xb_np = np.zeros((Nb, proto.MAX_NODES, proto.NODE_FEAT_DIM), dtype=np.float32)
    mb_np = np.zeros((Nb, proto.MAX_NODES), dtype=np.float32)
    ab_np = np.zeros((Nb, proto.NUM_RELATIONS, proto.MAX_NODES, proto.MAX_NODES), dtype=np.float32)
    for i, r in enumerate(sirb_rows):
        Xg, mg, edges = proto.build_duplex_graph_arrays(r["as_chem"], r["ss_chem"])
        Xb_np[i], mb_np[i] = Xg, mg
        for rel, u, v in edges:
            ab_np[i, rel, u, v] = 1.0
        deg = ab_np[i].sum(axis=-1, keepdims=True)
        ab_np[i] = np.where(deg > 0, ab_np[i] / np.maximum(deg, 1.0), 0.0)

    Xb_t = torch.from_numpy(Xb_np).to(device)
    mb_t = torch.from_numpy(mb_np).to(device)
    ab_t = torch.from_numpy(ab_np).to(device)
    dose_b_raw = torch.zeros((Nb, 2), dtype=torch.float32, device=device)
    tab_dummy = torch.zeros((Nb, tensors["tab_dim"]), dtype=torch.float32, device=device)

    all_res = {
        "sirbench_path": str(sb_path),
        "n_total": Nb,
        "n_15mer_disjoint": len(disjoint_idx),
        "n_15mer_overlap": n_overlap,
        "checkpoint_repro_max_abs_diff_pp": max_repro_diff,
        "checkpoint_repro_mean_abs_diff_pp": mean_repro_diff,
        "models": {},
    }
    md = ["# Extension B — Benchmark B (`siRBench`) Frozen Zero-Shot Transfer & Supervised Recalibration\n"]
    md.append(f"- Source: `{sb_path.name}` ($N={Nb}$); **Cross-panel 15-mer overlap with `CMsiRNAdb`**: `{n_overlap}` rows (`{100.0*n_overlap/max(1,Nb):.2f}%`); **strictly 15-mer-disjoint zero-shot subset**: `{len(disjoint_idx)}/{Nb}` rows.")
    md.append(f"- Checkpoint reproduction audit vs. prior 450-run Track 1 grid (`n={len(repro_diffs)}`): `max|diff| = {max_repro_diff:.4f} pp`, `mean|diff| = {mean_repro_diff:.4f} pp`.")
    md.append("- Note: Raw MAE under modified-to-unmodified domain shift is reported strictly as a reference baseline; within-stratum concordance $A_h$ and Kendall $\\tau_b$ are the primary zero-shot readouts.\n")
    md.append("## Table B1 — Strict Frozen Zero-Shot Evaluation (45 fits scored separately before averaging)\n")
    md.append("| Model | Subset | Within-Stratum $A_h$ (mean ± SD) | Kendall $\\tau_b$ | Raw MAE (pp, ref only) |")
    md.append("|---|---|---:|---:|---:|")

    md_b2 = ["\n## Table B2 — Strictly Separate Supervised 5-Fold Cross-Fitted L1 Recalibration\n"]
    md_b2.append("| Model | Subset | Raw MAE | Shift-Only MAE | Affine MAE | Target Median MAE | $G_{\\mathrm{cal}}$ | $G_{\\mathrm{pred}}$ |")
    md_b2.append("|---|---|---:|---:|---:|---:|---:|---:|")

    for mname in models_b:
        preds_45 = []
        model = ctors[mname]().to(device)
        for f in range(5):
            for s in seeds:
                ck = torch.load(ckpt_root / mname / f"fold_{f}" / f"seed_{s}" / "best.pt", map_location=device, weights_only=False)
                model.load_state_dict(ck["state_dict"])
                model.eval()
                d_norm = (dose_b_raw - ck["dose_mu"].to(device)) / ck["dose_sd"].to(device)
                with torch.no_grad():
                    out_chunks = []
                    for st_i in range(0, Nb, 512):
                        ed_i = min(st_i + 512, Nb)
                        pr = model(tab_dummy[st_i:ed_i], Xb_t[st_i:ed_i], ab_t[st_i:ed_i], mb_t[st_i:ed_i], d_norm[st_i:ed_i])
                        out_chunks.append((pr.detach().cpu().numpy() * 100.0))
                    preds_45.append(np.concatenate(out_chunks, axis=0))

        res_disj = score_sirbench_predictions([sirb_rows[i] for i in disjoint_idx], [p[disjoint_idx] for p in preds_45], "15mer_disjoint_strict")
        res_all = score_sirbench_predictions(sirb_rows, preds_45, "all_rows")
        all_res["models"][mname] = {"15mer_disjoint_strict": res_disj, "all_rows": res_all}
        for r in (res_disj, res_all):
            md.append(f"| `{mname}` | `{r['subset']}` | **{r['zero_shot_Ah_mean']:.4f} ± {r['zero_shot_Ah_sd']:.4f}** | {r['zero_shot_tau_b_mean']:+.4f} | {r['zero_shot_raw_mae_mean']:.2f} |")
            md_b2.append(
                f"| `{mname}` | `{r['subset']}` | {r['supervised_raw_mae']:.2f} | {r['supervised_shift_mae']:.2f} | "
                f"{r['supervised_affine_mae']:.2f} | {r['supervised_median_mae']:.2f} | "
                f"{r['G_calibration']:+.2f} | **{r['G_predictive']:+.2f}** |"
            )

    full_md = "\n".join(md + md_b2) + "\n"
    (out_dir / "ext_b_sirbench_summary.md").write_text(full_md, encoding="utf-8")
    (out_dir / "ext_b_sirbench_results.json").write_text(json.dumps(all_res, indent=2), encoding="utf-8")
    print(full_md)
    return all_res


def main():
    ap = argparse.ArgumentParser(description="Gold-Standard Top-Tier RTX 4080 Extensions")
    ap.add_argument("--stage5-script", type=Path, required=True)
    ap.add_argument("--cache-dir", type=Path, required=True)
    ap.add_argument("--existing-run-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--sirbench-csv", type=Path, default=None)
    ap.add_argument("--run-ext-a", action="store_true")
    ap.add_argument("--run-ext-b", action="store_true")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--device", type=str, default="auto")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()

    if args.self_test:
        a1, _ = pairwise_concordance_and_tau(np.array([0, 0, 1, 2], float), np.array([1, 3, 2, 3], float))
        a2, _ = pairwise_concordance_and_tau(np.array([0, 1], float), np.array([2, 2], float))
        a3, _ = pairwise_concordance_and_tau(np.array([1, 1], float), np.array([0, 1], float))
        assert abs(a1 - 0.70) < 1e-9 and abs(a2 - 0.50) < 1e-9 and a3 is None
        a_fit, b_fit = fit_l1_affine_nonneg(np.array([0, 1, 2, 3], float), np.array([2, 2, 4, 8], float))
        assert abs(b_fit - 1.0) < 1e-9 and abs(a_fit - 2.0) < 1e-9
        assert abs(midpoint_median(np.array([0.0, 10.0])) - 5.0) < 1e-9
        # Verify matched_removal exact size preservation
        m_tr = build_matched_removal_train(list(range(100)), list(range(100, 120)), seed=101, fold=0)
        assert len(m_tr) == 100 and all(x in m_tr for x in range(100, 120))
        print("[SELF-TEST PASSED] Concordance (0.70/0.50/NA), L1 affine (b=1.0, a=2.0), midpoint (5.0), matched_removal size OK!")
        return

    import torch
    device = torch.device("cuda:0" if (args.device == "auto" and torch.cuda.is_available()) else ("cpu" if args.device == "auto" else args.device))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    proto = load_stage5_module(args.stage5_script)
    raw_rows = proto.load_cmsirnadb_merged(args.cache_dir)
    records, audit = proto.build_clean_s5_mod_dataset(raw_rows)

    manifest = {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "platform": platform.platform(),
        "python": sys.version,
        "torch": torch.__version__,
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "audit": audit,
    }
    (args.out_dir / "top_tier_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[MANIFEST] N={len(records)} | families={audit['giant_comp_families']} | clusters={audit['kmer15_clusters_in_giant']} | gpu={manifest['gpu_name']}")

    tensors, ctors = build_torch_models_and_tensors(records, proto, device)
    do_a = args.run_ext_a or (not args.run_ext_a and not args.run_ext_b)
    do_b = args.run_ext_b or (not args.run_ext_a and not args.run_ext_b)

    if do_a:
        run_extension_a(records, tensors, ctors, device, proto.FRESH_PRIME_SEEDS, args.epochs, args.batch_size, args.existing_run_dir, args.out_dir)
    if do_b:
        roots = [args.cache_dir.parent, args.stage5_script.parents[3]]
        run_extension_b(records, proto, tensors, ctors, device, proto.FRESH_PRIME_SEEDS, args.epochs, args.batch_size, args.existing_run_dir, args.sirbench_csv, roots, args.out_dir)


if __name__ == "__main__":
    main()
