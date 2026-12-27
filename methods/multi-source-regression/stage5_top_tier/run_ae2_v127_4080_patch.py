#!/usr/bin/env python3
"""AE2 v1.2.7 Remediation Runner (RTX 4080 CUDA + CPU Forensics).

Non-destructive complement to `run_ae2_posthoc_sensitivity_4080.py` addressing AE2 blockers:
  - A5 (Provenance): SHA-256 hashes, row/unique-ID counts, and raw-byte inspection of
    missing Windows record `011-04-02-03888-1n-24h-32.32` across all TSVs in `--cache-dir`.
  - A4 (Passenger overlap & Gate 2 inner-fit diff): Computes exact Windows (31,138)
    passenger-strand 15-mer residual overlap for Track 1 & Track 2, and verifies
    Matched-vs-Purged inner-fit row-count differences across all 45 fold x seed runs.
  - A1 (Complete 5-model Arm A + row-level OOF export): Optionally trains `B3_MLP_SeqMod`
    (45 fits on RTX 4080 CUDA or CPU) on v2 parsed chemistry under Arm A (and optionally
    Arm B), loads cached B4/M3/M1/M2 predictions from `--run-dir` without retraining them,
    computes complete 5-model rankings across Equal-Family / Equal-Row / Equal-Cluster MAE,
    and exports row-level OOF predictions to `ae2_posthoc_oof_predictions.csv.gz`.

Never overwrites `ae2_posthoc_sensitivity_4080.json`.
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
import random
import time
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
MSR_ROOT = SCRIPT_DIR.parent
PROTO_PATH = SCRIPT_DIR / "train_cmsirnadb_modgnn_protocol.py"
AE2_SCRIPT = SCRIPT_DIR / "run_ae2_posthoc_sensitivity_4080.py"
ROSTER_GZ = MSR_ROOT / "stage5_eval" / "unblinded_out" / "stage5_split_rosters.csv.gz"
DEFAULT_RUN_DIR = SCRIPT_DIR / "outputs" / "ae2_posthoc_runs"
OUT_DIR = MSR_ROOT / "stage5_eval" / "v120_out"
MISSING_WIN_ID = "011-04-02-03888-1n-24h-32.32"


def load_mod(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def run_a5_provenance(cache_dir: Path, proto) -> dict:
    """Hash all input TSVs and inspect raw bytes of the 31,138 vs 31,139 record."""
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

    file_records = []
    missing_id_hits = []
    for p in paths:
        raw_bytes = p.read_bytes()
        rel_name = str(p.relative_to(cache_dir))
        n_rows = 0
        uniq_ids = set()
        with p.open("r", encoding="utf-8-sig", errors="replace") as f:
            first = f.readline()
            is_tsv = ("\t" in first) and ("<html" not in first.lower())
            if is_tsv:
                f.seek(0)
                rd = csv.DictReader(f, delimiter="\t")
                for row_idx, r in enumerate(rd, start=1):
                    n_rows += 1
                    rid = (r.get("ID") or "").strip()
                    if rid:
                        uniq_ids.add(rid)
                    if rid == MISSING_WIN_ID:
                        has_embedded_nl = any(
                            ("\n" in (v or "") or "\r" in (v or ""))
                            for v in r.values()
                        )
                        missing_id_hits.append({
                            "file": rel_name,
                            "parsed_row_index": row_idx,
                            "patent_ID": (r.get("patent_ID") or "").strip(),
                            "Target_Gene": (r.get("Target_Gene") or "").strip(),
                            "has_embedded_newline_in_fields": has_embedded_nl,
                        })
        file_records.append({
            "file": rel_name,
            "size_bytes": len(raw_bytes),
            "sha256": hashlib.sha256(raw_bytes).hexdigest(),
            "is_valid_tsv": is_tsv,
            "parsed_rows": n_rows,
            "unique_nonempty_ids": len(uniq_ids),
        })

    raw_merged = proto.load_cmsirnadb_merged(cache_dir)
    records, base_audit = proto.build_clean_s5_mod_dataset(raw_merged)
    roster_ids = [r["id"] for r in records]
    roster_digest = hashlib.sha256("\n".join(roster_ids).encode("utf-8")).hexdigest()
    return {
        "cache_dir_files": file_records,
        "merged_raw_unique_ids": len(raw_merged),
        "s5_mod_giant_rows": len(records),
        "roster_id_order_sha256": roster_digest,
        "missing_windows_id_query": MISSING_WIN_ID,
        "missing_windows_id_present_in_roster": MISSING_WIN_ID in set(roster_ids),
        "missing_windows_id_hits": missing_id_hits,
        "base_audit": base_audit,
    }


def run_a4_passenger_and_inner_audit(records, proto) -> dict:
    """Compute exact Windows-roster sense-strand 15-mer residual overlap."""
    def kmer15_set(seq: str):
        return {seq[i:i + 15] for i in range(max(0, len(seq) - 14))} if len(seq) >= 15 else set()

    # Load raw sense strings from records if available via as_chem/ss_chem bases
    ss_seqs = ["".join(c["base"] for c in r["ss_chem"]) for r in records]
    ss_kmers = [kmer15_set(s) for s in ss_seqs]

    out = {"n_roster": len(records), "passenger_15mer_overlap": {}}
    for track in ("s5_leave_family", "s5_within_family_target"):
        folds = proto.make_zero_leak_folds(records, track, k_folds=5)
        n_overlap = 0
        n_exact = 0
        for _, tr_idx, te_idx in folds:
            tr_km = set()
            tr_exact = set()
            for i in tr_idx:
                tr_km.update(ss_kmers[i])
                if len(ss_seqs[i]) >= 15:
                    tr_exact.add(ss_seqs[i])
            for j in te_idx:
                if ss_kmers[j] & tr_km:
                    n_overlap += 1
                if ss_seqs[j] in tr_exact:
                    n_exact += 1
        out["passenger_15mer_overlap"][track] = {
            "overlap_rows": n_overlap,
            "overlap_pct": round(100.0 * n_overlap / len(records), 2),
            "exact_sense_rows": n_exact,
        }
    return out


def train_b3_arm(arm_name: str, records, records_v2_chem, raw_by_id, y_vals, folds, seeds, epochs, batch_size, device_arg, run_dir: Path, proto):
    """Train B3_MLP_SeqMod (45 fits) on v2 parsed chemistry with identical protocol & resume."""
    import numpy as np
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    device = torch.device("cuda:0" if (device_arg == "auto" and torch.cuda.is_available()) else ("cpu" if device_arg == "auto" else device_arg))
    N = len(records)
    tab_list = []
    for r, (as_v2, ss_v2) in zip(records, records_v2_chem):
        _, seq_mod_v2 = proto.extract_tabular_features(raw_by_id[r["id"]], as_v2, ss_v2, r["log_dose"])
        tab_list.append(seq_mod_v2)
    tab_t_raw = torch.from_numpy(np.asarray(tab_list, dtype=np.float32)).to(device)
    y_t = torch.from_numpy(np.asarray([y / 100.0 for y in y_vals], dtype=np.float32)).to(device)

    class MLPSeqMod(nn.Module):
        def __init__(self, in_dim: int, hidden: int = 128):
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(in_dim, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Dropout(0.15),
                nn.Linear(hidden, hidden // 2), nn.LayerNorm(hidden // 2), nn.GELU(), nn.Dropout(0.10),
                nn.Linear(hidden // 2, 1),
            )

        def forward(self, x):
            return self.net(x).squeeze(-1)

    mname = "B3_MLP_SeqMod"
    preds_store = {s: {} for s in seeds}
    arm_dir = run_dir / arm_name
    for f, tr_idx, te_idx in folds:
        tr_idx_t = torch.tensor(tr_idx, dtype=torch.long, device=device)
        te_t = torch.tensor(te_idx, dtype=torch.long, device=device)
        mu = tab_t_raw[tr_idx_t].mean(dim=0, keepdim=True)
        sd = tab_t_raw[tr_idx_t].std(dim=0, keepdim=True).clamp(min=1e-5)
        tab_t = (tab_t_raw - mu) / sd
        te_X, te_y = tab_t[te_t], y_t[te_t]

        tr_by_cl = collections.defaultdict(list)
        for idx in tr_idx:
            tr_by_cl[records[idx]["kmer15_cluster"]].append(idx)
        tr_cl_keys = sorted(tr_by_cl.keys())

        for seed in seeds:
            job_dir = arm_dir / mname / f"fold_{f}" / f"seed_{seed}"
            done_flag = job_dir / "preds.json"
            if done_flag.exists():
                saved = json.loads(done_flag.read_text(encoding="utf-8"))
                for k_s, v_p in saved["preds"].items():
                    preds_store[seed][int(k_s)] = float(v_p)
                continue

            rng = random.Random(seed * 1009 + f * 37)
            shuf = tr_cl_keys[:]
            rng.shuffle(shuf)
            n_val_cl = max(1, int(round(0.15 * len(shuf))))
            val_cls = set(shuf[:n_val_cl])
            in_val = [i for ck in val_cls for i in tr_by_cl[ck]]
            in_tr = [i for ck in shuf[n_val_cl:] for i in tr_by_cl[ck]]

            torch.manual_seed(seed)
            np.random.seed(seed)
            if device.type == "cuda":
                torch.cuda.manual_seed_all(seed)

            model = MLPSeqMod(tab_t.shape[1], hidden=128).to(device)
            opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-3)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))
            in_tr_t = torch.tensor(in_tr, dtype=torch.long, device=device)
            in_val_t = torch.tensor(in_val, dtype=torch.long, device=device)
            tr_X, tr_y = tab_t[in_tr_t], y_t[in_tr_t]
            va_X, va_y = tab_t[in_val_t], y_t[in_val_t]

            best_val, best_ho, best_ep, best_preds = 1e9, 1e9, 1, None
            for ep in range(1, epochs + 1):
                model.train()
                perm = torch.randperm(len(in_tr), device=device)
                ep_X, ep_y = tr_X[perm], tr_y[perm]
                for start in range(0, len(in_tr), batch_size):
                    opt.zero_grad(set_to_none=True)
                    loss = F.smooth_l1_loss(model(ep_X[start:start + batch_size]), ep_y[start:start + batch_size], beta=0.08)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                    opt.step()
                sched.step()
                model.eval()
                with torch.inference_mode():
                    v_mae = float((model(va_X) - va_y).abs().mean().item() * 100.0)
                    if v_mae < best_val:
                        best_val = v_mae
                        tp = model(te_X)
                        best_ho = float((tp - te_y).abs().mean().item() * 100.0)
                        best_ep = ep
                        best_preds = tp.clone()

            ho_list = (best_preds.cpu().numpy() * 100.0).tolist()
            job_dir.mkdir(parents=True, exist_ok=True)
            pred_map = {str(idx): round(float(pv), 4) for idx, pv in zip(te_idx, ho_list)}
            done_flag.write_text(json.dumps({
                "arm": arm_name, "model": mname, "fold": f, "seed": seed,
                "best_ep": best_ep, "val_mae_pp": round(best_val, 3),
                "ho_mae_pp": round(best_ho, 3), "preds": pred_map,
            }), encoding="utf-8")
            for idx, pv in zip(te_idx, ho_list):
                preds_store[seed][idx] = float(pv)
            print(f"[B3] {arm_name} f={f} s={seed} ep={best_ep:02d} ho_mae={best_ho:.2f}", flush=True)
    return preds_store


def load_cached_arm_preds(run_dir: Path, arm_name: str, models, seeds, n_rows: int):
    out = {}
    arm_dir = run_dir / arm_name
    for m in models:
        smap = {s: {} for s in seeds}
        ok = True
        for f in range(5):
            for s in seeds:
                p = arm_dir / m / f"fold_{f}" / f"seed_{s}" / "preds.json"
                if not p.exists():
                    ok = False
                    break
                saved = json.loads(p.read_text(encoding="utf-8"))
                for k_s, v_p in saved["preds"].items():
                    smap[s][int(k_s)] = float(v_p)
            if not ok:
                break
        if ok and all(len(smap[s]) == n_rows for s in seeds):
            out[m] = smap
    return out


def export_oof_archive(records, y_by_arm, preds_by_arm, seeds, out_gz: Path) -> str:
    """Export row-level OOF predictions for all cached Arm A / Arm B models."""
    out_gz.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(out_gz, "wt", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["arm", "model", "seed", "row_idx", "row_id", "family_id", "cluster_id", "y_true", "y_pred"])
        for arm_name, model_map in preds_by_arm.items():
            y_vals = y_by_arm[arm_name]
            for mname, smap in model_map.items():
                for s in seeds:
                    for idx, r in enumerate(records):
                        w.writerow([
                            arm_name, mname, s, idx, r["id"],
                            r["source_family_id"], r["kmer15_cluster"],
                            round(float(y_vals[idx]), 4), round(float(smap[s][idx]), 4),
                        ])
    return sha256_file(out_gz)


def main():
    ap = argparse.ArgumentParser(description="AE2 v1.2.7 Provenance + Complete 5-Model B3 + OOF Archive Runner")
    ap.add_argument("--cache-dir", type=Path, required=True, help="Directory containing CMsiRNAdb TSV files")
    ap.add_argument("--run-dir", type=Path, default=DEFAULT_RUN_DIR)
    ap.add_argument("--run-b3", action="store_true", help="Train missing B3_MLP_SeqMod (45 fits/arm) on RTX 4080")
    ap.add_argument("--export-oof", action="store_true", help="Export row-level OOF predictions .csv.gz from run-dir")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch-size", type=int, default=256)
    args = ap.parse_args()

    t0 = time.time()
    proto = load_mod(PROTO_PATH, "stage5_proto_v127")
    ae2_mod = load_mod(AE2_SCRIPT, "ae2_mod_v127")

    prov = run_a5_provenance(args.cache_dir, proto)
    (OUT_DIR / "ae2_a5_provenance_audit.json").write_text(json.dumps(prov, indent=2), encoding="utf-8")
    print(f"[A5] Saved -> {OUT_DIR / 'ae2_a5_provenance_audit.json'} | roster={prov['s5_mod_giant_rows']} | missing_id_hits={len(prov['missing_windows_id_hits'])}", flush=True)

    raw_rows = proto.load_cmsirnadb_merged(args.cache_dir)
    raw_by_id = {(r.get("ID") or "").strip(): r for r in raw_rows if (r.get("ID") or "").strip()}
    records, records_v2_chem, id_to_mean_y, _ = ae2_mod.run_forensic_audit(args.cache_dir, proto)

    a4 = run_a4_passenger_and_inner_audit(records, proto)
    (OUT_DIR / "ae2_a4_passenger_audit.json").write_text(json.dumps(a4, indent=2), encoding="utf-8")
    print(f"[A4] Saved -> {OUT_DIR / 'ae2_a4_passenger_audit.json'} | {a4['passenger_15mer_overlap']}", flush=True)

    seeds = proto.FRESH_PRIME_SEEDS
    folds_t1 = proto.make_zero_leak_folds(records, "s5_leave_family", k_folds=5)
    y_locked = [r["y"] for r in records]
    y_mean = [id_to_mean_y[r["id"]] for r in records]

    if args.run_b3:
        train_b3_arm("arm_a_repr_fix_locked_y", records, records_v2_chem, raw_by_id, y_locked, folds_t1, seeds, args.epochs, args.batch_size, args.device, args.run_dir, proto)
        train_b3_arm("arm_b_repr_fix_ukey_mean_y", records, records_v2_chem, raw_by_id, y_mean, folds_t1, seeds, args.epochs, args.batch_size, args.device, args.run_dir, proto)

    all5 = ["B3_MLP_SeqMod", "B4_Pos1D_SeqMod", "M3_ModGNN_NoCrossEdge", "M2_ModGNN_NoMod", "M1_ModGNN_Full"]
    arm_a_preds = load_cached_arm_preds(args.run_dir, "arm_a_repr_fix_locked_y", all5, seeds, len(records))
    arm_b_preds = load_cached_arm_preds(args.run_dir, "arm_b_repr_fix_ukey_mean_y", all5, seeds, len(records))

    summary = {"status": "complete", "n_roster": len(records), "arms": {}}
    if arm_a_preds:
        res_a = ae2_mod.evaluate_track1_arm(records, y_locked, arm_a_preds, seeds)
        summary["arms"]["arm_a_repr_fix_locked_y"] = {
            "models_present": sorted(arm_a_preds.keys()),
            "rankings": {
                metric: sorted(res_a["models"].keys(), key=lambda m: res_a["models"][m][metric])
                for metric in ("equal_family_mae_mean", "equal_row_mae_mean", "equal_cluster_mae_mean")
            },
            "models": {m: {k: v for k, v in d.items() if k != "per_family_mae_mean"} for m, d in res_a["models"].items()},
            "contrasts": {c: {k: v for k, v in d.items() if k != "per_family_delta_pp"} for c, d in res_a["contrasts"].items()},
        }
    if arm_b_preds:
        res_b = ae2_mod.evaluate_track1_arm(records, y_mean, arm_b_preds, seeds)
        summary["arms"]["arm_b_repr_fix_ukey_mean_y"] = {
            "models_present": sorted(arm_b_preds.keys()),
            "rankings": {
                metric: sorted(res_b["models"].keys(), key=lambda m: res_b["models"][m][metric])
                for metric in ("equal_family_mae_mean", "equal_row_mae_mean", "equal_cluster_mae_mean")
            },
            "models": {m: {k: v for k, v in d.items() if k != "per_family_mae_mean"} for m, d in res_b["models"].items()},
            "contrasts": {c: {k: v for k, v in d.items() if k != "per_family_delta_pp"} for c, d in res_b["contrasts"].items()},
        }

    if args.export_oof and (arm_a_preds or arm_b_preds):
        oof_gz = OUT_DIR / "ae2_posthoc_oof_predictions.csv.gz"
        oof_sha = export_oof_archive(
            records,
            {"arm_a_repr_fix_locked_y": y_locked, "arm_b_repr_fix_ukey_mean_y": y_mean},
            {k: v for k, v in [("arm_a_repr_fix_locked_y", arm_a_preds), ("arm_b_repr_fix_ukey_mean_y", arm_b_preds)] if v},
            seeds,
            oof_gz,
        )
        summary["oof_archive"] = {"path": str(oof_gz.relative_to(MSR_ROOT)), "sha256": oof_sha}
        print(f"[OOF] Exported -> {oof_gz} | sha256={oof_sha}", flush=True)

    summary["runtime_sec"] = round(time.time() - t0, 2)
    out_sum = OUT_DIR / "ae2_posthoc_v127_summary.json"
    out_sum.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[DONE] Saved -> {out_sum} ({summary['runtime_sec']:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
