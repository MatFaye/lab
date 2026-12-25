#!/usr/bin/env python3
"""Post-Hoc Exploratory M3_ModGNN_NoCrossEdge Transfer to Zenodo v4 siRBench (outside SAP §12).

Zero-tuning, portable reproduction script (no hard-coded machine paths):
  1. Loads CMsiRNAdb S5_mod and Track 1 leave-family-out splits via train_cmsirnadb_modgnn_protocol.py.
  2. Trains all 45 Track 1 M3_ModGNN_NoCrossEdge fits (5 folds x 9 prime seeds, 56,194 active params,
     identical SmoothL1/AdamW/cosine hyperparameters) and audits Benchmark A reproduction fidelity
     against the locked 450-run archive (Equal-Family 23.544 pp, Equal-Row 24.692 pp).
  3. Builds unmodified duplex graph tensors for authoritative Zenodo v4 siRBench
     (doi:10.5281/zenodo.23457018, N=4,098; 4,094 strictly 15-mer-disjoint rows) and evaluates all
     45 frozen checkpoints with zero-shot concordance (A_h, tau_b) and 15-mer cluster-blocked
     5-fold L1 recalibration.
  4. Writes methods/multi-source-regression/stage5_eval/v120_out/ext_b_m3_exploratory.json.

Usage:
    python3 methods/multi-source-regression/stage5_top_tier/run_ext_b_m3_exploratory.py \
        --cache-dir /tmp/cmsirnadb_cache \
        --sirbench-csv /Users/fanylee/Downloads/sirbench_v4_records_features.csv
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

SCRIPT_DIR = Path(__file__).resolve().parent
MSR_ROOT = SCRIPT_DIR.parent
PROTO_PATH = SCRIPT_DIR / "train_cmsirnadb_modgnn_protocol.py"
EXT_PATH = SCRIPT_DIR / "run_top_tier_4080_extensions.py"
DEFAULT_OUT_JSON = MSR_ROOT / "stage5_eval" / "v120_out" / "ext_b_m3_exploratory.json"


def load_mod(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main():
    import tempfile

    ap = argparse.ArgumentParser(description="Post-hoc exploratory M3_ModGNN_NoCrossEdge transfer to Zenodo v4 siRBench")
    ap.add_argument("--cache-dir", type=Path, required=True, help="Directory containing CMsiRNA_data_update.tsv")
    ap.add_argument("--sirbench-csv", type=Path, required=True, help="Path to Zenodo v4 corrected-v1/records_features.csv")
    ap.add_argument("--work-dir", type=Path, default=Path(tempfile.gettempdir()) / "m3_extb_isolated", help="Checkpoint scratch dir")
    ap.add_argument("--out-json", type=Path, default=DEFAULT_OUT_JSON, help="Destination JSON path")
    ap.add_argument("--device", type=str, default="auto", help="cuda:0, mps, cpu, or auto")
    args = ap.parse_args()

    t_start = time.time()
    args.work_dir.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(MSR_ROOT / "sap_evaluator" / "src"))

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
    print(f"[M3 Post-Hoc ExtB] Using device={device}", flush=True)

    raw_rows = proto.load_cmsirnadb_merged(args.cache_dir)
    records, _audit = proto.build_clean_s5_mod_dataset(raw_rows)
    folds_t1 = proto.make_zero_leak_folds(records, "s5_leave_family", k_folds=5)
    tensors, ctors = ext.build_torch_models_and_tensors(records, proto, device)
    seeds = proto.FRESH_PRIME_SEEDS

    mname = "M3_ModGNN_NoCrossEdge"
    ckpt_root = args.work_dir / "ckpts" / mname
    oof_preds = {s: {} for s in seeds}
    total = len(folds_t1) * len(seeds)
    done = 0
    times = []

    for f, tr_idx, te_idx in folds_t1:
        for s in seeds:
            done += 1
            cpath = ckpt_root / f"fold_{f}" / f"seed_{s}" / "best.pt"
            ppath = ckpt_root / f"fold_{f}" / f"seed_{s}" / "preds.json"
            if cpath.exists() and ppath.exists():
                saved = json.loads(ppath.read_text(encoding="utf-8"))
                for k_s, pv in saved["preds"].items():
                    oof_preds[s][int(k_s)] = float(pv)
                print(f"[M3 {done:2d}/{total}] SKIP f={f} s={s} ho_mae={saved['ho_mae_pp']:.2f}", flush=True)
                continue
            t0 = time.time()
            pmap, ho_mae, ep = ext.train_one_job(
                mname, ctors[mname], records, tr_idx, te_idx, f, s,
                tensors, device, epochs=40, batch_size=256,
                save_ckpt_path=cpath, save_preds_path=ppath,
            )
            for k_s, pv in pmap.items():
                oof_preds[s][int(k_s)] = float(pv)
            dt = time.time() - t0
            times.append(dt)
            eta = (total - done) * (sum(times[-6:]) / len(times[-6:])) / 60.0
            print(f"[M3 {done:2d}/{total}] ETA {eta:4.1f}m | f={f} s={s} ep={ep:02d} ho_mae={ho_mae:5.2f} ({dt:.1f}s)", flush=True)

    all_idx = sorted(oof_preds[seeds[0]].keys())
    fams = sorted({records[i]["source_family_id"] for i in all_idx})
    fam_rows = {g: [i for i in all_idx if records[i]["source_family_id"] == g] for g in fams}
    seed_ef_maes, seed_er_maes = [], []
    for s in seeds:
        errs = {i: abs(oof_preds[s][i] - records[i]["y"]) for i in all_idx}
        seed_ef_maes.append(float(np.mean([np.mean([errs[i] for i in fam_rows[g]]) for g in fams])))
        seed_er_maes.append(float(np.mean(list(errs.values()))))

    print(
        f"\n[M3 Benchmark A Audit] Equal-Family={np.mean(seed_ef_maes):.3f} +/- {np.std(seed_ef_maes, ddof=1):.3f} pp "
        f"(locked archive: 23.544 +/- 0.448 pp)\n"
        f"[M3 Benchmark A Audit] Equal-Row   ={np.mean(seed_er_maes):.3f} +/- {np.std(seed_er_maes, ddof=1):.3f} pp "
        f"(locked archive: 24.692 pp)\n",
        flush=True,
    )

    sirb_rows = ext.load_sirbench_records(args.sirbench_csv, proto)
    Nb = len(sirb_rows)
    cm_15mers = {
        r["antisense"][pos:pos + 15]
        for r in records
        for pos in range(max(0, len(r["antisense"]) - 14))
    }
    disjoint_idx = [
        i for i, r in enumerate(sirb_rows)
        if not any(r["antisense"][pos:pos + 15] in cm_15mers for pos in range(max(0, len(r["antisense"]) - 14)))
    ]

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

    preds_45 = []
    model = ctors[mname]().to(device)
    for f in range(5):
        for s in seeds:
            ck = torch.load(ckpt_root / f"fold_{f}" / f"seed_{s}" / "best.pt", map_location=device, weights_only=False)
            model.load_state_dict(ck["state_dict"])
            model.eval()
            d_norm = (dose_b_raw - ck["dose_mu"].to(device)) / ck["dose_sd"].to(device)
            with torch.no_grad():
                out_chunks = []
                for st_i in range(0, Nb, 512):
                    ed_i = min(st_i + 512, Nb)
                    pr = model(tab_dummy[st_i:ed_i], Xb_t[st_i:ed_i], ab_t[st_i:ed_i], mb_t[st_i:ed_i], d_norm[st_i:ed_i])
                    out_chunks.append(pr.detach().cpu().numpy() * 100.0)
                preds_45.append(np.concatenate(out_chunks, axis=0))

    res_disj = ext.score_sirbench_predictions([sirb_rows[i] for i in disjoint_idx], [p[disjoint_idx] for p in preds_45], "15mer_disjoint_strict")
    res_all = ext.score_sirbench_predictions(sirb_rows, preds_45, "all_rows")

    out = {
        "model": mname,
        "status": "post_hoc_exploratory_outside_SAP_sec12",
        "device": str(device),
        "n_cm_rows": len(records),
        "benchmark_a_repro": {
            "equal_family_mae_mean": round(float(np.mean(seed_ef_maes)), 4),
            "equal_family_mae_sd": round(float(np.std(seed_ef_maes, ddof=1)), 4),
            "locked_archive_ef_mae": 23.544,
            "equal_row_mae_mean": round(float(np.mean(seed_er_maes)), 4),
            "equal_row_mae_sd": round(float(np.std(seed_er_maes, ddof=1)), 4),
            "locked_archive_er_mae": 24.692,
        },
        "sirbench_n_total": Nb,
        "sirbench_n_disjoint": len(disjoint_idx),
        "sirbench_n_overlap": Nb - len(disjoint_idx),
        "15mer_disjoint_strict": res_disj,
        "all_rows": res_all,
        "runtime_sec": round(time.time() - t_start, 2),
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[DONE in {out['runtime_sec']}s] Wrote {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
