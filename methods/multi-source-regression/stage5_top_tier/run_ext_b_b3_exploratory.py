#!/usr/bin/env python3
"""Post-Hoc Exploratory B3_MLP_SeqMod Transfer to Zenodo v4 siRBench (outside SAP §12).

Zero-tuning, portable reproduction script (no hard-coded machine paths):
  1. Loads CMsiRNAdb S5_mod and Track 1 leave-family-out splits via train_cmsirnadb_modgnn_protocol.py.
  2. Trains all 45 Track 1 B3_MLP_SeqMod fits (5 folds x 9 prime seeds, 18,049 params, identical
     SmoothL1/AdamW/cosine hyperparameters) and audits Benchmark A reproduction fidelity against
     the locked 450-run archive (Equal-Family 22.580 pp, Equal-Row 24.137 pp).
  3. Extracts exact 72-d unmodified tabular features via proto.extract_tabular_features on
     authoritative Zenodo v4 siRBench (doi:10.5281/zenodo.23457018, N=4,098; 4,094 strictly
     15-mer-disjoint rows) and evaluates all 45 frozen checkpoints with zero-shot concordance
     (A_h, tau_b) and 15-mer cluster-blocked 5-fold L1 recalibration.
  4. Writes methods/multi-source-regression/stage5_eval/v120_out/ext_b_b3_exploratory.json.

Usage:
    python3 methods/multi-source-regression/stage5_top_tier/run_ext_b_b3_exploratory.py \
        --cache-dir /path/to/cmsirnadb_tsv_dir \
        --sirbench-csv /path/to/records_features.csv
"""
from __future__ import annotations

import argparse
import importlib.util
import io
import json
import sys
import time
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import torch

SCRIPT_DIR = Path(__file__).resolve().parent
MSR_ROOT = SCRIPT_DIR.parent
PROTO_PATH = SCRIPT_DIR / "train_cmsirnadb_modgnn_protocol.py"
EXT_PATH = SCRIPT_DIR / "run_top_tier_4080_extensions.py"
DEFAULT_OUT_JSON = MSR_ROOT / "stage5_eval" / "v120_out" / "ext_b_b3_exploratory.json"
ZENODO_DOI_URL = "https://doi.org/10.5281/zenodo.23457018"


def load_mod(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def fetch_zenodo_v4_sirbench(work_dir: Path, local_csv: Path | None = None) -> Path:
    if local_csv and local_csv.exists():
        return local_csv
    dest = work_dir / "records_features.csv"
    if dest.exists() and dest.stat().st_size > 100_000:
        return dest

    req_doi = urllib.request.Request(
        ZENODO_DOI_URL,
        headers={"User-Agent": "Mozilla/5.0 (compatible; siRBench-Audit)"},
    )
    with urllib.request.urlopen(req_doi, timeout=30) as resp:
        final_url = resp.geturl().rstrip("/")
    api_url = final_url.replace("/records/", "/api/records/")
    req_api = urllib.request.Request(
        api_url,
        headers={"User-Agent": "Mozilla/5.0 (compatible; siRBench-Audit)"},
    )
    with urllib.request.urlopen(req_api, timeout=30) as resp:
        meta = json.loads(resp.read().decode("utf-8"))

    zip_url = next(
        (f["links"]["self"] for f in meta.get("files", []) if f.get("key", "").lower().endswith(".zip")),
        None,
    )
    if not zip_url:
        raise RuntimeError(f"No .zip archive found in Zenodo record for {ZENODO_DOI_URL}")

    req2 = urllib.request.Request(zip_url, headers={"User-Agent": "Mozilla/5.0 (compatible; siRBench-Audit)"})
    with urllib.request.urlopen(req2, timeout=300) as resp2:
        zbytes = resp2.read()

    with zipfile.ZipFile(io.BytesIO(zbytes)) as zf:
        matches = [n for n in zf.namelist() if n.endswith("corrected-v1/records_features.csv")]
        if not matches:
            matches = [n for n in zf.namelist() if n.endswith("records_features.csv")]
        if not matches:
            raise RuntimeError("records_features.csv not found in Zenodo v4 archive")
        dest.write_bytes(zf.read(matches[0]))
    return dest


def main():
    ap = argparse.ArgumentParser(description="Post-hoc exploratory B3_MLP_SeqMod transfer to Zenodo v4 siRBench")
    ap.add_argument("--cache-dir", type=Path, required=True, help="Directory containing CMsiRNA_data_update.tsv")
    ap.add_argument("--sirbench-csv", type=Path, default=None, help="Path to Zenodo v4 corrected-v1/records_features.csv")
    ap.add_argument("--work-dir", type=Path, default=Path("/tmp/b3_extb_isolated"), help="Checkpoint & cache scratch dir")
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

    raw_rows = proto.load_cmsirnadb_merged(args.cache_dir)
    records, _audit = proto.build_clean_s5_mod_dataset(raw_rows)
    folds_t1 = proto.make_zero_leak_folds(records, "s5_leave_family", k_folds=5)
    tensors, ctors = ext.build_torch_models_and_tensors(records, proto, device)
    seeds = proto.FRESH_PRIME_SEEDS

    mname = "B3_MLP_SeqMod"
    ckpt_root = args.work_dir / "ckpts" / mname
    oof_preds = {s: {} for s in seeds}

    for f, tr_idx, te_idx in folds_t1:
        for s in seeds:
            cpath = ckpt_root / f"fold_{f}" / f"seed_{s}" / "best.pt"
            ppath = ckpt_root / f"fold_{f}" / f"seed_{s}" / "preds.json"
            if cpath.exists() and ppath.exists():
                saved = json.loads(ppath.read_text(encoding="utf-8"))
                for k_s, pv in saved["preds"].items():
                    oof_preds[s][int(k_s)] = float(pv)
                continue
            pmap, _ho_mae, _ep = ext.train_one_job(
                mname, ctors[mname], records, tr_idx, te_idx, f, s,
                tensors, device, epochs=40, batch_size=256,
                save_ckpt_path=cpath, save_preds_path=ppath,
            )
            for k_s, pv in pmap.items():
                oof_preds[s][int(k_s)] = float(pv)

    all_idx = sorted(oof_preds[seeds[0]].keys())
    fams = sorted({records[i]["source_family_id"] for i in all_idx})
    fam_rows = {g: [i for i in all_idx if records[i]["source_family_id"] == g] for g in fams}
    seed_ef_maes, seed_er_maes = [], []
    for s in seeds:
        errs = {i: abs(oof_preds[s][i] - records[i]["y"]) for i in all_idx}
        seed_ef_maes.append(float(np.mean([np.mean([errs[i] for i in fam_rows[g]]) for g in fams])))
        seed_er_maes.append(float(np.mean(list(errs.values()))))

    sb_path = fetch_zenodo_v4_sirbench(args.work_dir, args.sirbench_csv)
    sirb_rows = ext.load_sirbench_records(sb_path, proto)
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

    tab_b_list = []
    for r in sirb_rows:
        dummy_row = {"Antisense_seqence": r["antisense"], "Sense_seqence": r["sense"]}
        _, sm_vec = proto.extract_tabular_features(dummy_row, r["as_chem"], r["ss_chem"], 0.0)
        tab_b_list.append(sm_vec)
    tab_b_raw = torch.from_numpy(np.asarray(tab_b_list, dtype=np.float32)).to(device)

    preds_45 = []
    model = ctors[mname]().to(device)
    dummy_xg = torch.empty((0,), device=device)
    for f in range(5):
        for s in seeds:
            ck = torch.load(ckpt_root / f"fold_{f}" / f"seed_{s}" / "best.pt", map_location=device, weights_only=False)
            model.load_state_dict(ck["state_dict"])
            model.eval()
            t_norm = (tab_b_raw - ck["tab_mu"].to(device)) / ck["tab_sd"].to(device)
            with torch.no_grad():
                pr = model(t_norm, dummy_xg, dummy_xg, dummy_xg, dummy_xg)
                preds_45.append(pr.detach().cpu().numpy() * 100.0)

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
            "locked_archive_ef_mae": 22.580,
            "equal_row_mae_mean": round(float(np.mean(seed_er_maes)), 4),
            "equal_row_mae_sd": round(float(np.std(seed_er_maes, ddof=1)), 4),
            "locked_archive_er_mae": 24.137,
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
    print(f"[DONE in {out['runtime_sec']}s] Wrote {args.out_json}")


if __name__ == "__main__":
    main()
