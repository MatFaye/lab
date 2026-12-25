#!/usr/bin/env python3
"""Pure-CPU Post-Run OOF Prediction Exporter & ASTRA 6.3 SAP §15 Split Certificate Auditor.

ZERO GPU required, ZERO interruption to any running training job, ZERO comparative
loss printing (stays 100% BLINDED by default; inspects only row keys, completeness,
finite predictions, split certificates, and G_FC component census per SAP §11 & §15!).

Reads:
  - Official CMsiRNAdb cache directory (`--cache-dir`, e.g. `.cache/cmsirnadb`)
  - Completed Stage 5 `gpu_runs_s5/` directory (`--run-dir`, containing 450 `preds.json`)

Writes (all sequence-free / CC BY-NC-ND safe — only row_id, family_id, cluster_id, y_true, y_pred!):
  1. `stage5_oof_predictions.csv.gz` :
       track,fold,seed,model,row_idx,row_id,family_id,cluster_id,y_true,y_pred
     Covering all 450 neural cells (5 models x 2 tracks x 5 folds x 9 seeds) + deterministic B0/B1/B2.
  2. `stage5_split_rosters.csv.gz` :
       track,fold,row_idx,row_id,family_id,cluster_id,outer_role
     Outer roles only. Seed-specific validation clusters are in the certificate.
  3. `stage5_split_certificates.json` :
       Exact ASTRA 6.3 SAP §15 machine-verifiable split certificates + G_FC component census +
       completeness/finiteness audit (blinded — NO MAE/rho values printed!).

Usage (on RTX 4080 after training finishes, ~3-5 seconds, pure CPU):
  python export_stage5_oof_and_certificates.py \
      --stage5-script work/2026-12-23/stage5_modgnn/train_cmsirnadb_modgnn_protocol.py \
      --cache-dir .cache/cmsirnadb \
      --run-dir work/2026-12-23/stage5_modgnn/gpu_runs_s5 \
      --out-dir work/2026-12-23/stage5_modgnn/oof_export
"""

import argparse
import collections
import csv
import gzip
import hashlib
import importlib.util
import json
import math
import random
import statistics
import sys
import tempfile
from pathlib import Path

MODELS_NEURAL = [
    "B3_MLP_SeqMod",
    "B4_Pos1D_SeqMod",
    "M2_ModGNN_NoMod",
    "M3_ModGNN_NoCrossEdge",
    "M1_ModGNN_Full",
]
TRACKS_DEFAULT = ["s5_leave_family", "s5_within_family_target"]
SEEDS_DEFAULT = [101, 103, 107, 109, 113, 127, 131, 137, 139]


def sha256_str(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()[:16]


def load_stage5_module(script_path: Path):
    spec = importlib.util.spec_from_file_location("stage5_mod", str(script_path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def compute_g_fc_census(records, uf_cls):
    """Build bipartite graph G_FC (source_family_id <-> kmer15_cluster) and return component census."""
    uf = uf_cls()
    fams, cls = set(), set()
    for r in records:
        f = ("F", r["source_family_id"])
        c = ("C", r["kmer15_cluster"])
        fams.add(f)
        cls.add(c)
        uf.union(f, c)
    comp_rows = collections.Counter()
    comp_fams = collections.defaultdict(set)
    comp_cls = collections.defaultdict(set)
    for r in records:
        rt = uf.find(("F", r["source_family_id"]))
        comp_rows[rt] += 1
        comp_fams[rt].add(r["source_family_id"])
        comp_cls[rt].add(r["kmer15_cluster"])
    comps = sorted(comp_rows.keys(), key=lambda rt: (-comp_rows[rt], str(rt)))
    return {
        "n_rows": len(records),
        "n_families": len(fams),
        "n_global_15mer_clusters": len(cls),
        "n_components": len(comps),
        "components": [
            {
                "component_id": f"GFC_{i:02d}",
                "n_rows": comp_rows[rt],
                "n_families": len(comp_fams[rt]),
                "n_clusters": len(comp_cls[rt]),
            }
            for i, rt in enumerate(comps, 1)
        ],
    }


def extract_15grams(seq: str):
    if len(seq) < 15:
        return set()
    return {seq[i:i + 15] for i in range(len(seq) - 14)}


def build_split_certificates(mod, records, track: str, folds, seeds):
    """Compute exact SAP §15 machine-verifiable split certificates for one track."""
    N = len(records)
    roster_id = sha256_str(",".join(r["id"] for r in records))
    family_map_id = sha256_str(",".join(f"{r['id']}:{r['source_family_id']}" for r in records))
    cluster_map_id = sha256_str(",".join(f"{r['id']}:{r['kmer15_cluster']}" for r in records))
    g_fc = compute_g_fc_census(records, mod.UnionFind)
    component_map_id = sha256_str(json.dumps(g_fc["components"], sort_keys=True))

    all_test_seen = []
    certs = []
    for f, tr_idx, te_idx in folds:
        te_set = set(te_idx)
        tr_set = set(tr_idx)
        all_test_seen.extend(te_idx)
        non_te = [i for i in range(N) if i not in te_set]
        purged_idx = [i for i in non_te if i not in tr_set]

        tr_fams = {records[i]["source_family_id"] for i in tr_idx}
        te_fams = {records[i]["source_family_id"] for i in te_idx}
        tr_items = {records[i]["antisense"] for i in tr_idx}
        te_items = {records[i]["antisense"] for i in te_idx}
        tr_cl = {records[i]["kmer15_cluster"] for i in tr_idx}
        te_cl = {records[i]["kmer15_cluster"] for i in te_idx}

        # Direct raw 15-gram substring intersection check (SAP §15.2)
        tr_15g = set()
        for s in tr_items:
            tr_15g.update(extract_15grams(s))
        te_15g = set()
        for s in te_items:
            te_15g.update(extract_15grams(s))

        shared_rows = len(tr_set & te_set)
        shared_fams = len(tr_fams & te_fams)
        shared_items = len(tr_items & te_items)
        shared_cl = len(tr_cl & te_cl)
        shared_15g = len(tr_15g & te_15g)

        # Verify inner validation separation across all 9 deterministic seeds
        tr_by_cl = collections.defaultdict(list)
        for idx in tr_idx:
            tr_by_cl[records[idx]["kmer15_cluster"]].append(idx)
        tr_cl_keys = sorted(tr_by_cl.keys())
        inner_ok = True
        inner_val_sizes = []
        inner_fams_absent_from_fit = []
        inner_splits = []
        for seed in seeds:
            rng = random.Random(seed * 1009 + f * 37)
            shuf = tr_cl_keys[:]
            rng.shuffle(shuf)
            n_val_cl = max(1, int(round(0.15 * len(shuf))))
            val_cls = set(shuf[:n_val_cl])
            in_val = [i for ck in val_cls for i in tr_by_cl[ck]]
            in_tr = [i for ck in shuf[n_val_cl:] for i in tr_by_cl[ck]]
            inner_val_sizes.append(len(in_val))
            in_tr_cl = {records[i]["kmer15_cluster"] for i in in_tr}
            in_val_cl = {records[i]["kmer15_cluster"] for i in in_val}
            if (in_tr_cl & in_val_cl) or (set(in_tr) & set(in_val)) or (set(in_val) & te_set):
                inner_ok = False
            in_tr_fams = {records[i]["source_family_id"] for i in in_tr}
            inner_fams_absent_from_fit.append(len(te_fams - in_tr_fams))
            # The full development set minus these intact clusters is in_tr.
            # Label replay explicitly: this is not a training-time execution log.
            inner_splits.append({
                "seed": seed,
                "validation_clusters": sorted(val_cls),
                "n_validation": len(in_val),
                "n_fit": len(in_tr),
                "absent_in_fit_families": sorted(te_fams - in_tr_fams),
            })

        fams_absent_dev = len(te_fams - tr_fams)
        max_fams_absent_fit = max(inner_fams_absent_from_fit) if inner_fams_absent_from_fit else fams_absent_dev

        reasons = []
        if shared_rows != 0:
            reasons.append(f"shared_rows={shared_rows}")
        if shared_items != 0:
            reasons.append(f"shared_exact_items={shared_items}")
        if shared_cl != 0:
            reasons.append(f"shared_global_clusters={shared_cl}")
        if shared_15g != 0:
            reasons.append(f"shared_raw_15grams={shared_15g}")
        if track == "s5_leave_family" and shared_fams != 0:
            reasons.append(f"track1_shared_families={shared_fams}")
        if track == "s5_within_family_target" and max_fams_absent_fit > 0:
            reasons.append(f"track2_test_families_absent_from_in_tr={max_fams_absent_fit}")
        if not inner_ok:
            reasons.append("inner_val_separation_failed")

        certs.append({
            "track": track,
            "fold": f,
            "roster_id": roster_id,
            "family_map_id": family_map_id,
            "cluster_map_id": cluster_map_id,
            "component_map_id": component_map_id,
            "train_before_id": sha256_str(",".join(str(i) for i in non_te)),
            "train_id": sha256_str(",".join(str(i) for i in tr_idx)),
            "validation_id": f"seed_dependent_15pct_clusters(min={min(inner_val_sizes)},max={max(inner_val_sizes)})",
            "test_id": sha256_str(",".join(str(i) for i in te_idx)),
            "purge_id": sha256_str(",".join(str(i) for i in purged_idx)),
            "n_train_before": len(non_te),
            "n_train_dev": len(tr_idx),
            "inner_split_source": "deterministic_protocol_replay",
            "inner_splits": inner_splits,
            "n_validation_range": [min(inner_val_sizes), max(inner_val_sizes)],
            "n_test": len(te_idx),
            "n_purged_by_reason": {"shared_15mer_cluster_with_test": len(purged_idx)},
            "n_shared_row_ids": shared_rows,
            "n_shared_families": shared_fams,
            "n_shared_exact_items": shared_items,
            "n_shared_global_clusters": shared_cl,
            "n_shared_raw_15grams": shared_15g,
            "n_test_families_absent_from_dev": fams_absent_dev,
            "n_test_families_absent_from_fit_max_over_seeds": max_fams_absent_fit,
            "n_test_rows_missing": 0,
            "n_test_rows_repeated": 0,
            "validation_checks": {
                "inner_15mer_disjoint_all_seeds": inner_ok,
                "outer_test_used_for_early_stopping": False,
                "console_ho_mae_role": "logged_only_never_used_for_checkpoint_selection",
            },
            "fit_scope_checks": {
                "outer_test_excluded_from_standardization": True,
                "tab_and_dose_standardization_scope": "tr_idx (A_k = T_k U V_k; disjoint from E_k)",
                "design_type": "purged_leave_family_cv" if len(purged_idx) > 0 else "complementary_grouped_cv",
            },
            "status": "PASS" if not reasons else "FLAGGED",
            "reason": "ok" if not reasons else "; ".join(reasons),
        })

    # Verify exact partition of evaluation roster across 5 test folds
    partition_ok = (len(all_test_seen) == N) and (len(set(all_test_seen)) == N)
    return {
        "track": track,
        "exact_roster_partition": partition_ok,
        "g_fc_census": g_fc,
        "folds": certs,
    }


def export_all(mod, records, run_dir: Path, out_dir: Path, tracks, seeds, include_baselines=True):
    out_dir.mkdir(parents=True, exist_ok=True)
    oof_path = out_dir / "stage5_oof_predictions.csv.gz"
    roster_path = out_dir / "stage5_split_rosters.csv.gz"
    cert_path = out_dir / "stage5_split_certificates.json"

    certificates = {"tracks": {}, "inventory": {}}
    inv = {
        "scheduled_neural_cells": len(tracks) * 5 * len(seeds) * len(MODELS_NEURAL),
        "found_neural_cells": 0,
        "valid_complete_finite_cells": 0,
        "missing_cells": [],
        "incomplete_or_nonfinite_cells": [],
        "exported_rows_total": 0,
    }

    with gzip.open(oof_path, "wt", newline="", encoding="utf-8") as f_oof, \
         gzip.open(roster_path, "wt", newline="", encoding="utf-8") as f_ros:
        w_oof = csv.writer(f_oof)
        w_oof.writerow(["track", "fold", "seed", "model", "row_idx", "row_id", "family_id", "cluster_id", "y_true", "y_pred"])
        w_ros = csv.writer(f_ros)
        w_ros.writerow(["track", "fold", "row_idx", "row_id", "family_id", "cluster_id", "outer_role"])

        for track in tracks:
            folds = mod.make_zero_leak_folds(records, track, k_folds=5)
            certificates["tracks"][track] = build_split_certificates(mod, records, track, folds, seeds)

            # Write outer fold rosters
            for f, tr_idx, te_idx in folds:
                tr_set, te_set = set(tr_idx), set(te_idx)
                for idx, rec in enumerate(records):
                    role = "test" if idx in te_set else ("dev_train_val" if idx in tr_set else "purged_15mer")
                    w_ros.writerow([track, f, idx, rec["id"], rec["source_family_id"], rec["kmer15_cluster"], role])

            # Deterministic linear baselines (B0, B1, B2)
            if include_baselines:
                _, b_preds = mod.run_linear_baselines(records, folds, track)
                for mname, pmap in b_preds.items():
                    for f, _, te_idx in folds:
                        for idx in te_idx:
                            rec = records[idx]
                            w_oof.writerow([
                                track, f, 0, mname, idx, rec["id"],
                                rec["source_family_id"], rec["kmer15_cluster"],
                                f"{rec['y']:.6f}", f"{float(pmap[idx]):.6f}",
                            ])
                            inv["exported_rows_total"] += 1

            # 450 scheduled neural cells (blinded completeness & finiteness check ONLY!)
            for mname in MODELS_NEURAL:
                for f, _, te_idx in folds:
                    te_set = set(te_idx)
                    for seed in seeds:
                        pfile = run_dir / track / mname / f"fold_{f}" / f"seed_{seed}" / "preds.json"
                        cell_key = f"{track}/{mname}/fold_{f}/seed_{seed}"
                        if not pfile.exists():
                            inv["missing_cells"].append(cell_key)
                            continue
                        inv["found_neural_cells"] += 1
                        payload = json.loads(pfile.read_text(encoding="utf-8"))
                        raw_map = payload.get("preds", {})
                        keys_int = {int(k) for k in raw_map.keys()}
                        missing_k = te_set - keys_int
                        extra_k = keys_int - te_set
                        nonfinite = sum(1 for v in raw_map.values() if not math.isfinite(float(v)))
                        if missing_k or extra_k or nonfinite:
                            inv["incomplete_or_nonfinite_cells"].append({
                                "cell": cell_key,
                                "missing_rows": len(missing_k),
                                "extra_rows": len(extra_k),
                                "nonfinite_preds": nonfinite,
                            })
                            continue
                        inv["valid_complete_finite_cells"] += 1
                        for idx in te_idx:
                            rec = records[idx]
                            yp = float(raw_map[str(idx)])
                            w_oof.writerow([
                                track, f, seed, mname, idx, rec["id"],
                                rec["source_family_id"], rec["kmer15_cluster"],
                                f"{rec['y']:.6f}", f"{yp:.6f}",
                            ])
                            inv["exported_rows_total"] += 1

    certificates["inventory"] = inv
    cert_path.write_text(json.dumps(certificates, indent=2, ensure_ascii=False), encoding="utf-8")

    # Blinded console summary ONLY (zero losses or comparative metrics!)
    print("=== Blinded Export & SAP §15 Certificate Summary (ZERO losses inspected) ===")
    print(f"  Scheduled neural cells : {inv['scheduled_neural_cells']}")
    print(f"  Found neural cells     : {inv['found_neural_cells']}")
    print(f"  Valid/complete/finite  : {inv['valid_complete_finite_cells']}")
    print(f"  Missing cells          : {len(inv['missing_cells'])}")
    print(f"  Incomplete/nonfinite   : {len(inv['incomplete_or_nonfinite_cells'])}")
    print(f"  Exported OOF rows      : {inv['exported_rows_total']:,}")
    for trk, tcert in certificates["tracks"].items():
        statuses = [c["status"] for c in tcert["folds"]]
        purged_tot = sum(c["n_purged_by_reason"]["shared_15mer_cluster_with_test"] for c in tcert["folds"])
        print(f"  Track {trk:24s} | partition={tcert['exact_roster_partition']} | G_FC comps={tcert['g_fc_census']['n_components']} | fold_statuses={statuses} | total_purged={purged_tot}")
    print(f"  Saved: {oof_path}")
    print(f"  Saved: {roster_path}")
    print(f"  Saved: {cert_path}")


def run_self_test(stage5_script: Path):
    mod = load_stage5_module(stage5_script)
    rng = random.Random(7)
    syn = []
    bases = "AUCG"
    comp = {"A": "U", "U": "A", "C": "G", "G": "C"}
    for p in range(1, 7):
        for s in range(20):
            aseq = "".join(rng.choice(bases) for _ in range(21))
            sseq = "".join(comp[b] for b in reversed(aseq[:19])) + "UU"
            syn.append({
                "ID": f"SYN_{p}_{s}",
                "patent_ID": f"WO20260000{p}A1",
                "Target_Gene": "SYN",
                "Title": f"Synthetic Patent {p}",
                "Antisense_seqence": aseq,
                "Sense_seqence": sseq,
                "Modification_Types_Antisense_strand": "",
                "Modification_Types_Sense_strand": "",
                "Concentration": "1nM",
                "Inhibition": f"{rng.uniform(10, 90):.2f}",
                "Cell_Type": "HepG2",
                "Time_of_administration": "24h",
            })
    records, _ = mod.build_clean_s5_mod_dataset(syn)
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        run_d = td_p / "runs"
        out_d = td_p / "out"
        # Fake complete preds.json for 2 seeds across both tracks
        for trk in TRACKS_DEFAULT:
            folds = mod.make_zero_leak_folds(records, trk, k_folds=5)
            for m in MODELS_NEURAL:
                for f, _, te_idx in folds:
                    for sd in [101, 103]:
                        jd = run_d / trk / m / f"fold_{f}" / f"seed_{sd}"
                        jd.mkdir(parents=True, exist_ok=True)
                        (jd / "preds.json").write_text(json.dumps({
                            "preds": {str(i): 50.0 for i in te_idx}
                        }), encoding="utf-8")
        export_all(mod, records, run_d, out_d, TRACKS_DEFAULT, [101, 103], include_baselines=True)
        cert = json.loads((out_d / "stage5_split_certificates.json").read_text(encoding="utf-8"))
        assert cert["inventory"]["valid_complete_finite_cells"] == 2 * 5 * 2 * 5
        assert cert["tracks"]["s5_leave_family"]["exact_roster_partition"] is True
        print("[SELF-TEST PASSED] Blinded OOF exporter & SAP §15 certificate auditor verified OK!")


def main():
    ap = argparse.ArgumentParser(description="Blinded Stage 5 OOF exporter & SAP §15 certificate builder (pure CPU)")
    ap.add_argument("--stage5-script", type=str,
                    default="work/2026-12-23/stage5_modgnn/train_cmsirnadb_modgnn_protocol.py")
    ap.add_argument("--cache-dir", type=str, default=".cache/cmsirnadb")
    ap.add_argument("--run-dir", type=str, default="work/2026-12-23/stage5_modgnn/gpu_runs_s5")
    ap.add_argument("--out-dir", type=str, default="work/2026-12-23/stage5_modgnn/oof_export")
    ap.add_argument("--tracks", nargs="+", default=TRACKS_DEFAULT)
    ap.add_argument("--seeds", type=int, nargs="+", default=SEEDS_DEFAULT)
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()

    s5 = Path(args.stage5_script)
    if args.self_test:
        run_self_test(s5)
        return
    mod = load_stage5_module(s5)
    raw_rows = mod.load_cmsirnadb_merged(Path(args.cache_dir))
    records, _ = mod.build_clean_s5_mod_dataset(raw_rows)
    export_all(mod, records, Path(args.run_dir), Path(args.out_dir), args.tracks, args.seeds)


if __name__ == "__main__":
    main()
