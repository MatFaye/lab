#!/usr/bin/env python3
"""Pure-CPU Complete 43,078-Row CMsiRNAdb Audits (100% Blinded, Zero HBV Dependency):
  1. Real CMsiRNAdb PNPLA3 patent x dose bipartite topology extraction & 200-replicate
     Monte Carlo minimal-bridging identifiability recovery simulation (SAP §15 compliant:
     reports exact topology, reference constraint, measurement budget, replication, MC SE, P95).
  2. Stratified cross-patent duplicate audit distinguishing:
       - source pairs (patent pairs)
       - unique duplicate keys (across 4 explicit key definitions)
       - cross-patent row pairs
       - participating rows (out of 43,078)
     plus a dedicated forensic entry-level breakdown of CN116940681A <-> WO2023109935A1
     (and WO2023088427A1 <-> WO2023138663A1).
  3. Blinded SAP §15 G_FC component census & split certificates on real 31,139-row S5_mod
     (ZERO GPU outputs or test losses touched).
"""

import argparse
import collections
import csv
import importlib.util
import json
import math
import random
import re
import statistics
from pathlib import Path


def load_stage5_module(script_path: Path):
    spec = importlib.util.spec_from_file_location("stage5_mod", str(script_path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def solve_linear(A, b):
    n = len(b)
    M = [row[:] + [b[i]] for i, row in enumerate(A)]
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(M[r][col]))
        M[col], M[piv] = M[piv], M[col]
        diag = M[col][col]
        if abs(diag) < 1e-12:
            diag = 1e-12
        inv = 1.0 / diag
        for j in range(col, n + 1):
            M[col][j] *= inv
        for r in range(n):
            if r != col:
                f = M[r][col]
                if f != 0.0:
                    for j in range(col, n + 1):
                        M[r][j] -= f * M[col][j]
    return [M[i][n] for i in range(n)]


def fit_additive_model(obs, n_src, n_dose, lam=1e-4):
    """Fit y ~ alpha_s + beta_d with reference constraint alpha_0 = 0 (anchor patent 0)."""
    p = (n_src - 1) + n_dose
    XtX = [[0.0] * p for _ in range(p)]
    Xty = [0.0] * p
    for s, d, y in obs:
        idx_d = (n_src - 1) + d
        if s > 0:
            idx_s = s - 1
            XtX[idx_s][idx_s] += 1.0
            XtX[idx_s][idx_d] += 1.0
            XtX[idx_d][idx_s] += 1.0
            Xty[idx_s] += y
        XtX[idx_d][idx_d] += 1.0
        Xty[idx_d] += y
    for j in range(p):
        XtX[j][j] += lam
    w = solve_linear(XtX, Xty)
    return [0.0] + w[: n_src - 1], w[n_src - 1 :]


def bipartite_components(n_src, cell_counts):
    adj = {s: set() for s in range(n_src)}
    by_dose = collections.defaultdict(set)
    for (s, d) in cell_counts:
        by_dose[d].add(s)
    for srcs in by_dose.values():
        for a in srcs:
            for b in srcs:
                if a != b:
                    adj[a].add(b)
    seen, comps = set(), []
    for s in range(n_src):
        if s not in seen:
            comp, q = set(), [s]
            seen.add(s)
            while q:
                u = q.pop()
                comp.add(u)
                for v in adj[u]:
                    if v not in seen:
                        seen.add(v)
                        q.append(v)
            comps.append(sorted(comp))
    comps.sort(key=lambda c: (-len(c), c[0]))
    return comps


def run_pnpla3_real_bridging(raw_rows, mod, out_dir: Path, n_rep=200, seed=20261224):
    """Extract REAL PNPLA3 patent x norm_dose topology from 43,078-row CMsiRNAdb & run 200-rep MC."""
    # Extract all dosed PNPLA3 rows (matching run_cmsirnadb_full_spec_curve.py bipartite definition)
    pnpla3_edges = collections.Counter()
    pnpla3_molar_edges = collections.Counter()
    for r in raw_rows:
        if (r.get("Target_Gene") or "").strip().upper() != "PNPLA3":
            continue
        pid = (r.get("patent_ID") or "").strip()
        c_str, nm, is_molar = mod.norm_conc_nm(r.get("Concentration") or "")
        if pid and c_str:
            pnpla3_edges[(pid, c_str)] += 1
            if is_molar:
                pnpla3_molar_edges[(pid, c_str)] += 1

    # Analyze exact real topology (all dosed PNPLA3 rows: 8 patents, 10,200 obs, 2 components)
    patents = sorted({p for p, _ in pnpla3_edges})
    doses = sorted({d for _, d in pnpla3_edges})
    p2i = {p: i for i, p in enumerate(patents)}
    d2i = {d: i for i, d in enumerate(doses)}
    cell_counts = {(p2i[p], d2i[d]): cnt for (p, d), cnt in pnpla3_edges.items()}
    comps = bipartite_components(len(patents), cell_counts)

    # Sort patents so component 0's largest patent is anchor s=0 (alpha_0 = 0)
    comp0_p_cnt = collections.Counter()
    for (p, _), cnt in pnpla3_edges.items():
        if p2i[p] in comps[0]:
            comp0_p_cnt[p] += cnt
    anchor_pat = comp0_p_cnt.most_common(1)[0][0]
    patents_ordered = [anchor_pat] + [p for p in patents if p != anchor_pat]
    p2i = {p: i for i, p in enumerate(patents_ordered)}
    cell_counts = {(p2i[p], d2i[d]): cnt for (p, d), cnt in pnpla3_edges.items()}
    comps = bipartite_components(len(patents_ordered), cell_counts)

    # Identify exact real dose hubs in component 0 and component 1 for realistic bridging cells
    dose_obs_by_comp = [collections.Counter() for _ in comps]
    for (s, d), cnt in cell_counts.items():
        for ci, comp in enumerate(comps):
            if s in comp:
                dose_obs_by_comp[ci][d] += cnt
    hub_dose_c0 = dose_obs_by_comp[0].most_common(1)[0][0]
    hub_dose_c0_2 = dose_obs_by_comp[0].most_common(2)[-1][0] if len(dose_obs_by_comp[0]) >= 2 else hub_dose_c0
    hub_dose_c1 = dose_obs_by_comp[1].most_common(1)[0][0] if len(comps) > 1 else hub_dose_c0
    rep_src_c1 = comps[1][0] if len(comps) > 1 else 0
    rep_src_c1_2 = comps[1][1] if (len(comps) > 1 and len(comps[1]) > 1) else rep_src_c1

    # Bridging designs on the EXACT real PNPLA3 topology:
    #   - Min 1-cell bridge (K-1 = 1): test 1 patent from Comp 1 at Comp 0's top hub dose
    #   - Rec 4-cell bridge: link Comp 1 patents into Comp 0's top 2 hub doses + anchor patent at Comp 1's hub dose
    b_min1 = [(rep_src_c1, hub_dose_c0)]
    b_4cell = list(dict.fromkeys([
        (rep_src_c1, hub_dose_c0),
        (rep_src_c1, hub_dose_c0_2),
        (rep_src_c1_2, hub_dose_c0),
        (0, hub_dose_c1),
    ]))
    # Ensure bridge cells are genuinely unobserved in base topology
    b_min1 = [c for c in b_min1 if c not in cell_counts]
    b_4cell = [c for c in b_4cell if c not in cell_counts]

    # Use capped realistic per-cell replication (min(cnt, 25) to match real relative imbalance while staying fast)
    # AND also test uniform n_per_cell=12 sensitivity!
    def simulate(name, bridge_cells, bridge_batches, bridge_per_batch, use_real_counts=True):
        rng = random.Random(seed)
        n_src, n_dose = len(patents_ordered), len(doses)
        all_cells = dict(cell_counts)
        for c in bridge_cells:
            all_cells[c] = all_cells.get(c, 0) + bridge_batches * bridge_per_batch
        n_comps = len(bipartite_components(n_src, all_cells))
        a_errs, c_errs = [], []
        for _ in range(n_rep):
            alpha_true = [0.0] + [rng.uniform(-25.0, 25.0) for _ in range(n_src - 1)]
            beta_true = sorted([rng.uniform(10.0, 80.0) for _ in range(n_dose)])
            obs = []
            for (s, d), real_cnt in cell_counts.items():
                n_obs = max(3, min(real_cnt, 30)) if use_real_counts else 12
                for _k in range(n_obs):
                    obs.append((s, d, alpha_true[s] + beta_true[d] + rng.gauss(0.0, 6.0)))
            for s, d in bridge_cells:
                for _b in range(bridge_batches):
                    b_eff = rng.gauss(0.0, 4.0)
                    for _k in range(bridge_per_batch):
                        obs.append((s, d, alpha_true[s] + beta_true[d] + b_eff + rng.gauss(0.0, 4.0)))
            a_hat, b_hat = fit_additive_model(obs, n_src, n_dose)
            a_errs.append(statistics.mean(abs(a_hat[s] - alpha_true[s]) for s in range(1, n_src)))
            c_errs.append(statistics.mean(
                abs((a_hat[s] + b_hat[d]) - (alpha_true[s] + beta_true[d]))
                for s in range(n_src) for d in range(n_dose)
            ))
        a_mean = statistics.mean(a_errs)
        a_se = statistics.stdev(a_errs) / math.sqrt(n_rep)
        c_mean = statistics.mean(c_errs)
        c_se = statistics.stdev(c_errs) / math.sqrt(n_rep)
        a_s = sorted(a_errs)
        c_s = sorted(c_errs)
        return {
            "scenario": name,
            "topology": f"REAL CMsiRNAdb PNPLA3 ({n_src} patents x {n_dose} doses, {len(cell_counts)} observed cells, {sum(cell_counts.values())} obs)",
            "cell_sampling": "real_capped_3..30" if use_real_counts else "uniform_12_per_cell",
            "anchor_constraint": f"alpha[{anchor_pat}]=0",
            "n_components": n_comps,
            "bridge_cells": len(bridge_cells),
            "bridge_batches": bridge_batches if bridge_cells else 0,
            "bridge_total_obs": len(bridge_cells) * bridge_batches * bridge_per_batch,
            "n_rep": n_rep,
            "source_offset_mae_pp": round(a_mean, 3),
            "source_offset_mc_se_pp": round(a_se, 3),
            "source_offset_p95_pp": round(a_s[int(0.95 * (n_rep - 1))], 3),
            "counterfactual_mae_pp": round(c_mean, 3),
            "counterfactual_mc_se_pp": round(c_se, 3),
            "counterfactual_p95_pp": round(c_s[int(0.95 * (n_rep - 1))], 3),
        }

    scenarios = [
        simulate("PNPLA3_real_unbridged", [], 0, 0, True),
        simulate("PNPLA3_real_min1cell_1batch", b_min1, 1, 3, True),
        simulate("PNPLA3_real_min1cell_6batch", b_min1, 6, 3, True),
        simulate("PNPLA3_real_rec4cell_1batch", b_4cell, 1, 3, True),
        simulate("PNPLA3_real_rec4cell_6batch", b_4cell, 6, 3, True),
        simulate("PNPLA3_uniform12_unbridged", [], 0, 0, False),
        simulate("PNPLA3_uniform12_min1cell_1batch", b_min1, 1, 3, False),
        simulate("PNPLA3_uniform12_rec4cell_6batch", b_4cell, 6, 3, False),
    ]
    base_real = scenarios[0]["source_offset_mae_pp"]
    base_unif = scenarios[5]["source_offset_mae_pp"]
    for row in scenarios:
        ref = base_real if row["cell_sampling"].startswith("real") else base_unif
        row["offset_mae_reduction_pct"] = round(100.0 * (1.0 - row["source_offset_mae_pp"] / ref), 2)

    topo_detail = {
        "n_obs_total": sum(pnpla3_edges.values()),
        "n_obs_molar_only": sum(pnpla3_molar_edges.values()),
        "n_patents": len(patents_ordered),
        "n_doses": len(doses),
        "n_observed_cells": len(cell_counts),
        "anchor_patent": anchor_pat,
        "patents_by_component": [
            {
                "component": ci,
                "patents": [patents_ordered[s] for s in comp],
                "doses": sorted({doses[d] for (s, d) in cell_counts if s in comp}),
                "n_obs": sum(cnt for (s, d), cnt in cell_counts.items() if s in comp),
            }
            for ci, comp in enumerate(comps)
        ],
        "bridge_min1_cells": [(patents_ordered[s], doses[d]) for s, d in b_min1],
        "bridge_4cell_cells": [(patents_ordered[s], doses[d]) for s, d in b_4cell],
    }

    with (out_dir / "pnpla3_real_bridging_200rep_mc.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(scenarios[0].keys()))
        w.writeheader()
        w.writerows(scenarios)
    (out_dir / "pnpla3_real_topology_audit.json").write_text(
        json.dumps({"topology": topo_detail, "mc_results": scenarios}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return topo_detail, scenarios


def run_stratified_duplicate_audit(raw_rows, mod, out_dir: Path):
    """Exact stratified cross-patent duplicate counts (keys, row pairs, source pairs, affected rows)
    + forensic audit of CN116940681A <-> WO2023109935A1."""
    # Pre-parse all 43,078 rows cleanly
    parsed = []
    for idx, r in enumerate(raw_rows):
        pid = (r.get("patent_ID") or "").strip()
        aseq = mod.clean_seq(r.get("Antisense_seqence") or "")
        sseq = mod.clean_seq(r.get("Sense_seqence") or "")
        y = mod.parse_float(r.get("Inhibition"))
        y_r2 = round(y, 2) if y is not None else None
        c_str, nm, is_molar = mod.norm_conc_nm(r.get("Concentration") or "")
        mod_as = (r.get("Modification_Types_Antisense_strand") or r.get("Modifications_AntiSense_strand") or "").strip()
        mod_ss = (r.get("Modification_Types_Sense_strand") or r.get("Modifications_sense_strand") or "").strip()
        parsed.append({
            "idx": idx,
            "id": (r.get("ID") or "").strip(),
            "pid": pid,
            "gene": (r.get("Target_Gene") or "").strip(),
            "title": (r.get("Title") or "").strip(),
            "aseq": aseq,
            "sseq": sseq,
            "y": y,
            "y_r2": y_r2,
            "c_str": c_str or "",
            "is_molar": is_molar,
            "cell": (r.get("Cell_Type") or "").strip(),
            "time": (r.get("Time_of_administration") or "").strip(),
            "mod_as": mod_as,
            "mod_ss": mod_ss,
        })

    key_defs = [
        ("K1_exact_antisense", lambda x: x["aseq"] if (x["pid"] and len(x["aseq"]) >= 15) else None),
        ("K2_antisense_plus_inhib_r2", lambda x: (x["aseq"], x["y_r2"]) if (x["pid"] and len(x["aseq"]) >= 15 and x["y_r2"] is not None) else None),
        ("K3_duplex_seq_plus_inhib_r2", lambda x: (x["aseq"], x["sseq"], x["y_r2"]) if (x["pid"] and len(x["aseq"]) >= 15 and x["y_r2"] is not None) else None),
        ("K4_duplex_mod_conc_inhib_r2", lambda x: (x["aseq"], x["sseq"], x["mod_as"], x["mod_ss"], x["c_str"], x["y_r2"]) if (x["pid"] and len(x["aseq"]) >= 15 and x["y_r2"] is not None) else None),
    ]

    strat_rows = []
    for kname, kfn in key_defs:
        by_key = collections.defaultdict(list)
        eligible = 0
        for x in parsed:
            k = kfn(x)
            if k is not None:
                eligible += 1
                by_key[k].append(x)

        cross_keys = 0
        src_pairs = set()
        participating_row_ids = set()
        cross_row_pairs = 0
        participating_patents = set()
        for k, items in by_key.items():
            by_pid = collections.defaultdict(list)
            for it in items:
                by_pid[it["pid"]].append(it)
            if len(by_pid) >= 2:
                cross_keys += 1
                pids = sorted(by_pid.keys())
                for p in pids:
                    participating_patents.add(p)
                for it in items:
                    participating_row_ids.add(it["idx"])
                for i in range(len(pids)):
                    for j in range(i + 1, len(pids)):
                        src_pairs.add((pids[i], pids[j]))
                        cross_row_pairs += len(by_pid[pids[i]]) * len(by_pid[pids[j]])

        strat_rows.append({
            "key_definition": kname,
            "total_corpus_rows": len(parsed),
            "eligible_rows": eligible,
            "cross_patent_source_pairs": len(src_pairs),
            "participating_patents": len(participating_patents),
            "unique_duplicate_keys": cross_keys,
            "cross_patent_row_pairs": cross_row_pairs,
            "participating_rows": len(participating_row_ids),
            "participating_rows_pct": round(100.0 * len(participating_row_ids) / len(parsed), 2),
        })

    # Forensic deep-dive on CN116940681A <-> WO2023109935A1 (and WO2023088427A1 <-> WO2023138663A1)
    def inspect_pair(p1, p2):
        r1 = [x for x in parsed if x["pid"] == p1]
        r2 = [x for x in parsed if x["pid"] == p2]
        aseq1 = {x["aseq"] for x in r1 if len(x["aseq"]) >= 15}
        aseq2 = {x["aseq"] for x in r2 if len(x["aseq"]) >= 15}
        shared_aseq = aseq1 & aseq2

        # Key: (aseq, y_r2)
        sv1 = collections.Counter((x["aseq"], x["y_r2"]) for x in r1 if len(x["aseq"]) >= 15 and x["y_r2"] is not None)
        sv2 = collections.Counter((x["aseq"], x["y_r2"]) for x in r2 if len(x["aseq"]) >= 15 and x["y_r2"] is not None)
        shared_sv_keys = set(sv1.keys()) & set(sv2.keys())
        # Note how run_cmsirnadb_full_spec_curve.py computed pair_seqval!
        # Let's check exact row counts, unique keys, and raw (uncleaned) sequence overlap too!
        raw1 = {(raw_rows[x["idx"]].get("Antisense_seqence") or "").strip().upper() for x in r1}
        raw2 = {(raw_rows[x["idx"]].get("Antisense_seqence") or "").strip().upper() for x in r2}
        raw_sv1 = {( (raw_rows[x["idx"]].get("Antisense_seqence") or "").strip().upper(), x["y_r2"] ) for x in r1 if x["y_r2"] is not None}
        raw_sv2 = {( (raw_rows[x["idx"]].get("Antisense_seqence") or "").strip().upper(), x["y_r2"] ) for x in r2 if x["y_r2"] is not None}

        # Check empty/short antisense rows!
        empty_aseq1 = sum(1 for x in r1 if len(x["aseq"]) < 15)
        empty_aseq2 = sum(1 for x in r2 if len(x["aseq"]) < 15)
        y_overlap_empty = (
            {x["y_r2"] for x in r1 if len(x["aseq"]) < 15 and x["y_r2"] is not None}
            & {x["y_r2"] for x in r2 if len(x["aseq"]) < 15 and x["y_r2"] is not None}
        )

        # Full duplex + mod + conc + y match
        full1 = {(x["aseq"], x["sseq"], x["mod_as"], x["mod_ss"], x["c_str"], x["y_r2"]) for x in r1 if len(x["aseq"]) >= 15 and x["y_r2"] is not None}
        full2 = {(x["aseq"], x["sseq"], x["mod_as"], x["mod_ss"], x["c_str"], x["y_r2"]) for x in r2 if len(x["aseq"]) >= 15 and x["y_r2"] is not None}

        return {
            "pair": f"{p1} <-> {p2}",
            "p1_total_rows": len(r1),
            "p2_total_rows": len(r2),
            "p1_genes": sorted({x["gene"] for x in r1}),
            "p2_genes": sorted({x["gene"] for x in r2}),
            "p1_titles": sorted({x["title"][:80] for x in r1 if x["title"]})[:2],
            "p2_titles": sorted({x["title"][:80] for x in r2 if x["title"]})[:2],
            "p1_short_or_empty_aseq_rows": empty_aseq1,
            "p2_short_or_empty_aseq_rows": empty_aseq2,
            "shared_y_values_among_short_or_empty_aseq": len(y_overlap_empty),
            "shared_unique_clean_aseq_ge15": len(shared_aseq),
            "shared_unique_clean_aseq_plus_y_r2_keys": len(shared_sv_keys),
            "participating_rows_clean_aseq_ge15": sum(1 for x in r1 if x["aseq"] in shared_aseq) + sum(1 for x in r2 if x["aseq"] in shared_aseq),
            "participating_rows_clean_aseq_plus_y_r2": sum(1 for x in r1 if (x["aseq"], x["y_r2"]) in shared_sv_keys) + sum(1 for x in r2 if (x["aseq"], x["y_r2"]) in shared_sv_keys),
            "shared_raw_string_aseq_including_empty": len(raw1 & raw2),
            "shared_raw_string_aseq_plus_y_r2_including_empty": len(raw_sv1 & raw_sv2),
            "shared_full_duplex_mod_conc_y_keys": len(full1 & full2),
            "p1_conc_top5": collections.Counter(x["c_str"] for x in r1).most_common(5),
            "p2_conc_top5": collections.Counter(x["c_str"] for x in r2).most_common(5),
        }

    forensic = [
        inspect_pair("CN116940681A", "WO2023109935A1"),
        inspect_pair("WO2023088427A1", "WO2023138663A1"),
        inspect_pair("CN115176007A", "WO2022256395A1"),
    ]

    with (out_dir / "cmsirnadb_43078_duplicate_stratified.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(strat_rows[0].keys()))
        w.writeheader()
        w.writerows(strat_rows)
    (out_dir / "cmsirnadb_43078_duplicate_forensic.json").write_text(
        json.dumps({"stratified": strat_rows, "pair_forensics": forensic}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return strat_rows, forensic


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--stage5-script", default="work/2026-12-23/stage5_modgnn/train_cmsirnadb_modgnn_protocol.py")
    ap.add_argument("--exporter-script", required=True)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    mod = load_stage5_module(Path(args.stage5_script))
    exp = load_stage5_module(Path(args.exporter_script))

    raw_rows = mod.load_cmsirnadb_merged(Path(args.cache_dir))
    print(f"=== Loaded complete CMsiRNAdb: {len(raw_rows):,} unique IDs ===")

    topo, mc_rows = run_pnpla3_real_bridging(raw_rows, mod, out_dir)
    print("\n=== [2a] REAL CMsiRNAdb PNPLA3 Topology & 200-Rep MC Bridging ===")
    print(f"  Topology: {topo['n_patents']} patents x {topo['n_doses']} doses | {topo['n_observed_cells']} observed cells | {topo['n_obs_total']} total obs ({topo['n_obs_molar_only']} molar)")
    for c in topo["patents_by_component"]:
        print(f"    Comp {c['component']}: {len(c['patents'])} patents ({c['patents']}), {len(c['doses'])} doses, {c['n_obs']} obs")
    print(f"  Bridge min-1 cell : {topo['bridge_min1_cells']}")
    print(f"  Bridge 4-cell plan: {topo['bridge_4cell_cells']}")
    for r in mc_rows:
        print(
            f"  {r['scenario']:34s} | comps={r['n_components']} | {r['bridge_cells']}c×{r['bridge_batches']}b ({r['bridge_total_obs']:2d} obs) "
            f"| OffMAE={r['source_offset_mae_pp']:5.2f}±{r['source_offset_mc_se_pp']:.2f} (P95={r['source_offset_p95_pp']:5.2f}, -{r['offset_mae_reduction_pct']:5.1f}%) "
            f"| CF_MAE={r['counterfactual_mae_pp']:5.2f}±{r['counterfactual_mc_se_pp']:.2f}"
        )

    strat, forensic = run_stratified_duplicate_audit(raw_rows, mod, out_dir)
    print("\n=== [2b] Complete 43,078-Row CMsiRNAdb Stratified Cross-Patent Duplicates ===")
    for s in strat:
        print(
            f"  {s['key_definition']:28s} | pairs={s['cross_patent_source_pairs']:2d} | patents={s['participating_patents']:2d} "
            f"| unique_keys={s['unique_duplicate_keys']:3d} | row_pairs={s['cross_patent_row_pairs']:5d} "
            f"| rows={s['participating_rows']:4d} ({s['participating_rows_pct']:4.2f}%)"
        )
    print("\n=== Forensic Pair Deep-Dive ===")
    for fr in forensic:
        print(json.dumps(fr, indent=2, ensure_ascii=False))

    # [Bonus] Blinded SAP §15 split certificates on real 31,139-row S5_mod (ZERO GPU outputs touched!)
    records, audit = mod.build_clean_s5_mod_dataset(raw_rows)
    pre_certs = {}
    for trk in ["s5_leave_family", "s5_within_family_target"]:
        folds = mod.make_zero_leak_folds(records, trk, k_folds=5)
        pre_certs[trk] = exp.build_split_certificates(mod, records, trk, folds, mod.FRESH_PRIME_SEEDS)
    (out_dir / "pre_unblinding_real_s5mod_split_certificates.json").write_text(
        json.dumps({"corpus_audit": audit, "tracks": pre_certs}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print("\n=== [Bonus] Blinded Pre-Unblinding SAP §15 Split Certificates on Real 31,139-Row S5_mod ===")
    for trk, tc in pre_certs.items():
        print(f"  Track {trk:24s} | partition={tc['exact_roster_partition']} | G_FC comps={tc['g_fc_census']['n_components']}")
        for fc in tc["folds"]:
            print(
                f"    fold={fc['fold']} | status={fc['status']:7s} | before={fc['n_train_before']:5d} dev={fc['n_train_dev']:5d} "
                f"purged={fc['n_purged_by_reason']['shared_15mer_cluster_with_test']:4d} test={fc['n_test']:4d} "
                f"| sh_row={fc['n_shared_row_ids']} sh_fam={fc['n_shared_families']} sh_item={fc['n_shared_exact_items']} "
                f"sh_cl={fc['n_shared_global_clusters']} sh_15g={fc['n_shared_raw_15grams']} "
                f"| absent_dev={fc['n_test_families_absent_from_dev']} absent_fit_max={fc['n_test_families_absent_from_fit_max_over_seeds']} | {fc['reason']}"
            )


if __name__ == "__main__":
    main()
