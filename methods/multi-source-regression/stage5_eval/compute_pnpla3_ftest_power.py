"""Rejection rates (alpha = 0.05) of the weighted cycle-space F test of Theorem 4 on the
200-replicate equal-budget bridging simulation behind Table 3 (CPU only; no model training).

Step 1  Re-run run_part_2b_pnpla3 from run_exp2_graph_resistance_and_s0s2_support.py unchanged,
        wrapping its additive fit so that every simulated data set is scored as it is fitted,
        and require the regenerated scenario table to equal the archived
        pnpla3_resistance_and_cycle_mc.csv (the source of Table 3) byte for byte.
Step 2  On those same data sets (non-additivity eta on every cell, as in Table 3) compute
        F_W = ||Q_W W^{1/2} ybar||^2 / (q s_p^2) with W = diag(n_e) and compare it with
        F_{q, N-E; 0.95}.
Step 3  Regenerate the identical random stream with eta kept only on the bridging cells (all draws
        unchanged, interaction draws masked) to test Corollary 1. The regenerator must first
        reproduce every captured all-cell data set exactly (SHA-256 of each replicate).

Bridging cells are simulated with a batch random effect, whereas the original cells have i.i.d.
errors, so Theorem 4's homoscedastic assumption holds only approximately in designs with bridging
cells; the reported size and power are therefore empirical.

Usage:
    python stage5_eval/compute_pnpla3_ftest_power.py --cache-dir /path/to/cmsirnadb_cache
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import importlib.util
import json
import math
import random
import statistics
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
try:
    from scipy.stats import chi2 as chi2_dist
    from scipy.stats import f as f_dist
except ImportError:  # pragma: no cover - pure-Python fallback when scipy is absent
    chi2_dist = None
    f_dist = None


def _reg_lower_gamma(a: float, x: float) -> float:
    if x <= 0.0:
        return 0.0
    if x < a + 1.0:
        ap, s, term = a, 1.0 / a, 1.0 / a
        for _ in range(400):
            ap += 1.0
            term *= x / ap
            s += term
            if abs(term) < abs(s) * 1e-15:
                break
        return s * math.exp(-x + a * math.log(x) - math.lgamma(a))
    b, c, d = x + 1.0 - a, 1e30, 1.0 / (x + 1.0 - a)
    h = d
    for i in range(1, 400):
        an = -i * (i - a)
        b += 2.0
        d = an * d + b
        if abs(d) < 1e-30:
            d = 1e-30
        c = b + an / c
        if abs(c) < 1e-30:
            c = 1e-30
        d = 1.0 / d
        del_v = d * c
        h *= del_v
        if abs(del_v - 1.0) < 1e-15:
            break
    return 1.0 - math.exp(-x + a * math.log(x) - math.lgamma(a)) * h


def _betacf(a: float, b: float, x: float) -> float:
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c, d = 1.0, 1.0 - qab * x / qap
    if abs(d) < 1e-30:
        d = 1e-30
    d = 1.0 / d
    h = d
    for m in range(1, 400):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        c = 1.0 + aa / c
        d = 1.0 / (d if abs(d) >= 1e-30 else 1e-30)
        h *= d * (c if abs(c) >= 1e-30 else 1e-30)
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        c = 1.0 + aa / c
        d = 1.0 / (d if abs(d) >= 1e-30 else 1e-30)
        del_v = d * (c if abs(c) >= 1e-30 else 1e-30)
        h *= del_v
        if abs(del_v - 1.0) < 1e-15:
            break
    return h


def _reg_inc_beta(a: float, b: float, x: float) -> float:
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    bt = math.exp(math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
                  + a * math.log(x) + b * math.log(1.0 - x))
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def _chi2_ppf(prob: float, df: int) -> float:
    if chi2_dist is not None:
        return float(chi2_dist.ppf(prob, df))
    lo, hi = 0.0, max(50.0, df * 5.0)
    while _reg_lower_gamma(df / 2.0, hi / 2.0) < prob:
        hi *= 2.0
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        if _reg_lower_gamma(df / 2.0, mid / 2.0) < prob:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _f_ppf(prob: float, d1: int, d2: int) -> float:
    if f_dist is not None:
        return float(f_dist.ppf(prob, d1, d2))
    lo, hi = 0.0, 10.0
    while _reg_inc_beta(d1 / 2.0, d2 / 2.0, (d1 * hi) / (d1 * hi + d2)) < prob:
        hi *= 2.0
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        if _reg_inc_beta(d1 / 2.0, d2 / 2.0, (d1 * mid) / (d1 * mid + d2)) < prob:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)

ROOT = Path(__file__).resolve().parents[1]
EXP2 = ROOT / "stage5_eval" / "run_exp2_graph_resistance_and_s0s2_support.py"
PROTOCOL = ROOT / "stage5_top_tier" / "train_cmsirnadb_modgnn_protocol.py"
ARCHIVED = ROOT / "stage5_eval" / "pnpla3_resistance_and_cycle_mc.csv"
OUT = ROOT / "stage5_eval" / "v120_out" / "pnpla3_ftest_rejection_rates.json"
TABLE3 = ["Unbridged_q8_0obs", "Span_Hub_q8_1c6b_18obs", "Span_Periph_q8_1c6b_18obs",
          "CyclePlus1_q9_2c3b_18obs", "CyclePlus2_q10_3c2b_18obs"]
SIGMAS = [0.0, 3.0, 6.0]
ALPHA = 0.05
SEED = 20261224
N_REP = 200
# Data-generating constants of run_part_2b_pnpla3 (asserted against its source below).
SIGMA_OBS, SIGMA_BATCH, SIGMA_REP, REPS_PER_BATCH = 6.0, 4.0, 4.0, 3


def load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def fingerprint(obs) -> str:
    return hashlib.sha256(repr(obs).encode()).hexdigest()


def f_statistic(obs, n_src: int, n_dose: int):
    """Theorem 4 statistic on one simulated data set of (source, condition, y) triples."""
    groups = collections.defaultdict(list)
    for s, d, y in obs:
        groups[(s, d)].append(y)
    cells = sorted(groups)
    n = np.array([len(groups[c]) for c in cells], dtype=float)
    ybar = np.array([np.mean(groups[c]) for c in cells])
    within = float(sum(((np.asarray(groups[c]) - m) ** 2).sum() for c, m in zip(cells, ybar)))
    B = np.zeros((len(cells), n_src + n_dose))
    for e, (s, d) in enumerate(cells):
        B[e, s], B[e, n_src + d] = 1.0, -1.0
    A = np.sqrt(n)[:, None] * B                      # W^{1/2} B
    z = np.sqrt(n) * ybar                            # W^{1/2} ybar
    coef, *_ = np.linalg.lstsq(A, z, rcond=None)
    rss = float(((z - A @ coef) ** 2).sum())         # ||Q_W W^{1/2} ybar||^2
    q = len(cells) - np.linalg.matrix_rank(A)
    df2 = int(n.sum()) - len(cells)
    return (rss / q) / (within / df2), int(q), df2, int(n.sum()), len(cells)




def gls_chi2_statistic(obs, n_src: int, n_dose: int, bridge_cells):
    """Post-hoc batch-aware GLS statistic T_GLS ~ chi^2_q under the known simulation null.

    Original cells have i.i.d. variance SIGMA_OBS^2 = 36 -> V_e = 36 / n_e.
    Bridging cells have b_batches batches of REPS_PER_BATCH=3 with SIGMA_BATCH=4, SIGMA_REP=4
    -> Var(ybar_e) = (16 + 16/3) / b_batches = 64 / n_e.
    """
    bset = set(bridge_cells)
    groups = collections.defaultdict(list)
    for s, d, y in obs:
        groups[(s, d)].append(y)
    cells = sorted(groups)
    n = np.array([len(groups[c]) for c in cells], dtype=float)
    ybar = np.array([np.mean(groups[c]) for c in cells])
    var_e = np.array([
        ((SIGMA_BATCH ** 2 * REPS_PER_BATCH + SIGMA_REP ** 2) if c in bset else (SIGMA_OBS ** 2)) / ne
        for c, ne in zip(cells, n)
    ], dtype=float)
    inv_sd = 1.0 / np.sqrt(var_e)
    B = np.zeros((len(cells), n_src + n_dose))
    for e, (s, d) in enumerate(cells):
        B[e, s], B[e, n_src + d] = 1.0, -1.0
    A = inv_sd[:, None] * B
    z = inv_sd * ybar
    coef, *_ = np.linalg.lstsq(A, z, rcond=None)
    t_gls = float(((z - A @ coef) ** 2).sum())
    q = len(cells) - np.linalg.matrix_rank(A)
    return t_gls, int(q)


def setup(raw_rows, mod):
    """Rebuild the PNPLA3 source x condition graph exactly as run_part_2b_pnpla3 does."""
    edges = collections.Counter()
    for r in raw_rows:
        if (r.get("Target_Gene") or "").strip().upper() != "PNPLA3":
            continue
        pid = (r.get("patent_ID") or "").strip()
        c_str, _nm, _is_m = mod.norm_conc_nm(r.get("Concentration") or "")
        if pid and c_str:
            edges[(pid, c_str)] += 1
    sources = sorted({p for p, _ in edges})
    conds = sorted({d for _, d in edges})
    p2i = {p: i for i, p in enumerate(sources)}
    d2i = {d: i for i, d in enumerate(conds)}
    counts = {(p2i[p], d2i[d]): c for (p, d), c in edges.items()}
    comps = EXP2_MOD.bipartite_components_idx(len(sources), counts.keys())
    comp0 = collections.Counter()
    for (p, _), c in edges.items():
        if p2i[p] in comps[0]:
            comp0[p] += c
    anchor = comp0.most_common(1)[0][0]
    ordered = [anchor] + [p for p in sources if p != anchor]
    p2i = {p: i for i, p in enumerate(ordered)}
    counts = {(p2i[p], d2i[d]): c for (p, d), c in edges.items()}
    comps = EXP2_MOD.bipartite_components_idx(len(ordered), counts.keys())
    n_src, n_dose = len(ordered), len(conds)
    s_obs, s_deg = collections.Counter(), collections.Counter()
    d_obs = [collections.Counter() for _ in comps]
    d_deg = [collections.Counter() for _ in comps]
    for (s, d), c in counts.items():
        s_obs[s] += c
        s_deg[s] += 1
        for ci, comp in enumerate(comps):
            if s in comp:
                d_obs[ci][d] += c
                d_deg[ci][d] += 1
    hub_d0_1 = d_obs[0].most_common(1)[0][0]
    hub_d0_2 = d_obs[0].most_common(2)[-1][0]
    periph_d0 = min(d_obs[0].keys(), key=lambda d: (d_deg[0][d], d_obs[0][d]))
    hub_d1 = d_obs[1].most_common(1)[0][0]
    c1 = sorted(comps[1], key=lambda s: (-s_deg[s], -s_obs[s], s))
    bridges = {
        "Unbridged_q8_0obs": ([], 0),
        "Span_Hub_q8_1c6b_18obs": ([(c1[0], hub_d0_1)], 6),
        "Span_Periph_q8_1c6b_18obs": ([(c1[-1], periph_d0)], 6),
        "CyclePlus1_q9_2c3b_18obs": ([(c1[0], hub_d0_1), (c1[1], hub_d0_2)], 3),
        "CyclePlus2_q10_3c2b_18obs": ([(c1[0], hub_d0_1), (c1[1], hub_d0_2), (0, hub_d1)], 2),
    }
    return counts, n_src, n_dose, bridges


def simulate(counts, n_src, n_dose, b_cells, b_batches, sigma_int, eta_on):
    """Yield replicate data sets with the exact random-draw order of run_part_2b_pnpla3.

    eta_on='all' reproduces Table 3; eta_on='bridge' draws the same interaction values but
    keeps them only on the bridging cells.
    """
    rng = random.Random(SEED)
    for _ in range(N_REP):
        alpha = [0.0] + [rng.uniform(-25.0, 25.0) for _ in range(n_src - 1)]
        beta = sorted([rng.uniform(10.0, 80.0) for _ in range(n_dose)])
        gamma = {}
        if sigma_int > 0.0:
            for s in range(n_src):
                for d in range(n_dose):
                    gamma[(s, d)] = rng.gauss(0.0, sigma_int)
        if eta_on == "bridge":
            gamma = {c: g for c, g in gamma.items() if c in b_cells}
        obs = []
        for (s, d), real in counts.items():
            g = gamma.get((s, d), 0.0)
            for _k in range(max(3, min(real, 30))):
                obs.append((s, d, alpha[s] + beta[d] + g + rng.gauss(0.0, SIGMA_OBS)))
        for (s, d) in b_cells:
            g = gamma.get((s, d), 0.0)
            for _b in range(b_batches):
                b_eff = rng.gauss(0.0, SIGMA_BATCH)
                for _k in range(REPS_PER_BATCH):
                    obs.append((s, d, alpha[s] + beta[d] + g + b_eff + rng.gauss(0.0, SIGMA_REP)))
        yield obs


def main() -> None:
    global EXP2_MOD
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()

    EXP2_MOD = load(EXP2, "exp2")
    mod = load(PROTOCOL, "protocol")
    source = EXP2.read_text(encoding="utf-8")
    for const in ("SIGMA_OBS = 6.0", "SIGMA_BATCH = 4.0", "SIGMA_REP = 4.0", "REPS_PER_BATCH = 3",
                  f"seed={SEED}"):
        assert const in source, f"data-generating constant changed: {const}"
    raw_rows = mod.load_cmsirnadb_merged(args.cache_dir)

    # Step 1: original code path, each data set scored and fingerprinted as it is fitted.
    scored = []
    original_fit = EXP2_MOD.fit_additive_ols

    def scoring_fit(obs, n_src, n_dose, lam=1e-4):
        scored.append((fingerprint(obs), *f_statistic(obs, n_src, n_dose)))
        return original_fit(obs, n_src, n_dose, lam)

    EXP2_MOD.fit_additive_ols = scoring_fit
    with TemporaryDirectory() as tmp:
        _meta, results = EXP2_MOD.run_part_2b_pnpla3(raw_rows, mod, Path(tmp), n_rep=N_REP, seed=SEED)
        regenerated = (Path(tmp) / ARCHIVED.name).read_bytes()
    EXP2_MOD.fit_additive_ols = original_fit
    if regenerated != ARCHIVED.read_bytes():
        raise SystemExit(f"Regenerated scenario table differs from {ARCHIVED.name}; stream not reproduced")
    order = [(r["design"], r["sigma_int_pp"]) for r in results]
    assert len(scored) == len(order) * N_REP
    by_key = {key: scored[i * N_REP:(i + 1) * N_REP] for i, key in enumerate(order)}
    print(f"step 1  {ARCHIVED.name} regenerated byte-for-byte ({len(results)} scenario rows, "
          f"{len(scored)} simulated data sets)")

    # Steps 2-3: rejection rates on the Table 3 designs.
    counts, n_src, n_dose, bridges = setup(raw_rows, mod)
    designs = []
    for name in TABLE3:
        b_cells, b_batches = bridges[name]
        entry = {"design": name, "bridge_cells": len(b_cells), "batches_per_bridge_cell": b_batches,
                 "bridge_cells_have_batch_random_effect": bool(b_cells), "rates": {}}
        for eta_on in ("all", "bridge"):
            if eta_on == "bridge" and not b_cells:
                entry["rates"]["bridge_only_eta"] = None
                continue
            rates = {}
            for sigma in SIGMAS:
                if eta_on == "all":
                    stats = by_key[(name, sigma)]
                else:
                    stats = [(fingerprint(o), *f_statistic(o, n_src, n_dose))
                             for o in simulate(counts, n_src, n_dose, b_cells, b_batches, sigma, "bridge")]
                    # Validate the regenerator on the captured all-cell stream first.
                    check = [fingerprint(o) for o in
                             simulate(counts, n_src, n_dose, b_cells, b_batches, sigma, "all")]
                    if check != [s[0] for s in by_key[(name, sigma)]]:
                        raise SystemExit(f"Regenerator does not reproduce {name} sigma={sigma}")
                _, _, q, df2, n_obs, n_cells = stats[0]
                assert all(s[2:] == (q, df2, n_obs, n_cells) for s in stats)
                crit = _f_ppf(1 - ALPHA, q, df2)
                k = sum(s[1] > crit for s in stats)
                rates[f"{sigma:g}"] = {"rejections": int(k), "rate": k / N_REP,
                                       "mcse": math.sqrt((k / N_REP) * (1 - k / N_REP) / N_REP)}
            entry.update(E=n_cells, q=q, N=n_obs, df_within=df2, critical_F=round(crit, 6))
            entry["rates"]["all_cell_eta" if eta_on == "all" else "bridge_only_eta"] = rates
        designs.append(entry)
        r_all = entry["rates"]["all_cell_eta"]
        r_br = entry["rates"]["bridge_only_eta"]
        print(f"{name:28s} q={entry['q']:2d} N-E={entry['df_within']:4d}  all-cell eta: "
              + " / ".join(f"{r_all[k]['rate']:.3f}" for k in ("0", "3", "6"))
              + ("  bridge-only eta: " + " / ".join(f"{r_br[k]['rate']:.3f}" for k in ("3", "6"))
                 if r_br else ""))
    print("step 3  regenerator reproduced every captured all-cell data set (SHA-256)")

    # Step 4 (post-hoc simulation sensitivity): exact batch-aware GLS chi-square test
    gls_designs = []
    for name in TABLE3:
        b_cells, b_batches = bridges[name]
        g_entry = {"design": name, "bridge_cells": len(b_cells), "rates": {}}
        for eta_on in ("all", "bridge"):
            if eta_on == "bridge" and not b_cells:
                g_entry["rates"]["bridge_only_eta"] = None
                continue
            rates = {}
            for sigma in SIGMAS:
                g_stats = [gls_chi2_statistic(o, n_src, n_dose, b_cells)
                           for o in simulate(counts, n_src, n_dose, b_cells, b_batches, sigma, eta_on)]
                q_g = g_stats[0][1]
                crit_g = _chi2_ppf(1 - ALPHA, q_g)
                k = sum(t_val > crit_g for t_val, _ in g_stats)
                rates[f"{sigma:g}"] = {"rejections": int(k), "rate": k / N_REP,
                                       "mcse": math.sqrt((k / N_REP) * (1 - k / N_REP) / N_REP)}
            g_entry.update(q=q_g, critical_chi2=round(crit_g, 6))
            g_entry["rates"]["all_cell_eta" if eta_on == "all" else "bridge_only_eta"] = rates
        gls_designs.append(g_entry)
        ga = g_entry["rates"]["all_cell_eta"]
        gb = g_entry["rates"]["bridge_only_eta"]
        print(f"[GLS] {name:28s} q={g_entry['q']:2d}  size={ga['0']['rate']:.3f}  all: "
              + " / ".join(f"{ga[k]['rate']:.3f}" for k in ("3", "6"))
              + ("  bridge: " + " / ".join(f"{gb[k]['rate']:.3f}" for k in ("3", "6"))
                 if gb else ""))

    out = {
        "description": "Empirical alpha = 0.05 rejection rates of the weighted cycle-space F test "
                       "(Theorem 4) on the 200-replicate equal-budget bridging simulation of Table 3.",
        "statistic": "F_W = ||Q_W W^{1/2} ybar||^2 / (q s_p^2), W = diag(n_e), "
                     "reject if F_W > F_{q, N-E; 0.95}",
        "alpha": ALPHA,
        "n_rep": N_REP,
        "seed": SEED,
        "source_stream": {
            "script": "stage5_eval/run_exp2_graph_resistance_and_s0s2_support.py",
            "function": "run_part_2b_pnpla3",
            "archived_table": f"stage5_eval/{ARCHIVED.name}",
            "regenerated_byte_for_byte": True,
            "raw_rows_loaded": len(raw_rows),
        },
        "eta_alternatives": {
            "all_cell_eta": "eta_ij ~ N(0, sigma_int^2) on every cell, as in Table 3",
            "bridge_only_eta": "the same draws kept only on the bridging cells (Corollary 1)",
        },
        "assumption_note": "Bridging cells carry a batch random effect (SD 4 pp, 3 replicates per "
                           "batch, replicate SD 4 pp) while original cells have i.i.d. errors "
                           "(SD 6 pp), so Theorem 4 holds only approximately in designs with "
                           "bridging cells; rates are empirical.",
        "designs": designs,
        "gls_batch_aware_sensitivity": {
            "description": "Post-hoc simulation sensitivity using exact known Gaussian cell-mean variances "
                           "V_e = 36/n_e (original cells) and V_e = 64/n_e (batched bridging cells); "
                           "T_GLS = min_phi sum_e (ybar_e - b_e^T phi)^2 / V_e ~ chi^2_q under H0.",
            "alpha": ALPHA,
            "designs": gls_designs,
        },
    }
    args.out.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print("wrote", args.out)


if __name__ == "__main__":
    main()
