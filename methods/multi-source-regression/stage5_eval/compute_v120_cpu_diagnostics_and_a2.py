#!/usr/bin/env python3
"""Pure-CPU reproducibility script for v120_cpu_diagnostics_and_a2.json.

Recomputes from archived repository outputs only (no GPU required):
  1. Ridge 20-seed B_matched 95% t_19 confidence intervals (from
     exp1_controlled_audit_intervention.json and _seeds.csv).
  2. Track 1 nine paired per-seed contrasts for M1-B4 and M1-M3 (from
     stage5_oof_predictions.csv.gz).
  3. Post-hoc A2 Leverage-Bounded Empirical-Bayes (EB) specification curve
     across tau^2 in [0, inf] with DerSimonian-Laird moment estimates,
     simultaneous t_{8,0.9875} intervals, and 20,000-draw weighted
     family-bootstrap widths (holding tau^2 fixed at each grid point).

Usage:
    python3 methods/multi-source-regression/stage5_eval/compute_v120_cpu_diagnostics_and_a2.py [--out PATH]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t as student_t

SCRIPT_DIR = Path(__file__).resolve().parent
UNBLINDED = SCRIPT_DIR / "unblinded_out"
DEFAULT_OUT = SCRIPT_DIR / "v120_out" / "v120_cpu_diagnostics_and_a2.json"

T19_975 = float(student_t.ppf(0.975, 19))
T8_9875 = float(student_t.ppf(0.9875, 8))  # SAP Bonferroni-simultaneous 97.5% two-sided quantile


def compute_ridge_20seed_t19() -> dict:
    ridge = json.loads((SCRIPT_DIR / "exp1_controlled_audit_intervention.json").read_text(encoding="utf-8"))
    seeds = pd.read_csv(SCRIPT_DIR / "exp1_controlled_audit_intervention_seeds.csv")
    matched = seeds[seeds["arm"] == "Matched_removal_row"]
    out = {}
    for label, metric in [
        ("Family_Macro_MAE", "macro"),
        ("Row_Weighted_MAE", "row"),
        ("MedAE", "medae"),
    ]:
        col = f"delta_{metric}_b2_minus_b1"
        vals = matched[col].to_numpy(dtype=np.float64)
        purged = float(ridge["arm_purged"][col])
        mu = purged - float(vals.mean())
        sd = float(vals.std(ddof=1))
        n = int(len(vals))
        half = T19_975 * sd / np.sqrt(n)
        out[label] = {
            "n_seeds": n,
            "t19_975": round(T19_975, 6),
            "B_matched_mean": round(mu, 4),
            "sd": round(sd, 4),
            "ci95_lo": round(mu - half, 4),
            "ci95_hi": round(mu + half, 4),
        }
    return out


def compute_dl_tau2(fam_means: np.ndarray, n_g: np.ndarray, sigma2_w: float) -> float:
    """Dimensionless DerSimonian-Laird tau^2 = tau^2_raw / sigma^2_w."""
    v_g = sigma2_w / n_g
    w = 1.0 / v_g
    mu_fe = np.sum(w * fam_means) / np.sum(w)
    Q = float(np.sum(w * (fam_means - mu_fe) ** 2))
    df = len(n_g) - 1
    C = float(np.sum(w) - np.sum(w ** 2) / np.sum(w))
    tau2_raw = max(0.0, (Q - df) / C)
    return tau2_raw / sigma2_w


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()

    oof = pd.read_csv(
        UNBLINDED / "stage5_oof_predictions.csv.gz",
        usecols=["track", "seed", "model", "row_id", "family_id", "y_true", "y_pred"],
    )
    need_models = {"M1_ModGNN_Full", "B4_Pos1D_SeqMod", "M3_ModGNN_NoCrossEdge"}
    t1 = oof[(oof["track"] == "s5_leave_family") & (oof["model"].isin(need_models))].copy()
    t1["ae"] = (t1["y_pred"] - t1["y_true"]).abs()

    piv = t1.pivot(index=["seed", "row_id", "family_id"], columns="model", values="ae").reset_index()
    piv["d_b4"] = piv["M1_ModGNN_Full"] - piv["B4_Pos1D_SeqMod"]
    piv["d_m3"] = piv["M1_ModGNN_Full"] - piv["M3_ModGNN_NoCrossEdge"]

    seeds = sorted(piv["seed"].unique().tolist())
    fams = sorted(piv["family_id"].unique().tolist())
    G = len(fams)

    n_g = piv[piv["seed"] == seeds[0]].groupby("family_id").size().reindex(fams).to_numpy(dtype=np.float64)
    N_tot = float(n_g.sum())
    fam10_idx = fams.index("FAM_10")

    D_b4 = np.zeros((len(seeds), G), dtype=np.float64)
    D_m3 = np.zeros((len(seeds), G), dtype=np.float64)
    for si, s in enumerate(seeds):
        sub = piv[piv["seed"] == s]
        D_b4[si] = sub.groupby("family_id")["d_b4"].mean().reindex(fams).to_numpy()
        D_m3[si] = sub.groupby("family_id")["d_m3"].mean().reindex(fams).to_numpy()

    nine_seeds = [
        {"seed": int(s), "M1_minus_B4": round(float(D_b4[si].mean()), 4), "M1_minus_M3": round(float(D_m3[si].mean()), 4)}
        for si, s in enumerate(seeds)
    ]

    row_avg = piv.groupby(["row_id", "family_id"], as_index=False)[["d_b4", "d_m3"]].mean()

    def pooled_within_var(col: str) -> float:
        ss = 0.0
        dof = 0
        for _, grp in row_avg.groupby("family_id"):
            if len(grp) > 1:
                v = grp[col].to_numpy()
                ss += float(np.sum((v - v.mean()) ** 2))
                dof += len(v) - 1
        return ss / dof

    sig2_b4 = pooled_within_var("d_b4")
    sig2_m3 = pooled_within_var("d_m3")
    dl_b4 = compute_dl_tau2(D_b4.mean(axis=0), n_g, sig2_b4)
    dl_m3 = compute_dl_tau2(D_m3.mean(axis=0), n_g, sig2_m3)

    grid_specs = [
        ("0 (Equal-Row)", 0.0),
        ("0.0001", 0.0001),
        ("0.001", 0.001),
        ("0.005", 0.005),
        ("0.01", 0.01),
        (f"{dl_b4:.6f} [DL]", dl_b4),
        ("0.05", 0.05),
        ("0.1", 0.1),
        ("0.25", 0.25),
        ("0.5", 0.5),
        ("1", 1.0),
        ("5", 5.0),
        ("inf (Equal-Family)", float("inf")),
    ]

    rng = np.random.default_rng(20261224)
    boot_idx = rng.integers(0, G, size=(20000, G))
    d_b4_bar = D_b4.mean(axis=0)
    d_m3_bar = D_m3.mean(axis=0)

    grid_out = []
    for label, tau2 in grid_specs:
        if np.isinf(tau2):
            w = np.ones(G, dtype=np.float64)
        elif tau2 == 0.0:
            w = n_g.copy()
        else:
            w = 1.0 / (1.0 / n_g + tau2)
        s = w / w.sum()
        s10 = float(s[fam10_idx])
        lam10 = s10 / (n_g[fam10_idx] / N_tot)

        def sim_t8(D_mat):
            per_seed = D_mat @ s
            mu = float(per_seed.mean())
            sd = float(per_seed.std(ddof=1))
            half = T8_9875 * sd / np.sqrt(len(seeds))
            return mu, mu - half, mu + half

        m_b4, lo_b4, hi_b4 = sim_t8(D_b4)
        m_m3, lo_m3, hi_m3 = sim_t8(D_m3)

        w_boot = w[boot_idx]
        w_sum = w_boot.sum(axis=1)
        b_b4 = (w_boot * d_b4_bar[boot_idx]).sum(axis=1) / w_sum
        b_m3 = (w_boot * d_m3_bar[boot_idx]).sum(axis=1) / w_sum
        fw_b4 = float(np.quantile(b_b4, 0.975) - np.quantile(b_b4, 0.025))
        fw_m3 = float(np.quantile(b_m3, 0.975) - np.quantile(b_m3, 0.025))

        grid_out.append({
            "tau2": label,
            "s_FAM10_pct": round(100.0 * s10, 4),
            "Lambda_10": round(lam10, 2),
            "M1_B4": round(m_b4, 4),
            "M1_B4_t8_lo": round(lo_b4, 4),
            "M1_B4_t8_hi": round(hi_b4, 4),
            "FamBootW_B4": round(fw_b4, 3),
            "M1_M3": round(m_m3, 4),
            "M1_M3_t8_lo": round(lo_m3, 4),
            "M1_M3_t8_hi": round(hi_m3, 4),
            "FamBootW_M3": round(fw_m3, 3),
        })

    result = {
        "ridge_20seed_t19": compute_ridge_20seed_t19(),
        "nine_paired_seeds_track1": nine_seeds,
        "a2_eb_spec_curve": {
            "dl_b4": round(dl_b4, 6),
            "dl_m3": round(dl_m3, 6),
            "grid": grid_out,
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"[OK] Wrote {args.out} (dl_b4={dl_b4:.6f}, dl_m3={dl_m3:.6f})")


if __name__ == "__main__":
    main()
