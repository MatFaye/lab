#!/usr/bin/env python3
"""Post-unblinding zero-GPU diagnostics required by ASTRA 6.3 review:
1. Four-interval forest plot (Confirmatory paired t_8, Seed-only boot, Family-only boot, Crossed boot)
2. Family-level log(n_g) vs d_g 3-panel scatter + exact Cov_G(n_g, d_g)/n_bar verification + LOFO diagnostics
3. Track 2 full panel, fitting-supported test rows by fold and seed, and common-weight cross-track results.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
from collections import defaultdict
from math import isfinite
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import track2_support as t2s
from export_stage5_oof_and_certificates import MODELS_NEURAL, SEEDS_DEFAULT

T_CRIT_975 = 2.75152360  # t_{8, 0.9875}
MARGIN = 0.50

CONTRASTS = [
    ("M1_minus_B4", "M1_ModGNN_Full", "B4_Pos1D_SeqMod", True),
    ("M1_minus_M3", "M1_ModGNN_Full", "M3_ModGNN_NoCrossEdge", True),
    ("M1_minus_B3", "M1_ModGNN_Full", "B3_MLP_SeqMod", False),
    ("M1_minus_M2", "M1_ModGNN_Full", "M2_ModGNN_NoMod", False),
    ("B4_minus_B3", "B4_Pos1D_SeqMod", "B3_MLP_SeqMod", False),
]


def open_text(path: Path):
    return gzip.open(path, "rt", encoding="utf-8") if path.suffix == ".gz" else open(path, "r", encoding="utf-8")


def load_oof(oof_path: Path, seeds=SEEDS_DEFAULT, models=MODELS_NEURAL, *, split_csv=None):
    # Preserve row identity so a Track 2 support mask can also be applied to
    # the corresponding Track 1 rows, whose outer fold assignments differ.
    data = defaultdict(lambda: defaultdict(lambda: defaultdict(lambda: defaultdict(list))))
    rosters = {t2s.T1: {}, t2s.T2: {}}
    seen = defaultdict(set)
    with open_text(oof_path) as f:
        for r in csv.DictReader(f):
            tr, m, seed, idx = r["track"], r["model"], int(r["seed"]), int(r["row_idx"])
            row = t2s.Row(r["row_id"], r["family_id"], r["cluster_id"], float(r["y_true"]), int(r["fold"]))
            err = abs(row.y - float(r["y_pred"]))
            t2s.require(isfinite(err) and row.row_id and row.family and row.cluster, "Invalid OOF record")
            t2s.require(rosters[tr].setdefault(idx, row) == row, "Conflicting OOF metadata")
            key = (tr, m, seed)
            t2s.require(idx not in seen[key], "Duplicate OOF row")
            seen[key].add(idx)
            data[tr][m][seed][row.family].append((row.cluster, err, idx))
    for track, roster in rosters.items():
        t2s.require(roster and {r.fold for r in roster.values()} == set(range(5)), "Missing folds")
        for model in models:
            t2s.require(set(data[track][model]) == set(seeds), "Incomplete or unexpected seed roster")
            for seed in seeds:
                t2s.require(len(seen[track, model, seed]) == len(roster), "Missing neural OOF rows")
    t1, t2 = rosters[t2s.T1], rosters[t2s.T2]
    t2s.require(t1.keys() == t2.keys(), "Track rosters differ")
    for i, r in t1.items():
        s = t2[i]
        t2s.require((r.row_id, r.family, r.cluster, r.y) == (s.row_id, s.family, s.cluster, s.y),
                    "Track pairing mismatch")
    if split_csv is not None:
        verify_outer_roles(split_csv, rosters)
    return data, t2


def verify_outer_roles(path, rosters):
    """Require one consistent outer assignment per row, track and fold."""
    seen = set()
    held_clusters = defaultdict(set)
    for track, roster in rosters.items():
        for row in roster.values():
            held_clusters[track, row.fold].add(row.cluster)
    with open_text(path) as stream:
        for r in csv.DictReader(stream):
            tr, fold, idx = r["track"], int(r["fold"]), int(r["row_idx"])
            key = tr, fold, idx
            t2s.require(fold in range(5) and key not in seen, "Invalid fold or duplicate roster key")
            seen.add(key)
            row = rosters[tr][idx]
            t2s.require((row.row_id, row.family, row.cluster) ==
                        (r["row_id"], r["family_id"], r["cluster_id"]), "Split metadata mismatch")
            role = "test" if fold == row.fold else (
                "purged_15mer" if row.cluster in held_clusters[tr, fold] else "dev_train_val")
            t2s.require(role == r["outer_role"], "Split assignment mismatch")
    t2s.require(len(seen) == 5 * sum(map(len, rosters.values())), "Incomplete split roster")



def family_seed_matrix(track_data, m_a: str, m_b: str) -> Tuple[List[str], List[int], np.ndarray, np.ndarray]:
    seeds = sorted(set(track_data[m_a].keys()) & set(track_data[m_b].keys()))
    fams = sorted(track_data[m_a][seeds[0]].keys())
    G, S = len(fams), len(seeds)
    D = np.zeros((G, S), dtype=np.float64)
    n_g = np.zeros(G, dtype=np.float64)
    for gi, fam in enumerate(fams):
        n_g[gi] = len(track_data[m_a][seeds[0]][fam])
        for si, sd in enumerate(seeds):
            ea = np.fromiter((e for _, e, _ in track_data[m_a][sd][fam]), dtype=np.float64)
            eb = np.fromiter((e for _, e, _ in track_data[m_b][sd][fam]), dtype=np.float64)
            D[gi, si] = float(np.mean(ea - eb))
    return fams, seeds, D, n_g


def bootstrap_4intervals(D: np.ndarray, n_boot: int, rng: np.random.Generator) -> Dict[str, Tuple[float, float]]:
    G, S = D.shape
    seed_means = D.mean(axis=0)  # (S,)
    mean_val = float(seed_means.mean())
    sd_val = float(seed_means.std(ddof=1))
    half = T_CRIT_975 * sd_val / np.sqrt(S)
    t_ci = (mean_val - half, mean_val + half)

    # Seed-only bootstrap
    s_idx = rng.integers(0, S, size=(n_boot, S))
    s_boot = seed_means[s_idx].mean(axis=1)
    seed_ci = (float(np.quantile(s_boot, 0.025)), float(np.quantile(s_boot, 0.975)))

    # Family-only bootstrap
    fam_means = D.mean(axis=1)  # (G,)
    g_idx = rng.integers(0, G, size=(n_boot, G))
    f_boot = fam_means[g_idx].mean(axis=1)
    fam_ci = (float(np.quantile(f_boot, 0.025)), float(np.quantile(f_boot, 0.975)))

    # Crossed family x seed bootstrap
    c_boot = np.empty(n_boot, dtype=np.float64)
    batch = 2000
    for start in range(0, n_boot, batch):
        end = min(start + batch, n_boot)
        b = end - start
        gi = rng.integers(0, G, size=(b, G))
        si = rng.integers(0, S, size=(b, S))
        # D[gi[:, :, None], si[:, None, :]] -> (b, G, S)
        c_boot[start:end] = D[gi[:, :, None], si[:, None, :]].mean(axis=(1, 2))
    crossed_ci = (float(np.quantile(c_boot, 0.025)), float(np.quantile(c_boot, 0.975)))

    return {
        "mean": mean_val,
        "sd": sd_val,
        "t8_sim95": t_ci,
        "seed_boot95": seed_ci,
        "family_boot95": fam_ci,
        "crossed_boot95": crossed_ci,
    }


def plot_forest(results: Dict[str, dict], out_png: Path):
    labels = [c[0].replace("_minus_", " − ") + (" *" if c[3] else "") for c in CONTRASTS]
    fig, ax = plt.subplots(figsize=(8.2, 5.2), dpi=300)
    styles = [
        ("t8_sim95", "Confirmatory paired $t_8$ (sim. 95%)", "#1b4f72", 0.24, 2.4, "o"),
        ("seed_boot95", "Seed-only bootstrap (95%)", "#2e86c1", 0.08, 1.8, "s"),
        ("family_boot95", "Family-only bootstrap (95%)", "#d35400", -0.08, 1.8, "^"),
        ("crossed_boot95", "Crossed family × seed boot (95%)", "#922b21", -0.24, 1.8, "D"),
    ]
    y_base = np.arange(len(CONTRASTS))[::-1]
    for ci_key, leg, color, dy, lw, mk in styles:
        for idx, (cname, _, _, _) in enumerate(CONTRASTS):
            r = results[cname]
            lo, hi = r[ci_key]
            y = y_base[idx] + dy
            ax.plot([lo, hi], [y, y], color=color, linewidth=lw, label=leg if idx == 0 else None)
            ax.scatter([r["mean"]], [y], color=color, marker=mk, s=28, zorder=4)
    ax.axvline(0.0, color="#333333", linestyle="-", linewidth=1.0, alpha=0.8)
    ax.axvline(-MARGIN, color="#7f8c8d", linestyle="--", linewidth=1.0, alpha=0.8)
    ax.axvline(+MARGIN, color="#7f8c8d", linestyle="--", linewidth=1.0, alpha=0.8)
    ax.axvspan(-MARGIN, MARGIN, color="#ecf0f1", alpha=0.5, zorder=0)
    ax.set_yticks(y_base)
    ax.set_yticklabels(labels, fontsize=10)
    ax.set_xlabel("Track 1 Family-Macro MAE Difference (pp; negative favors first model)", fontsize=10)
    ax.set_title("Uncertainty Decomposition: Training Randomness vs. Family Composition (* Confirmatory)", fontsize=11, pad=10)
    ax.legend(loc="lower right", fontsize=8.5, frameon=True)
    ax.grid(axis="x", linestyle=":", alpha=0.5)
    plt.tight_layout()
    fig.savefig(out_png, dpi=300)
    plt.close(fig)


def plot_family_scatter(scatter_data: Dict[str, dict], out_png: Path):
    panels = ["M1_minus_B4", "M1_minus_M3", "M1_minus_B3"]
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2), dpi=300, sharey=True)
    for ax, cname in zip(axes, panels):
        d = scatter_data[cname]
        log_n = np.log10(d["n_g"])
        dg = d["d_g"]
        ax.scatter(log_n, dg, c=np.where(dg > 0, "#c0392b", "#1f618d"), alpha=0.78, s=34, edgecolors="white", linewidth=0.4)
        ax.axhline(0.0, color="#333333", linewidth=1.0)
        ax.axhline(+MARGIN, color="#7f8c8d", linestyle="--", linewidth=0.9)
        ax.axhline(-MARGIN, color="#7f8c8d", linestyle="--", linewidth=0.9)
        ax.set_title(cname.replace("_minus_", " − "), fontsize=11)
        ax.set_xlabel(r"$\log_{10}(\mathrm{family\ size}\ n_g)$", fontsize=9.5)
        txt = (
            f"Macro: {d['macro']:+.2f} pp\n"
            f"Row-W: {d['row_w']:+.2f} pp\n"
            f"Median $d_g$: {d['median_dg']:+.2f} pp\n"
            f"M1 better: {d['pct_m1_better']:.1f}%"
        )
        ax.text(0.04, 0.96, txt, transform=ax.transAxes, va="top", fontsize=8.3,
                bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.85, edgecolor="#cccccc"))
        ax.grid(True, linestyle=":", alpha=0.5)
    axes[0].set_ylabel("Family-Specific Paired MAE Diff $d_g$ (pp)", fontsize=9.5)
    fig.suptitle("Track 1 Family-Level Sensitivity & Size–Penalty Covariance", fontsize=12, y=1.01)
    plt.tight_layout()
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--oof-csv", type=Path, required=True)
    ap.add_argument("--cert-json", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--split-csv", type=Path, help="Outer roster to verify against every OOF row")
    ap.add_argument("--no-figures", action="store_true", help="Only write summary JSON and Markdown")
    ap.add_argument("--replay-inner", action="store_true",
                    help="Reconstruct Track 2 inner splits from the OOF roster and validate against legacy counts")
    ap.add_argument("--n-boot", type=int, default=20000)
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    if args.replay_inner and args.split_csv is None:
        ap.error("--replay-inner requires --split-csv for an independent outer-roster check")
    data, roster = load_oof(args.oof_csv, split_csv=args.split_csv)
    cert = json.loads(args.cert_json.read_text(encoding="utf-8"))["tracks"][t2s.T2]
    audit = t2s.support(cert, roster, replay=args.replay_inner)
    t2_table = t2s.scores(data, roster, audit)
    t1 = data["s5_leave_family"]

    ss = np.random.SeedSequence(20261224)
    rngs = [np.random.default_rng(s) for s in ss.spawn(len(CONTRASTS))]

    forest_res = {}
    scatter_res = {}
    lofo_res = {}
    cov_check = {}

    for (cname, ma, mb, _), rng in zip(CONTRASTS, rngs):
        fams, seeds, D, n_g = family_seed_matrix(t1, ma, mb)
        forest_res[cname] = bootstrap_4intervals(D, args.n_boot, rng)
        d_g = D.mean(axis=1)
        macro = float(d_g.mean())
        row_w = float(np.sum(n_g * d_g) / np.sum(n_g))
        cov_term = float(np.mean((n_g - n_g.mean()) * (d_g - d_g.mean())) / n_g.mean())
        cov_check[cname] = {
            "macro": macro,
            "row_w": row_w,
            "row_minus_macro": row_w - macro,
            "cov_over_nbar": cov_term,
            "abs_identity_err": abs((row_w - macro) - cov_term),
        }
        scatter_res[cname] = {
            "n_g": n_g,
            "d_g": d_g,
            "macro": macro,
            "row_w": row_w,
            "median_dg": float(np.median(d_g)),
            "pct_m1_better": float(100.0 * np.mean(d_g < 0)),
        }
        # Leave-one-family-out
        G = len(fams)
        lofo_vals = [(fams[i], float((d_g.sum() - d_g[i]) / (G - 1)), float(d_g[i]), int(n_g[i])) for i in range(G)]
        lofo_sorted = sorted(lofo_vals, key=lambda x: abs(x[1] - macro), reverse=True)
        lofo_res[cname] = {
            "lofo_min": min(x[1] for x in lofo_vals),
            "lofo_max": max(x[1] for x in lofo_vals),
            "top3_influential": [
                {"family_id": x[0], "lofo_macro": x[1], "family_dg": x[2], "n_g": x[3]}
                for x in lofo_sorted[:3]
            ],
        }

    # Deterministic B2 - B1 reversal check
    if "B2_DoseSeqMod_Ridge" in t1 and "B1_DoseSeq_Ridge" in t1:
        fams_b, _, D_b, n_gb = family_seed_matrix(t1, "B2_DoseSeqMod_Ridge", "B1_DoseSeq_Ridge")
        dg_b = D_b.mean(axis=1)
        macro_b = float(dg_b.mean())
        row_b = float(np.sum(n_gb * dg_b) / np.sum(n_gb))
        cov_b = float(np.mean((n_gb - n_gb.mean()) * (dg_b - dg_b.mean())) / n_gb.mean())
        cov_check["B2_minus_B1_deterministic"] = {
            "macro": macro_b,
            "row_w": row_b,
            "row_minus_macro": row_b - macro_b,
            "cov_over_nbar": cov_b,
            "abs_identity_err": abs((row_b - macro_b) - cov_b),
        }

    if not args.no_figures:
        plot_forest(forest_res, args.out_dir / "fig_forest_4intervals.png")
        plot_family_scatter(scatter_res, args.out_dir / "fig_family_scatter_3panel.png")

    # Write Markdown summary
    md = ["# Post-Unblinding ASTRA 6.3 Diagnostics Summary\n"]
    md.append("## 1. Four-Interval Uncertainty Decomposition (Track 1 Family-Macro MAE, pp)\n")
    md.append("| Contrast | Mean Δ | Confirmatory t_8 Sim 95% CI | Seed-Only Boot 95% CI | Family-Only Boot 95% CI | Crossed Boot 95% CI |")
    md.append("|---|---:|---|---|---|---|")
    for cname, _, _, _ in CONTRASTS:
        r = forest_res[cname]
        fci = lambda t: f"[{t[0]:+.4f}, {t[1]:+.4f}]"
        md.append(f"| `{cname}` | {r['mean']:+.4f} | {fci(r['t8_sim95'])} | {fci(r['seed_boot95'])} | {fci(r['family_boot95'])} | {fci(r['crossed_boot95'])} |")

    md.append("\n## 2. Exact Covariance Identity & Leave-One-Family-Out (LOFO) Diagnostics\n")
    md.append("| Contrast | Macro Δ | Row-W Δ | Row − Macro | Cov(n_g, d_g)/n_bar | LOFO Range |")
    md.append("|---|---:|---:|---:|---:|---|")
    for cname, c in cov_check.items():
        lofo_str = f"[{lofo_res[cname]['lofo_min']:+.4f}, {lofo_res[cname]['lofo_max']:+.4f}]" if cname in lofo_res else "—"
        md.append(f"| `{cname}` | {c['macro']:+.4f} | {c['row_w']:+.4f} | {c['row_minus_macro']:+.4f} | {c['cov_over_nbar']:+.4f} | {lofo_str} |")

    md.append("")
    md.extend(t2s.markdown(audit, t2_table))

    (args.out_dir / "diagnostics_summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    json_out = {
        "forest_4intervals": forest_res,
        "covariance_identity": cov_check,
        "lofo": lofo_res,
        "track2_support": audit,
        "track2_three_population": t2_table,
    }
    (args.out_dir / "diagnostics_summary.json").write_text(json.dumps(json_out, indent=2), encoding="utf-8")
    print("\n".join(md))
    if not args.no_figures:
        print(f"\n[SAVED] {args.out_dir / 'fig_forest_4intervals.png'}")
        print(f"[SAVED] {args.out_dir / 'fig_family_scatter_3panel.png'}")
    print(f"[SAVED] {args.out_dir / 'diagnostics_summary.md'}")


if __name__ == "__main__":
    main()