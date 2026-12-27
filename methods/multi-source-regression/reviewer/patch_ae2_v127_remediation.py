#!/usr/bin/env python3
"""Deterministic CPU patcher applying AE2 A-level precision & scoping fixes.

Patches:
  1. `run_ae2_posthoc_sensitivity_4080.py`: prevents `--audit-only` from overwriting
     `ae2_posthoc_sensitivity_4080.json`.
  2. `reviewer/03_Gate3_Locked_SAP_Estimands_and_FAM10.ipynb`: updates stale `632`
     assertion to `747` (matching Table S6 + S7 coverage in `verify_tables.py`).
  3. `manuscript/main.tex`: applies AE2 A-level wording, scoping, and qualification
     corrections (zero-shot target labels, +4.03 pp affine calibration gain,
     LightGBM inconclusive wording, withdrawal of unsupported drift bound &
     defect-specific causality, 4-model corrected ranking scope, M1-M3 inconclusive
     in Arm A Equal-Row/Equal-Cluster, FAM_10 conjugate chemistry note, 3 rows /
     5 strands >27 nt, 5-eligible-predictor lead in siRBench audit, fixed-partition
     P_min & 9-anchor feasibility qualifiers, known-variance diagonal GLS note,
     fixed-DL weight-estimation uncertainty note, and 747 verified entries).
  4. `reviewer/verify_pdf.py`: aligns updated prose claim markers.

Run from repository root:
  python3 methods/multi-source-regression/reviewer/patch_ae2_v127_remediation.py
"""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def patch_file(path: Path, replacements: list[tuple[str, str]]) -> None:
    text = path.read_text(encoding="utf-8")
    for idx, (old, new) in enumerate(replacements, start=1):
        if new in text and old not in text:
            print(f"  [SKIP {idx:02d}] already applied in {path.name}")
            continue
        if old not in text:
            raise SystemExit(f"Patch #{idx} target not found in {path}:\n{old[:180]}")
        count = text.count(old)
        if count != 1:
            raise SystemExit(f"Patch #{idx} matched {count} times in {path} (expected 1)")
        text = text.replace(old, new, 1)
        print(f"  [OK   {idx:02d}] patched {path.name}")
    path.write_text(text, encoding="utf-8")


def main() -> None:
    # 1. Prevent --audit-only from overwriting completed sensitivity JSON
    patch_file(
        ROOT / "stage5_top_tier" / "run_ae2_posthoc_sensitivity_4080.py",
        [
            (
                '    ap.add_argument("--out-json", type=Path, default=DEFAULT_OUT)',
                '    ap.add_argument("--out-json", type=Path, default=None)',
            ),
            (
                "    if args.self_test:",
                "    if args.out_json is None:\n"
                '        args.out_json = (DEFAULT_OUT.with_name("ae2_forensic_audit_only.json") if args.audit_only else DEFAULT_OUT)\n\n'
                "    if args.self_test:",
            ),
        ],
    )

    # 2. Update stale 632 assertion in Notebook 03
    patch_file(
        ROOT / "reviewer" / "03_Gate3_Locked_SAP_Estimands_and_FAM10.ipynb",
        [
            (
                '"assert len(ledger)==632 and ledger.result.eq(\\"match\\").all()\\n"',
                '"assert len(ledger)==747 and ledger.result.eq(\\"match\\").all()\\n"',
            ),
        ],
    )

    # 3. Apply AE2 A-level precision & scoping fixes to main.tex
    patch_file(
        ROOT / "manuscript" / "main.tex",
        [
            # Abstract: affine calibration gain + scope corrected 4-model attenuation (no 5-model flip erasure claim)
            (
                r"while collapsing the locked 5th-to-1st Equal-Cluster flip ($-0.51 \to +0.02\text{ pp}$)---showing the locked verdict and its cross-estimand flip are compound artifacts of singleton leverage, estimand choice, and input representation. On \texttt{siRBench}, a $+4.03\text{ pp}$ calibration shift masks \texttt{M2\_ModGNN\_NoMod} under raw MAE despite the highest descriptive zero-shot concordance ($A_h = 0.6256 \pm 0.0200$);",
                r"and attenuates the original \texttt{M1$-$B4} Equal-Cluster advantage from $-0.51$ to $+0.02\text{ pp}$ (4-model corrected replay; \texttt{B3} omitted)---showing the locked verdict was jointly sensitive to singleton leverage, estimand choice, and duplex representation. On \texttt{siRBench}, a $+4.03\text{ pp}$ affine calibration gain exposes masking of \texttt{M2\_ModGNN\_NoMod} under raw MAE despite the highest descriptive zero-shot concordance ($A_h = 0.6256 \pm 0.0200$);",
            ),
            # Intro raw-row vs unique-ID consistency (A6)
            (
                r"our December~2026 retrieval of the full 67.9\,MB TSV contains 43,078 rows and 5,076 negative-inhibition rows.",
                r"our December~2026 retrieval of the full 67.9\,MB TSV contains 43,153 raw records deduplicating to 43,078 unique IDs and 5,076 negative-inhibition rows.",
            ),
            # Gate 1: 9-anchor feasibility qualifier
            (
                r"so nine targeted anchor observations close every identifiability gap.",
                r"so nine targeted anchor observations represent the algebraic minimum to close every identifiability gap, conditional on feasible and scientifically comparable cross-component cells (which may be infeasible across non-molar strata).",
            ),
            # Gate 1: diagonal known-variance GLS qualifier
            (
                r"In a post hoc simulation sensitivity using the exact known cell-mean variances ($V_e = 36/n_e$ on original cells and $64/n_e$ on batched bridging cells; Supplementary Table~\ref{tab:pnpla3_gls}),",
                r"In a post hoc simulation sensitivity using the exact known diagonal cell-mean variances ($V_e = 36/n_e$ on original cells and $64/n_e$ on independently batched bridging cells, with zero cross-cell covariance under the simulation design; Supplementary Table~\ref{tab:pnpla3_gls}),",
            ),
            # Gate 2: K4 PNPLA3 wording (A6)
            (
                r"and from genuine cross-patent re-testing (\texttt{PNPLA3} control, \texttt{K4}$=0$).",
                r"and from cross-patent sequence reuse without detected \texttt{K4} duplication (\texttt{PNPLA3} control, \texttt{K4}$=0$).",
            ),
            # Gate 2: fixed-partition P_min + inner-fit variation caveat (A4)
            (
                r"so that $|\mathcal{T}_{\mathrm{matched}}| = |\mathcal{T}_{\mathrm{purged}}|$ exactly.",
                r"so that outer development counts satisfy $|\mathcal{T}_{\mathrm{matched}}| = |\mathcal{T}_{\mathrm{purged}}|$ exactly (while inner 15\% cluster-blocked validation holdouts cause the actual gradient-fitted row counts to vary across arms and seeds).",
            ),
            # Gate 3: B3 tensor description (A6)
            (
                r"All neural models share identical optimization (\texttt{SmoothL1Loss}($\beta=0.08$), \texttt{AdamW} $\mathrm{lr}=1.5\times10^{-3}$, weight decay $10^{-3}$, 40 epochs, cosine schedule, batch size 256) and consume identical $[50, 22]$ per-position duplex tensors (Table~\ref{tab:capacity}).",
                r"All neural models share identical optimization (\texttt{SmoothL1Loss}($\beta=0.08$), \texttt{AdamW} $\mathrm{lr}=1.5\times10^{-3}$, weight decay $10^{-3}$, 40 epochs, cosine schedule, batch size 256); positional models consume identical $[50, 22]$ per-position duplex tensors while \texttt{B3} consumes a 72-d summary extracted from full strings (Table~\ref{tab:capacity}).",
            ),
            # Gate 3 EB: weight-estimation uncertainty qualifier
            (
                r"simultaneous $t_8$ coverage applies across the two contrasts at each fixed $\tau^2$ rather than uniformly over the curve (Table~\ref{tab:eb}, Figure~\ref{fig:eb}).",
                r"simultaneous $t_8$ coverage applies pointwise at each fixed $\tau^2$ across the two contrasts rather than uniformly over the curve, and fixed-$\hat\tau^2_{\mathrm{DL}}$ intervals omit weight-estimation uncertainty (Table~\ref{tab:eb}, Figure~\ref{fig:eb}).",
            ),
            # Sec 3.6: factual fix on zero-shot concordance target labels (A-priority)
            (
                r"Zero-shot $A_h$ and $\tau_b$ require no target labels; only the separate supervised recalibration step fits parameters to external \texttt{siRBench} labels,",
                r"Zero-shot prediction requires no target-label fitting, whereas concordance scoring ($A_h$, $\tau_b$) necessarily uses the held-out target outcomes; only the separate supervised recalibration step fits parameters to external \texttt{siRBench} labels,",
            ),
            # Sec 3.6 item 4: LightGBM inconclusive & attenuated wording + remove ceiling overclaim
            (
                r"and statistically tied with \texttt{B4\_Pos1D\_SeqMod} ($-0.04\text{ pp}$, $[-0.52,+0.44]$) and \texttt{M3\_ModGNN\_NoCrossEdge} ($-0.10\text{ pp}$, $[-0.54,+0.35]$). Against \texttt{M1\_ModGNN\_Full}, \texttt{LightGBM\_L1} reproduces the same estimand and leverage reversal: $-1.18\text{ pp}$ ($[-1.50,-0.85]$) under Equal-Family weighting, $-0.54\text{ pp}$ ($[-0.84,-0.23]$) at the shared \texttt{M1$-$B4} empirical-Bayes grid point ($\tau^2=0.051497$), collapsing to null upon \texttt{FAM\_10} deletion ($-0.29\text{ pp}$, $[-0.62,+0.03]$),",
                r"and inconclusive against \texttt{B4\_Pos1D\_SeqMod} ($-0.04\text{ pp}$, $[-0.52,+0.44]$) and \texttt{M3\_ModGNN\_NoCrossEdge} ($-0.10\text{ pp}$, $[-0.54,+0.35]$), as both intervals span zero and cross $-0.50\text{ pp}$. Against \texttt{M1\_ModGNN\_Full}, \texttt{LightGBM\_L1} reproduces the same estimand and leverage reversal: $-1.18\text{ pp}$ ($[-1.50,-0.85]$) under Equal-Family weighting, $-0.54\text{ pp}$ ($[-0.84,-0.23]$) at the shared \texttt{M1$-$B4} empirical-Bayes grid point ($\tau^2=0.051497$), attenuating to $-0.29\text{ pp}$ ($[-0.62,+0.03]$, spanning zero) upon \texttt{FAM\_10} deletion,",
            ),
            (
                r"confirming that neither the compact-feature ceiling nor the cross-benchmark reversal is specific to neural models.",
                r"confirming that this cross-benchmark reversal is not specific to neural models.",
            ),
            # Sec 3.6 item 5: lead with the 5 eligible siRBench predictors before 7-predictor historical sensitivity
            (
                r"On identical frozen predictions, switching from Equal-Row to Equal-Source MAE flips Rank~1 and Rank~2 (\texttt{iscore\_2007\_calibrated} $11.99$ vs.\ \texttt{guide\_thermodynamic\_ridge} $12.24\text{ pp}$ $\to$ $20.41$ vs.\ $20.05\text{ pp}$) and produces 6 tabulated loss-based pairwise inversions across MAE/MedAE columns (plus 4 under untabulated Equal-Cell-Line MAE), while switching to within-source $A_h$ produces 8 metric-shift inversions (moving \texttt{guide\_ridge} from Rank~4 to Rank~1 and \texttt{iscore\_2007\_calibrated} from Rank~1 to Rank~5). The two \texttt{iscore\_2007} predictors are excluded from \texttt{siRBench}'s own primary ranking because of \texttt{Huesken} training-data overlap~\cite{tzimotoudis2026sirbench}; on the five remaining predictors, loss-based weighting preserves Rank~1 (\texttt{guide\_thermodynamic\_ridge}) while still swapping Ranks~2 and~3 under Equal-Source MAE (1 tabulated loss-based inversion, plus 1 under untabulated Equal-Cell-Line MAE), and switching to within-source $A_h$ produces 2 metric-shift inversions that drop Equal-Row Rank~1 (\texttt{guide\_thermodynamic\_ridge}, $A_h=0.7073$) to Rank~3 behind \texttt{guide\_ridge} ($0.7096$) and \texttt{thermodynamic\_ridge} ($0.7078$).",
                r"Because \texttt{siRBench} excludes both \texttt{iscore\_2007} predictors from its primary ranking due to \texttt{Huesken} training-data overlap~\cite{tzimotoudis2026sirbench}, we lead with the five eligible predictors: on identical frozen predictions, loss-based weighting preserves Rank~1 (\texttt{guide\_thermodynamic\_ridge}) while swapping Ranks~2 and~3 under Equal-Source MAE (1 tabulated loss-based inversion, plus 1 under untabulated Equal-Cell-Line MAE), and switching to scale-free within-source $A_h$ produces 2 metric-shift inversions that drop Equal-Row Rank~1 (\texttt{guide\_thermodynamic\_ridge}, $A_h=0.7073$) to Rank~3 behind \texttt{guide\_ridge} ($0.7096$) and \texttt{thermodynamic\_ridge} ($0.7078$). In the full seven-predictor historical archive, Equal-Row to Equal-Source MAE also flips Rank~1 and Rank~2 (\texttt{iscore\_2007\_calibrated} $11.99$ vs.\ \texttt{guide\_thermodynamic\_ridge} $12.24\text{ pp}$ $\to$ $20.41$ vs.\ $20.05\text{ pp}$), yielding 6 tabulated loss-based inversions (plus 4 under untabulated Equal-Cell-Line MAE) and 8 separate $A_h$ metric-shift inversions.",
            ),
            # Sec 3.7: withdraw unsupported drift bound, defect-specific causality, 5-model flip erasure, & M1-M3 equivalence; add FAM_10 conjugate & 3 rows (5 strands)
            (
                r"Crucially, repair does not merely reverse Equal-Family; it collapses all four \texttt{M1$-$B4} estimands toward zero and erases the locked 5th-to-1st Equal-Cluster flip ($-0.51 \to +0.02\text{ pp}$, practical equivalence; \texttt{M1$-$M3} $-0.38 \to -0.02\text{ pp}$), because Bug~\#1 inflated Equal-Family while Bug~\#2 (including \texttt{FAM\_32}, $d_{32}$ $-8.94 \to -0.59\text{ pp}$) pushed Equal-Cluster in the opposite direction. Exact 45-family decomposition attributes $70.4\%$ ($-0.99/-1.40\text{ pp}$) of the \texttt{M1$-$B4} Equal-Family shift and $64.7\%$ ($-0.91/-1.41\text{ pp}$) of \texttt{M1$-$M3} to singleton \texttt{FAM\_10} alone (\texttt{M1} MAE $63.46 \to 13.89\text{ pp}$; $d_{10}$ flips $+35.41 \to -9.02$ and $+26.64 \to -14.42\text{ pp}$), whereas the remaining 44 families (\texttt{LOFO} without \texttt{FAM\_10}, including \texttt{FAM\_06} at $3.6\%$--$4.9\%$) collapse to practical equivalence ($-0.07$ and $-0.01\text{ pp}$), matching Equal-Row ($+0.04$/$-0.04$), Equal-Cluster ($+0.02$/$-0.02$), and DL-EB ($-0.01$/$-0.09\text{ pp}$). As a built-in internal control, cross-edge-free \texttt{B4} and \texttt{M3} shift by at most $0.21\text{ pp}$ overall ($\le 0.19\text{ pp}$ across the 20 strictly input-unchanged families; \texttt{B4} $+0.04$, \texttt{M3} $+0.19\text{ pp}$), bounding re-implementation drift well below the Equal-Family ($-1.40\text{ pp}$), Equal-Cluster ($+0.53\text{ pp}$), and \texttt{M1$-$M2} ($-1.15\text{ pp}$) swings while leaving the smaller Equal-Row ($-0.12\text{ pp}$) and MedAE ($+0.13\text{ pp}$) moves within drift; the largest non-\texttt{FAM\_10} contrast swing occurs in strictly input-unchanged \texttt{FAM\_44} ($n=43$; \texttt{M1$-$B4} $+10.51 \to -1.93\text{ pp}$ while \texttt{B4}/\texttt{M3} move $\le 0.21\text{ pp}$), reflecting indirect retraining propagation from repaired cross-strand training edges to held-out families.",
                r"Under joint repair, both primary Equal-Family contrasts attenuate past zero and the original \texttt{M1$-$B4} Equal-Cluster advantage shrinks from $-0.51$ to $+0.02\text{ pp}$ (exploratory 97.5\% marginal CI $[-0.43,+0.47]$, inside $\pm0.50\text{ pp}$), whereas \texttt{M1$-$M3} Equal-Cluster ($-0.38 \to -0.02\text{ pp}$, $[-0.70,+0.66]$) and Equal-Row ($-0.04\text{ pp}$, $[-0.68,+0.60]$) remain inconclusive; because \texttt{B3} was omitted from Arm~A/B, the complete five-model corrected ordering remains open (and in 4-model Arm~A, \texttt{M1} still moves from 1st/4 under Equal-Family to 2nd/4 under Equal-Row and Equal-Cluster). Arithmetic 45-family decomposition of the joint repair assigns $70.4\%$ ($-0.99/-1.40\text{ pp}$) of the \texttt{M1$-$B4} Equal-Family shift and $64.7\%$ ($-0.91/-1.41\text{ pp}$) of \texttt{M1$-$M3} to \texttt{FAM\_10} (\texttt{M1} MAE $63.46 \to 13.89\text{ pp}$; $d_{10}$ flips $+35.41 \to -9.02$ and $+26.64 \to -14.42\text{ pp}$), while the remaining 44-family \texttt{LOFO} means lie near zero ($-0.07$ and $-0.01\text{ pp}$; without a factorial repair design, individual causal shares of Bugs~\#1 and~\#2 are not separately identified). Note that \texttt{FAM\_10} is itself a preprocessing-created singleton: its two source records in \texttt{CN114685585A} (\texttt{GLY-Ac} vs.\ \texttt{GLY-iBu}, $92.43\%$ vs.\ $93.14\%$) represent distinct chemical conjugates whose normalized modification tokens coincide, so Arm~B's group mean is a representation-dependent sensitivity rather than biological replicate equivalence. Cross-edge-free \texttt{B4} and \texttt{M3} serve only as descriptive reference models (shifting $\le 0.21\text{ pp}$ overall, and $\le 0.19\text{ pp}$ across the 20 strictly input-unchanged families) rather than an upper bound on \texttt{M1} drift, as illustrated by input-unchanged \texttt{FAM\_44} ($n=43$; \texttt{M1$-$B4} $+10.51 \to -1.93\text{ pp}$ via indirect retraining propagation).",
            ),
            (
                r"3 strands exceeding 27~nt ($0.0096\%$),",
                r"3 rows (5 strands) exceeding 27~nt ($0.0096\%$ of rows),",
            ),
            # Discussion: remove "every primary and secondary metric is pre-specified" overclaim & 5th-to-1st flip overclaim
            (
                r"They do not: every primary and secondary metric we report is pre-specified before unblinding, computed exactly on frozen predictions, and reproducible to machine precision.",
                r"They do not: every locked primary metric is pre-specified before unblinding and computed deterministically on frozen predictions (with post hoc exploratory curves and replays clearly quarantined).",
            ),
            (
                r"while Bug~\#2 pushed Equal-Cluster in the opposite direction to synthesize the locked 5th-to-1st flip. Pre-unblinding discipline forbids silently overwriting the locked \texttt{v1.2.2} record once an upstream defect surfaces; freezing the original verdict while publishing full post hoc sensitivity (Arm~A/B) is the only non-selective path, demonstrating that even our own locked, pre-unblinding, leakage-audited verdict---and its signature 5th-to-1st Equal-Cluster flip---did not survive scrutiny of its own input representation",
                r"while joint repair attenuated both primary Equal-Family contrasts and the original \texttt{M1$-$B4} Equal-Cluster advantage. Pre-unblinding discipline forbids silently overwriting the locked \texttt{v1.2.2} record once an upstream defect surfaces; freezing the original verdict while publishing full post hoc sensitivity (Arm~A/B) is the only non-selective path, demonstrating that even our own locked, pre-unblinding, leakage-audited verdict did not survive scrutiny of its own input representation",
            ),
            # 677 -> 747 verified entries (Reusable Open-Source Software & Note S3)
            (
                r"reconciling all 677 manuscript table entries.",
                r"reconciling all 747 manuscript table entries (Tables 1--9 and S1--S7).",
            ),
            (
                r"\textbf{Verify all 677 manuscript table entries:} \texttt{make verify} (runs \texttt{methods/\allowbreak multi-source-regression/\allowbreak reviewer/\allowbreak verify\_tables.py -{}-strict}; expected final line: \texttt{677/677 numerical entries matched}).",
                r"\textbf{Verify all 747 manuscript table entries:} \texttt{make verify} (runs \texttt{methods/\allowbreak multi-source-regression/\allowbreak reviewer/\allowbreak verify\_tables.py -{}-strict}; expected final line: \texttt{747/747 numerical entries matched}).",
            ),
            # Table S6: remove unsupported "lower-bound" from training_mean dummy label
            (
                r"\texttt{training\_mean} is a dummy lower-bound baseline.",
                r"\texttt{training\_mean} is a dummy constant baseline.",
            ),
            # Table S7: withdraw drift bound & clarify marginal 97.5% intervals + 3 rows (5 strands)
            (
                r"cross-edge-free \texttt{B4}/\texttt{M3} shift $\le 0.21\text{ pp}$ overall ($\le 0.19\text{ pp}$ on the 20 strictly input-unchanged families), bounding re-implementation drift.",
                r"cross-edge-free \texttt{B4}/\texttt{M3} serve as descriptive reference models (shifting $\le 0.21\text{ pp}$ overall and $\le 0.19\text{ pp}$ on the 20 strictly input-unchanged families).",
            ),
            (
                r"Intervals are paired simultaneous 95\% $t_{8,0.9875}$ intervals over nine prime seeds (pp; negative favors \texttt{M1});",
                r"Intervals are exploratory paired marginal 97.5\% $t_{8,0.9875}$ intervals over nine prime seeds (providing Bonferroni simultaneous 95\% coverage only for a two-contrast family; negative favors \texttt{M1});",
            ),
            (
                r"3 strands $>27\text{ nt}$ ($0.0096\%$)",
                r"3 rows (5 strands) $>27\text{ nt}$ ($0.0096\%$)",
            ),
        ],
    )

    # 4. Sync verify_pdf.py prose claim strings to match the patched main.tex
    patch_file(
        ROOT / "reviewer" / "verify_pdf.py",
        [
            (
                '        rf"so {WORDS[total]} targeted anchor observations",',
                '        rf"so {WORDS[total]} targeted anchor observations represent the algebraic minimum",',
            ),
            (
                '        rf"Equal-Cluster flip ($-0.51 \\to {aa[\'M1_minus_B4\'][\'equal_cluster\'][\'mean_delta_pp\']:+.2f}\\text{{ pp}}$",',
                '        rf"Equal-Cluster advantage shrinks from $-0.51$ to ${aa[\'M1_minus_B4\'][\'equal_cluster\'][\'mean_delta_pp\']:+.2f}\\text{{ pp}}$",',
            ),
        ],
    )
    print("\nAll AE2 v1.2.7 A-level patches applied cleanly.")


if __name__ == "__main__":
    main()
