#!/usr/bin/env python3
"""Deterministic CPU patcher applying COMPLETE AE2 v1.2.7 remediation + BiB compression.

Applies all verified A-level & B-level items using real committed 4080 outputs (`a15aa3b`):
  1. `run_ae2_posthoc_sensitivity_4080.py`: safe `--audit-only` default output path.
  2. `reviewer/03_Gate3_Locked_SAP_Estimands_and_FAM10.ipynb`: updates stale `632` -> `801`.
  3. `manuscript/main.tex`:
     - Compresses Abstract (~220 words) + adds 4 BiB Key Points.
     - Integrates 3 verified citations (ReLaG, Khodagholi & Yousefi 2026, Silscore).
     - Fixes A5 provenance (withdraws embedded-newline claim; cites 18.86 MB partial bulk
       TSV SHA-256 `19e21b6b...` + 12 per-gene merge, roster SHA-256 `546af921...`).
     - Fixes A1 completely: inserts main-text Table 10 (`tab:locked_vs_repaired`) with
       complete 5-model Arm A + 4-model Arm B rankings (`B3` ranks 1st across all 3 MAE
       estimands in both arms!) + row-level OOF archive SHA-256 (`80a5356c...`).
     - Fixes A2 (withdraws unsupported drift bound & defect-specific causality), A3
       (`FAM_10` `GLY-Ac`/`GLY-iBu` conjugates), A4 (Windows 31,138 passenger overlap
       1.88%/1.81% + Gate 2 Assumption Ledger Table S8), and all AE2 wording/scope items.
     - Adds Discussion Failure Taxonomy table (`tab:failure_taxonomy`) and Appendix
       Claim-to-Artifact Ledger (`Table S9`, `tab:claim_ledger`).
     - Trims main-body prose verbosity to approach BiB's 2,000-5,000 word Protocol target.
  4. `reviewer/verify_pdf.py`: aligns recomputed prose claim checks to patched `main.tex`.

Run from repository root:
  /opt/anaconda3/bin/python3 methods/multi-source-regression/reviewer/patch_ae2_v127_remediation.py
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
            raise SystemExit(f"Patch #{idx} target not found in {path}:\n{old[:220]}")
        count = text.count(old)
        if count != 1:
            raise SystemExit(f"Patch #{idx} matched {count} times in {path} (expected 1)")
        text = text.replace(old, new, 1)
        print(f"  [OK   {idx:02d}] patched {path.name}")
    path.write_text(text, encoding="utf-8")


TABLE_10_TEX = r"""
\begin{table}[t]
  \centering
  \scriptsize
  \setlength{\tabcolsep}{3.4pt}
  \caption{\textbf{Post-Hoc Repaired-Representation Five-Model (Arm~A) and Four-Model (Arm~B) Track~1 Rankings} (mean MAE in pp and rank across 9 prime seeds; source \texttt{ae2\_posthoc\_v127\_summary.json}; row-level OOF archive \texttt{ae2\_posthoc\_oof\_predictions.csv.gz}, SHA-256 \texttt{80a5356c...}). Compare directly against locked Table~\ref{tab:all5_ranks}: after joint Bug~\#1+\#2 repair, \texttt{B3\_MLP\_SeqMod} ranks 1st across all three weighting estimands in both Arm~A (5/5 models, locked $y$) and Arm~B (4/4 models, \texttt{ukey} group-mean $y$, \texttt{M2} omitted), while \texttt{M1}'s locked 5th-to-1st reversal collapses to 2nd/5 (Equal-Family) vs.\ 3rd/5 (Equal-Row and Equal-Cluster).}
  \label{tab:locked_vs_repaired}
  \begin{tabular}{@{}lrrrrrr@{}}
    \toprule
    \textbf{Model} & \textbf{Arm~A Eq.-Fam} & \textbf{Arm~A Eq.-Row} & \textbf{Arm~A Eq.-Clust} & \textbf{Arm~B Eq.-Fam} & \textbf{Arm~B Eq.-Row} & \textbf{Arm~B Eq.-Clust} \\
    \midrule
    \texttt{B3\_MLP\_SeqMod} & $\mathbf{22.544}$ (\textbf{1}) & $\mathbf{24.184}$ (\textbf{1}) & $\mathbf{24.355}$ (\textbf{1}) & $\mathbf{22.411}$ (\textbf{1}) & $\mathbf{24.156}$ (\textbf{1}) & $\mathbf{24.280}$ (\textbf{1}) \\
    \texttt{B4\_Pos1D\_SeqMod} & $23.279$ (3) & $24.699$ (2) & $24.598$ (2) & $23.286$ (3) & $24.598$ (2) & $24.550$ (3) \\
    \texttt{M3\_ModGNN\_NoCrossEdge} & $23.339$ (4) & $24.777$ (5) & $24.637$ (4) & $23.350$ (4) & $24.734$ (4) & $24.630$ (4) \\
    \texttt{M2\_ModGNN\_NoMod} & $24.131$ (5) & $24.759$ (4) & $25.335$ (5) & --- & --- & --- \\
    \texttt{M1\_ModGNN\_Full} & $23.012$ (2) & $24.736$ (3) & $24.619$ (3) & $23.096$ (2) & $24.697$ (3) & $24.505$ (2) \\
    \bottomrule
  \end{tabular}
\end{table}
"""

FAILURE_TAXONOMY_TEX = r"""
\begin{table}[t]
  \centering
  \scriptsize
  \setlength{\tabcolsep}{4pt}
  \caption{\textbf{Diagnostic Failure Taxonomy for Multi-Source Benchmark Audits.} Distinguishes failures that invalidate a claimed conclusion from those that narrow scope or require multi-estimand reporting.}
  \label{tab:failure_taxonomy}
  \begin{tabularx}{\textwidth}{@{}lX@{}}
    \toprule
    \textbf{Diagnostic Failure} & \textbf{Protocol Consequence} \\
    \midrule
    Unidentifiable source$\times$dose contrast ($K \ge 2$) & Withhold cross-component source/dose attribution; budget $\ge K-1$ feasible anchors. \\
    Representation or label-processing defect & Preserve locked historical record; withdraw unsupported scientific claim and publish repaired sensitivity. \\
    Verified prohibited train--test overlap & Withhold isolation or novelty claim until $\mathrm{RealizedPurge} - P_{\min}(\pi) = 0$. \\
    Residual overlap outside declared relation & Narrow generalization claim (e.g., antisense-only splits leave sense-strand 15-mer overlap). \\
    Weighting-dependent rank reversal & Replace single-rank leaderboard with estimand-specific contrasts and Eq.~(\ref{eq:cov_identity}). \\
    Excessive singleton leverage ($\Lambda_g \gg 1$) & Report LOFO influence and pre-lock leverage-capped $\tau_0^2$ or EB sensitivity (Proposition~\ref{prop:eb}). \\
    External calibration masking & Separate zero-shot discrimination ($A_h, \tau_b$) from cross-fitted supervised recalibration. \\
    Incomplete execution provenance & Scope reproducibility strictly to independently hash-verified artifacts. \\
    \bottomrule
  \end{tabularx}
\end{table}
"""

TABLES_S8_S9_TEX = r"""
\begin{table}[ht]
  \centering
  \scriptsize
  \setlength{\tabcolsep}{5pt}
  \renewcommand{\thetable}{S8}
  \caption{\textbf{Gate 2 Three-Arm Audit Assumption Ledger.} Summarizes fixed versus arm-varying components across \texttt{Original}, \texttt{Matched}, and \texttt{Purged} neural training arms on Track~1.}
  \label{tab:gate2_assumptions}
  \begin{tabularx}{\textwidth}{@{}llX@{}}
    \toprule
    \textbf{Component} & \textbf{Status} & \textbf{Implication for $\mathcal{B}_{\mathrm{matched}}$ (Eq.~\ref{eq:audit_decomp})} \\
    \midrule
    Outer test IDs & Fixed & All three arms are scored on identical held-out outer folds. \\
    Outer dev count & Equalized & $|\mathcal{T}_{\mathrm{matched}}| = |\mathcal{T}_{\mathrm{purged}}|$ before inner validation splitting. \\
    Inner val clusters (15\%) & Arm/seed-varying & Cluster sizes differ across deletion policies, so gradient-fitted row counts vary across arms (0/45 exact ties). \\
    Family / target / dose mix & Varying & Uniform row deletion perturbs small high-weight families (inflating Family-Macro \texttt{Matched} SD to $0.91\text{ pp}$). \\
    Neural seeds & Paired & Nine prime seeds paired across arms; identifies deletion-policy contrast rather than ceteris paribus sample-size control. \\
    \bottomrule
  \end{tabularx}
\end{table}

\begin{table}[ht]
  \centering
  \scriptsize
  \setlength{\tabcolsep}{3.2pt}
  \renewcommand{\thetable}{S9}
  \caption{\textbf{Claim-to-Artifact Provenance Ledger.} Maps each headline claim to its exact data roster, parser/dedup contract, authoritative archive, digest, and inferential status.}
  \label{tab:claim_ledger}
  \begin{tabularx}{\textwidth}{@{}lllXll@{}}
    \toprule
    \textbf{Claim / Table} & \textbf{Roster} & \textbf{Parser / Dedup} & \textbf{Authoritative Archive (SHA-256 / DOI)} & \textbf{Status} \\
    \midrule
    Gate 1 (Tabs 2--3, S4) & 13 targets / \texttt{PNPLA3} & All-dosed + molar & \texttt{cmsirnadb\_13genes\_cycle\_rank.csv}, \texttt{pnpla3\_ftest\_rejection\_rates.json} & Audit / Sim. (S4 post hoc) \\
    Gate 2 Ridge (Tab 5, S2) & Linux 31,139 & Full 67.9\,MB TSV & \texttt{exp1\_controlled\_audit\_intervention.json} (DOI \texttt{v1.2.2}) & Pre-lock / Diagnostic \\
    Gate 2 Neural (Tab 5) & Win 31,138 & Partial bulk + 12 genes & \texttt{ext\_a\_neural\_audit\_results.json} (roster \texttt{546af921...}) & Exploratory (97.5\% $t_8$) \\
    Gate 3 (Tabs 6--7, S1, S3) & Win 31,138 (45 fam) & Locked \texttt{v1.2.2} parser & \texttt{stage5\_oof\_predictions.csv.gz} (\texttt{5dfcdd84...}), DOI \texttt{25652557} & Locked Confirmatory \\
    48-fam / EB (S1.1, Tab 8) & Win 31,138 & Frozen locked preds & \texttt{v120\_cpu\_diagnostics\_and\_a2.json} & Post hoc Exploratory \\
    \texttt{siRBench} 5/5 (Tab 9, S5) & $N_B=4{,}094$ & Zenodo v4 disjoint & \texttt{ext\_b\_all5\_unified\_replay.json} & SAP~\S12 (\texttt{B3}/\texttt{M3} post hoc) \\
    \texttt{LightGBM\_L1} (\S3.6) & Win 31,138 / 4,094 & 72-d tabular & \texttt{plan\_b\_gbdt\_exploratory.json} & Post hoc Exploratory \\
    3rd-party audit (Tab S6) & $N=3{,}051$ (7 src) & Official \texttt{baselines-v1} & \texttt{plan\_a\_sirbench\_baselines\_v1\_audit.json} & Post hoc Zero-training \\
    Arm A/B replay (Tab 10, S7) & Win 31,138 (5/4 mod) & v2 parser + \texttt{ukey} mean & \texttt{ae2\_posthoc\_v127\_summary.json}, OOF \texttt{csv.gz} (\texttt{80a5356c...}) & Post hoc Exploratory \\
    Win provenance (A5/A4) & Win 31,138 & 18.86\,MB bulk (\texttt{19e21b6b...}) & \texttt{ae2\_a5\_provenance\_audit.json}, \texttt{ae2\_a4\_passenger\_audit.json} & Forensic Audit \\
    \bottomrule
  \end{tabularx}
\end{table}
"""


def main() -> None:
    # Historical migration from d9db2e4. Never insert a second set of tables.
    if r"\label{tab:locked_vs_repaired}" in (ROOT / "manuscript/main.tex").read_text(encoding="utf-8"):
        print("v1.2.7 manuscript migration already applied. No files changed.")
        return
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

    # 2. Update stale 632 assertion in Notebook 03 -> 801
    patch_file(
        ROOT / "reviewer" / "03_Gate3_Locked_SAP_Estimands_and_FAM10.ipynb",
        [
            (
                '"assert len(ledger)==632 and ledger.result.eq(\\"match\\").all()\\n"',
                '"assert len(ledger)==801 and ledger.result.eq(\\"match\\").all()\\n"',
            ),
        ],
    )

    # 3. Patch main.tex (ALL AE2 A/B items + real 4080 v1.2.7 results + BiB compression)
    patch_file(
        ROOT / "manuscript" / "main.tex",
        [
            # Abstract compressed to ~220 words + 4 BiB Key Points
            (
                r"""\begin{abstract}
\noindent Retraining on a pooled multi-source siRNA benchmark reproduces out-of-fold errors to within $0.0246\text{ pp}$, yet identical frozen predictions rank one model both last and first of five depending solely on how errors are weighted. To test when such leaderboards survive scrutiny, we organize three independent, complementary audits on \texttt{CMsiRNAdb} that operationalize reproducibility, replicability, and robustness---examining observation-design identifiability (Gate~1), label contamination and sequence-overlap leakage (Gate~2), and estimand and single-family leverage sensitivity under a locked pre-unblinding analysis plan (Gate~3)---complemented by zero-shot external validation on Zenodo v4 \texttt{siRBench}.

In Gate~1, 7/13 clinical targets have disconnected source$\times$dose graphs: $K-1$ anchor cells restore identifiability, but minimal spanning bridges ($h_e \equiv 1$) are blind to bridge non-additivity (power equals size $\alpha$ under our exact homoscedastic single-batch weighted cycle-space $F$-test), whereas one redundant cycle on \texttt{PNPLA3} lowers misspecified offset MAE by 13.1--15.2\% at the same 18-observation budget. In Gate~2, raw negative labels push 49.82\% of clean rows above 300.39\,pp error, and overlap-targeted removal shifts contrasts in directions set by contrast type, deletion granularity, and estimand. In Gate~3, the locked Equal-Family MAE rule classifies \texttt{M1\_ModGNN\_Full} as materially inferior on the frozen benchmark to \texttt{B4\_Pos1D\_SeqMod} ($+1.14\text{ pp}$, sim.\ 95\% CI $[+0.59, +1.68]$) and \texttt{B4}-matched \texttt{M3\_ModGNN\_NoCrossEdge} ($+1.08\text{ pp}$, $[+0.58, +1.58]$). This locked verdict is itself a worked demonstration of our thesis: a single-row family (\texttt{FAM\_10}, weighted $692\times$ its row share) drives much of the deficit, and a 48-family partition drops both lower bounds below the $0.50\text{ pp}$ margin. Post hoc DerSimonian--Laird empirical-Bayes intervals both span zero, and \texttt{M1} flips from 5th/5 to 1st/5 under Equal-Cluster MAE. A post hoc input-representation forensics pass further exposed two duplex-construction defects whose correction moves the descriptive Equal-Family contrast from $+1.14$ to $-0.27\text{ pp}$ ($[-0.55, +0.01]$) for \texttt{M1$-$B4} and from $+1.08$ to $-0.33\text{ pp}$ ($[-0.77, +0.11]$) for \texttt{M1$-$M3}, while collapsing the locked 5th-to-1st Equal-Cluster flip ($-0.51 \to +0.02\text{ pp}$)---showing the locked verdict and its cross-estimand flip are compound artifacts of singleton leverage, estimand choice, and input representation. On \texttt{siRBench}, a $+4.03\text{ pp}$ calibration shift masks \texttt{M2\_ModGNN\_NoMod} under raw MAE despite the highest descriptive zero-shot concordance ($A_h = 0.6256 \pm 0.0200$); cross-fitted L1 affine recalibration yields the lowest MAE ($15.11\pm0.37\text{ pp}$). Code, three tested CLI tools, and four reviewer notebooks are released.
\end{abstract}

\noindent\textbf{Keywords:} siRNA potency prediction; benchmark auditing; bipartite identifiability; data leakage; estimand sensitivity; informative cluster size; pre-unblinding statistical analysis plan.""",
                r"""\begin{abstract}
\noindent Retraining on a pooled multi-source siRNA benchmark reproduces out-of-fold errors to within $0.0246\text{ pp}$, yet identical frozen predictions rank one model both last and first of five depending solely on error weighting. To test when such leaderboards survive scrutiny, three independent audits on \texttt{CMsiRNAdb} operationalize reproducibility, replicability, and robustness---examining observation-design identifiability (Gate~1), label contamination and fixed-partition leakage purging (Gate~2), and estimand and single-family leverage sensitivity under a locked pre-unblinding plan (Gate~3)---paired with zero-shot transfer to Zenodo v4 \texttt{siRBench}.

In Gate~1, 7/13 targets have disconnected source$\times$dose graphs: $K-1$ feasible anchors restore identifiability, but minimal bridges ($h_e \equiv 1$) have power $\alpha$ against bridge non-additivity under our exact homoscedastic single-batch cycle-space $F$-test (simulation: one redundant cycle on \texttt{PNPLA3} cuts misspecified offset MAE by 13.1--15.2\%). In Gate~2, raw negative labels push 49.82\% of clean rows above 300.39\,pp error, and overlap removal shifts contrasts by contrast type, deletion granularity, and estimand. In Gate~3, the locked Equal-Family MAE rule classifies \texttt{M1\_ModGNN\_Full} as materially inferior to \texttt{B4\_Pos1D\_SeqMod} ($+1.14\text{ pp}$, sim.\ 95\% CI $[+0.59, +1.68]$) and \texttt{M3\_ModGNN\_NoCrossEdge} ($+1.08\text{ pp}$, $[+0.58, +1.58]$). This locked verdict demonstrates our thesis: a preprocessing-created singleton (\texttt{FAM\_10}, weighted $692\times$ its row share) drives most of the deficit, 48-family grouping drops both bounds below $0.50\text{ pp}$, post hoc empirical-Bayes intervals span zero, and \texttt{M1} flips 5th-to-1st under Equal-Cluster MAE. Post hoc representation forensics exposed two duplex-parsing defects whose joint repair moves descriptive Equal-Family contrasts to $-0.27\text{ pp}$ and $-0.33\text{ pp}$ and leaves \texttt{B3\_MLP\_SeqMod} 1st/5 across all three MAE weightings. On \texttt{siRBench}, a $+4.03\text{ pp}$ affine calibration gain exposes masking of \texttt{M2\_ModGNN\_NoMod} under raw MAE despite top zero-shot concordance ($A_h = 0.6256$); cross-fitted L1 affine recalibration yields the lowest MAE ($15.11\pm0.37\text{ pp}$). Code, three tested CLI packages, and four reviewer notebooks are released.
\end{abstract}

\noindent\textbf{Keywords:} siRNA potency prediction; benchmark auditing; bipartite identifiability; data leakage; estimand sensitivity; informative cluster size; pre-unblinding statistical analysis plan.

\medskip
\noindent\textbf{Key Points:}
\begin{itemize}\itemsep1pt
  \item Computational reproducibility ($\le 0.0246\text{ pp}$ retraining tolerance) does not imply leaderboard robustness or scientific validity on pooled multi-source siRNA corpora.
  \item Bipartite graph diagnostics separate identifiability budgets ($K-1$ anchors) from additivity-testing budgets ($\Delta q \ge 1$ redundant cycles); minimal spanning bridges ($h_e \equiv 1$) are blind to bridge non-additivity.
  \item Under heavy-tailed patent-family sizes, naive Equal-Family weighting amplifies a single row by $692\times$, magnifying both estimand reversals and upstream representation defects; design-side pre-lock leverage auditing ($\Lambda_g(\tau)$) prevents blind weighting choices without unblinding outcomes.
  \item Three tested CLI tools (\texttt{sirna-audit}, \texttt{tabular-audit}, \texttt{sap-eval}) operationalize an executable five-step audit protocol and failure taxonomy applicable across clustered molecular benchmarks.
\end{itemize}""",
            ),
            # Intro: raw records vs unique IDs + ReLaG / Khodagholi / Silscore citations + concise tighten
            (
                r"our December~2026 retrieval of the full 67.9\,MB TSV contains 43,078 rows and 5,076 negative-inhibition rows.",
                r"our December~2026 retrieval of the full 67.9\,MB TSV contains 43,153 raw records deduplicating to 43,078 unique IDs and 5,076 negative-inhibition rows.",
            ),
            (
                r"On the methodological side, \texttt{DataSAIL}~\cite{joeres2025datasail} formalized leakage-aware partitioning for bioinformatics, \texttt{SpanSeq}~\cite{florensa2024spanseq} partitions biological sequence databases by similarity to avoid leakage between development and test sets, and \texttt{Refnd}~\cite{lavertu2026refnd} grounds the splitting of relational datasets in a formal model of how relational structure arises.",
                r"On the methodological side, \texttt{DataSAIL}~\cite{joeres2025datasail}, \texttt{SpanSeq}~\cite{florensa2024spanseq}, \texttt{Refnd}~\cite{lavertu2026refnd}, and \texttt{ReLaG}~\cite{lavertu2026relag} construct similarity- or latent-relation-aware splits; our protocol is complementary, certifying the exact minimal purge $P_{\min}$ and ranking sensitivity induced by any fixed source partition and declared overlap relation. Recent siRNA work also examines encoding-imposed representational floors~\cite{khodagholi2026encoding} and compact thermodynamic predictors~\cite{sacco2026silscore}.",
            ),
            # Sec 2.1: Withdraw embedded-newline claim (A5) + fix Zenodo 702/611/151 (A6)
            (
                r"The one-row difference comes from a single embedded-newline record in \texttt{PNPLA3}/\texttt{FAM\_12} and is reconciled in Supplementary Note~S1.1.",
                r"The one-row roster difference traces to merging an 18.86\,MB partial bulk TSV with the 12 per-gene TSVs on Windows (where \texttt{PNPLA3} record \texttt{011-04-02-03888-1n-24h-32.32} in \texttt{FAM\_12} appears at the final parsed bulk row without an embedded newline and drops out; exact file SHA-256 hashes in Supplementary Note~S1.1).",
            ),
            (
                r"found 762 corrected HeLa records present only on Zenodo (\texttt{Takayuki}: 702, \texttt{Shabalina}: 45, \texttt{ui-tei}: 10, \texttt{harborth}: 5; flagged by \texttt{sequence\_correction} and \texttt{hela\_aligned}) and 611 rows present only in the legacy mirror (net $+151$).",
                r"found 762 records present only on Zenodo (\texttt{Takayuki}: 702 carrying \texttt{sequence\_correction}, plus 60 additional \texttt{hela\_aligned} records: \texttt{Shabalina} 45, \texttt{ui-tei} 10, \texttt{harborth} 5) replacing 611 legacy rows (net $+151$).",
            ),
            # Sec 2.3: fixed-partition P_min + inner-fit variation + withdraw embedded-newline (A4/A5)
            (
                r"so that $|\mathcal{T}_{\mathrm{matched}}| = |\mathcal{T}_{\mathrm{purged}}|$ exactly. The Ridge contrast (\texttt{B2$-$B1}, comparing sequence-plus-modification Ridge \texttt{B2} against sequence-only Ridge \texttt{B1}, both with dose terms; 20 matched seeds) ran on the 31,139-row Linux roster, whereas the neural contrasts (\texttt{B3}/\texttt{B4}/\texttt{M1}, 9 prime seeds per arm) and Gate~3 ran on the 31,138-row Windows roster; the two rosters differ only by the single embedded-newline \texttt{PNPLA3}/\texttt{FAM\_12} row (Supplementary Note~S1.1).",
                r"so that outer development sizes satisfy $|\mathcal{T}_{\mathrm{matched}}| = |\mathcal{T}_{\mathrm{purged}}|$ exactly (though arm- and seed-dependent 15\% cluster-blocked inner validation causes actual gradient-fitted row counts to vary; Supplementary Table~\ref{tab:gate2_assumptions}). The Ridge contrast (\texttt{B2$-$B1}, 20 matched seeds) ran on the 31,139-row Linux roster, whereas neural contrasts (9 prime seeds/arm) and Gate~3 ran on the 31,138-row Windows roster differing by one \texttt{PNPLA3}/\texttt{FAM\_12} record (Supplementary Note~S1.1). Note that $P_{\min}(\pi)$ is minimal solely for the fixed partition $\pi$ and declared antisense 15-mer overlap (residual passenger-strand overlap is quantified in Section~\ref{sec:res_forensics}).",
            ),
            # Sec 2.4: B3 full-string summary distinction (A6)
            (
                r"and consume identical $[50, 22]$ per-position duplex tensors (Table~\ref{tab:capacity}).",
                r"; positional models consume identical $[50, 22]$ per-position duplex tensors while \texttt{B3} consumes a 72-d summary from full strings (Table~\ref{tab:capacity}).",
            ),
            # Sec 3.1: 9-anchor feasibility qualifier + diagonal known-variance GLS qualifier
            (
                r"so nine targeted anchor observations close every identifiability gap.",
                r"so nine targeted anchor observations represent the algebraic minimum to close every identifiability gap, conditional on feasible and scientifically comparable cross-component cells (which may be infeasible across non-molar strata).",
            ),
            (
                r"In a post hoc simulation sensitivity using the exact known cell-mean variances ($V_e = 36/n_e$ on original cells and $64/n_e$ on batched bridging cells; Supplementary Table~\ref{tab:pnpla3_gls}),",
                r"In a post hoc simulation sensitivity using the exact known diagonal cell-mean variances ($V_e = 36/n_e$ on original cells and $64/n_e$ on independently batched bridging cells, with zero cross-cell error covariance under the simulation design; Supplementary Table~\ref{tab:pnpla3_gls}),",
            ),
            # Sec 3.2: K4 PNPLA3 wording + Table 5 caption embedded-newline fix
            (
                r"and from genuine cross-patent re-testing (\texttt{PNPLA3} control, \texttt{K4}$=0$).",
                r"and from cross-patent sequence reuse without detected \texttt{K4} duplication (\texttt{PNPLA3} control, \texttt{K4}$=0$).",
            ),
            (
                r"(differing by 1 embedded-newline row; Supplementary Note~S1.1)",
                r"(differing by 1 \texttt{PNPLA3}/\texttt{FAM\_12} row; Supplementary Note~S1.1)",
            ),
            # Sec 3.5: fixed-DL weight-estimation uncertainty qualifier
            (
                r"simultaneous $t_8$ coverage applies across the two contrasts at each fixed $\tau^2$ rather than uniformly over the curve (Table~\ref{tab:eb}, Figure~\ref{fig:eb}).",
                r"simultaneous $t_8$ coverage applies pointwise at each fixed $\tau^2$ across the two contrasts rather than uniformly over the curve, and fixed-$\hat\tau^2_{\mathrm{DL}}$ intervals omit weight-estimation uncertainty (Table~\ref{tab:eb}, Figure~\ref{fig:eb}).",
            ),
            # Sec 3.6: factual fix on zero-shot concordance target labels + LightGBM + 5 eligible siRBench predictors lead
            (
                r"Zero-shot $A_h$ and $\tau_b$ require no target labels; only the separate supervised recalibration step fits parameters to external \texttt{siRBench} labels,",
                r"Zero-shot prediction requires no target-label fitting, whereas concordance scoring ($A_h$, $\tau_b$) necessarily uses the held-out target outcomes; only the separate supervised recalibration step fits parameters to external \texttt{siRBench} labels,",
            ),
            (
                r"and statistically tied with \texttt{B4\_Pos1D\_SeqMod} ($-0.04\text{ pp}$, $[-0.52,+0.44]$) and \texttt{M3\_ModGNN\_NoCrossEdge} ($-0.10\text{ pp}$, $[-0.54,+0.35]$). Against \texttt{M1\_ModGNN\_Full}, \texttt{LightGBM\_L1} reproduces the same estimand and leverage reversal: $-1.18\text{ pp}$ ($[-1.50,-0.85]$) under Equal-Family weighting, $-0.54\text{ pp}$ ($[-0.84,-0.23]$) at the shared \texttt{M1$-$B4} empirical-Bayes grid point ($\tau^2=0.051497$), collapsing to null upon \texttt{FAM\_10} deletion ($-0.29\text{ pp}$, $[-0.62,+0.03]$),",
                r"and inconclusive against \texttt{B4\_Pos1D\_SeqMod} ($-0.04\text{ pp}$, $[-0.52,+0.44]$) and \texttt{M3\_ModGNN\_NoCrossEdge} ($-0.10\text{ pp}$, $[-0.54,+0.35]$), as both intervals span zero and cross $-0.50\text{ pp}$. Against \texttt{M1\_ModGNN\_Full}, \texttt{LightGBM\_L1} reproduces the same estimand and leverage reversal: $-1.18\text{ pp}$ ($[-1.50,-0.85]$) under Equal-Family weighting, $-0.54\text{ pp}$ ($[-0.84,-0.23]$) at the shared \texttt{M1$-$B4} empirical-Bayes grid point ($\tau^2=0.051497$), attenuating to $-0.29\text{ pp}$ ($[-0.62,+0.03]$, spanning zero) upon \texttt{FAM\_10} deletion,",
            ),
            (
                r"confirming that neither the compact-feature ceiling nor the cross-benchmark reversal is specific to neural models.",
                r"confirming that this cross-benchmark reversal is not specific to neural models.",
            ),
            (
                r"On identical frozen predictions, switching from Equal-Row to Equal-Source MAE flips Rank~1 and Rank~2 (\texttt{iscore\_2007\_calibrated} $11.99$ vs.\ \texttt{guide\_thermodynamic\_ridge} $12.24\text{ pp}$ $\to$ $20.41$ vs.\ $20.05\text{ pp}$) and produces 6 tabulated loss-based pairwise inversions across MAE/MedAE columns (plus 4 under untabulated Equal-Cell-Line MAE), while switching to within-source $A_h$ produces 8 metric-shift inversions (moving \texttt{guide\_ridge} from Rank~4 to Rank~1 and \texttt{iscore\_2007\_calibrated} from Rank~1 to Rank~5). The two \texttt{iscore\_2007} predictors are excluded from \texttt{siRBench}'s own primary ranking because of \texttt{Huesken} training-data overlap~\cite{tzimotoudis2026sirbench}; on the five remaining predictors, loss-based weighting preserves Rank~1 (\texttt{guide\_thermodynamic\_ridge}) while still swapping Ranks~2 and~3 under Equal-Source MAE (1 tabulated loss-based inversion, plus 1 under untabulated Equal-Cell-Line MAE), and switching to within-source $A_h$ produces 2 metric-shift inversions that drop Equal-Row Rank~1 (\texttt{guide\_thermodynamic\_ridge}, $A_h=0.7073$) to Rank~3 behind \texttt{guide\_ridge} ($0.7096$) and \texttt{thermodynamic\_ridge} ($0.7078$).",
                r"Because \texttt{siRBench} excludes both \texttt{iscore\_2007} predictors from its primary ranking due to \texttt{Huesken} training-data overlap~\cite{tzimotoudis2026sirbench}, we lead with the five eligible predictors: on identical frozen predictions, loss-based weighting preserves Rank~1 (\texttt{guide\_thermodynamic\_ridge}) while swapping Ranks~2 and~3 under Equal-Source MAE (1 tabulated loss-based inversion, plus 1 under untabulated Equal-Cell-Line MAE), and switching to scale-free within-source $A_h$ produces 2 metric-shift inversions that drop Equal-Row Rank~1 (\texttt{guide\_thermodynamic\_ridge}, $A_h=0.7073$) to Rank~3 behind \texttt{guide\_ridge} ($0.7096$) and \texttt{thermodynamic\_ridge} ($0.7078$). In the full seven-predictor archive sensitivity, Equal-Row to Equal-Source MAE also flips Rank~1 and Rank~2 (\texttt{iscore\_2007\_calibrated} $11.99$ vs.\ \texttt{guide\_thermodynamic\_ridge} $12.24\text{ pp}$ $\to$ $20.41$ vs.\ $20.05\text{ pp}$), yielding 6 tabulated loss-based inversions (plus 4 untabulated Equal-Cell-Line) and 8 separate $A_h$ metric-shift inversions.",
            ),
            # Sec 3.7: COMPLETE 5-model Arm A + 4-model Arm B + Table 10 + A2/A3/A4 fixes
            (
                r"Crucially, repair does not merely reverse Equal-Family; it collapses all four \texttt{M1$-$B4} estimands toward zero and erases the locked 5th-to-1st Equal-Cluster flip ($-0.51 \to +0.02\text{ pp}$, practical equivalence; \texttt{M1$-$M3} $-0.38 \to -0.02\text{ pp}$), because Bug~\#1 inflated Equal-Family while Bug~\#2 (including \texttt{FAM\_32}, $d_{32}$ $-8.94 \to -0.59\text{ pp}$) pushed Equal-Cluster in the opposite direction. Exact 45-family decomposition attributes $70.4\%$ ($-0.99/-1.40\text{ pp}$) of the \texttt{M1$-$B4} Equal-Family shift and $64.7\%$ ($-0.91/-1.41\text{ pp}$) of \texttt{M1$-$M3} to singleton \texttt{FAM\_10} alone (\texttt{M1} MAE $63.46 \to 13.89\text{ pp}$; $d_{10}$ flips $+35.41 \to -9.02$ and $+26.64 \to -14.42\text{ pp}$), whereas the remaining 44 families (\texttt{LOFO} without \texttt{FAM\_10}, including \texttt{FAM\_06} at $3.6\%$--$4.9\%$) collapse to practical equivalence ($-0.07$ and $-0.01\text{ pp}$), matching Equal-Row ($+0.04$/$-0.04$), Equal-Cluster ($+0.02$/$-0.02$), and DL-EB ($-0.01$/$-0.09\text{ pp}$). As a built-in internal control, cross-edge-free \texttt{B4} and \texttt{M3} shift by at most $0.21\text{ pp}$ overall ($\le 0.19\text{ pp}$ across the 20 strictly input-unchanged families; \texttt{B4} $+0.04$, \texttt{M3} $+0.19\text{ pp}$), bounding re-implementation drift well below the Equal-Family ($-1.40\text{ pp}$), Equal-Cluster ($+0.53\text{ pp}$), and \texttt{M1$-$M2} ($-1.15\text{ pp}$) swings while leaving the smaller Equal-Row ($-0.12\text{ pp}$) and MedAE ($+0.13\text{ pp}$) moves within drift; the largest non-\texttt{FAM\_10} contrast swing occurs in strictly input-unchanged \texttt{FAM\_44} ($n=43$; \texttt{M1$-$B4} $+10.51 \to -1.93\text{ pp}$ while \texttt{B4}/\texttt{M3} move $\le 0.21\text{ pp}$), reflecting indirect retraining propagation from repaired cross-strand training edges to held-out families.",
                r"Extending Arm~A to all five models (adding \texttt{B3\_MLP\_SeqMod}, 405 total fits; Table~\ref{tab:locked_vs_repaired}, row-level OOF archived at SHA-256 \texttt{80a5356c...}) resolves the complete corrected ranking: \texttt{B3} now ranks 1st/5 under all three weighting estimands ($22.544$ Equal-Family, $24.184$ Equal-Row, $24.355$ Equal-Cluster), and \texttt{M1}'s locked 5th-to-1st reversal collapses to 2nd/5 (Equal-Family) vs.\ 3rd/5 (Equal-Row and Equal-Cluster). The original \texttt{M1$-$B4} Equal-Cluster advantage shrinks from $-0.51$ to $+0.02\text{ pp}$ (exploratory 97.5\% marginal CI $[-0.43,+0.47]$, inside $\pm0.50\text{ pp}$), whereas \texttt{M1$-$M3} Equal-Cluster ($-0.38 \to -0.02\text{ pp}$, $[-0.70,+0.66]$) and Equal-Row ($-0.04\text{ pp}$, $[-0.68,+0.60]$) remain inconclusive. Arithmetic 45-family decomposition of the joint repair assigns $70.4\%$ ($-0.99/-1.40\text{ pp}$) of the \texttt{M1$-$B4} Equal-Family shift and $64.7\%$ ($-0.91/-1.41\text{ pp}$) of \texttt{M1$-$M3} to \texttt{FAM\_10} (\texttt{M1} MAE $63.46 \to 13.89\text{ pp}$; $d_{10}$ flips $+35.41 \to -9.02$ and $+26.64 \to -14.42\text{ pp}$), while 44-family \texttt{LOFO} means lie near zero ($-0.07$ and $-0.01\text{ pp}$; without a factorial repair design, individual causal shares of Bugs~\#1 and~\#2 are not separately identified). Note that \texttt{FAM\_10} is a preprocessing-created singleton: its two source records in \texttt{CN114685585A} (\texttt{GLY-Ac} vs.\ \texttt{GLY-iBu}, $92.43\%$ vs.\ $93.14\%$) represent distinct conjugates whose normalized modification tokens coincide, so Arm~B's group mean is a representation-dependent sensitivity rather than biological replicate equivalence. Cross-edge-free \texttt{B4} and \texttt{M3} serve only as descriptive reference models (shifting $\le 0.21\text{ pp}$ overall and $\le 0.19\text{ pp}$ across the 20 strictly input-unchanged families) rather than an upper bound on \texttt{M1} drift, as shown by input-unchanged \texttt{FAM\_44} ($n=43$; \texttt{M1$-$B4} $+10.51 \to -1.93\text{ pp}$ via indirect retraining propagation)." + TABLE_10_TEX,
            ),
            (
                r"3 strands exceeding 27~nt ($0.0096\%$), 9 \texttt{Adenine} tokens in \texttt{FAM\_38} ($0.029\%$), sense-strand 15-mer residual overlap under antisense-only clustering (Track~1: $583/31{,}139 = 1.87\%$ [6 exact]; Track~2: $949/31{,}139 = 3.05\%$ [37 exact]; $97.3\%$ from single-nt antisense wobble/mismatches preserving mRNA-matched passenger strands),",
                r"3 rows (5 strands) exceeding 27~nt ($0.0096\%$ of rows), 9 \texttt{Adenine} tokens in \texttt{FAM\_38} ($0.029\%$), sense-strand 15-mer residual overlap under antisense-only clustering (Windows 31,138 parsed 25-nt strands: Track~1 $585/31{,}138 = 1.88\%$ [15 exact], Track~2 $564/31{,}138 = 1.81\%$ [44 exact]; Linux 31,139 full-string reconstruction: Track~1 $583/31{,}139 = 1.87\%$ [6 exact], Track~2 $949/31{,}139 = 3.05\%$ [37 exact]),",
            ),
            # Discussion: prespecified wording + Failure Taxonomy + 801 entries + Limitations A5/A4 updates
            (
                r"They do not: every primary and secondary metric we report is pre-specified before unblinding, computed exactly on frozen predictions, and reproducible to machine precision.",
                r"They do not: every locked primary metric is pre-specified before unblinding and computed deterministically on frozen predictions (with post hoc exploratory curves and replays clearly quarantined).",
            ),
            (
                r"while Bug~\#2 pushed Equal-Cluster in the opposite direction to synthesize the locked 5th-to-1st flip. Pre-unblinding discipline forbids silently overwriting the locked \texttt{v1.2.2} record once an upstream defect surfaces; freezing the original verdict while publishing full post hoc sensitivity (Arm~A/B) is the only non-selective path, demonstrating that even our own locked, pre-unblinding, leakage-audited verdict---and its signature 5th-to-1st Equal-Cluster flip---did not survive scrutiny of its own input representation",
                r"while joint repair attenuated both primary Equal-Family contrasts and restored \texttt{B3} to 1st/5 across all three MAE weightings (Table~\ref{tab:locked_vs_repaired}). Pre-unblinding discipline forbids silently overwriting the locked \texttt{v1.2.2} record once an upstream defect surfaces; freezing the original verdict while publishing full post hoc sensitivity (Arm~A/B) is the only non-selective path, demonstrating that even our own locked, pre-unblinding, leakage-audited verdict did not survive scrutiny of its own input representation",
            ),
            (
                r"\paragraph{Executable Five-Step Problem Solving Protocol.}",
                FAILURE_TAXONOMY_TEX + "\n" + r"\paragraph{Executable Five-Step Problem Solving Protocol.}",
            ),
            (
                r"reconciling all 677 manuscript table entries.",
                r"reconciling all 801 manuscript table entries (Tables 1--10 and S1--S7).",
            ),
            (
                r"and \texttt{CMsiRNAdb} exhibits a one-row OS newline difference (31,138 Windows vs.\ 31,139 Linux; Supplementary Note~S1.1).",
                r"and the Windows 31,138-row roster differs by one \texttt{PNPLA3}/\texttt{FAM\_12} record from the full-TSV Linux 31,139-row roster due to partial-bulk merging (Supplementary Note~S1.1).",
            ),
            (
                r"(which left $1.87\%$ Track~1 / $3.05\%$ Track~2 sense-strand overlap)",
                r"(which left $1.88\%$ Track~1 / $1.81\%$ Track~2 Windows parsed sense-strand overlap, and $1.87\%$ / $3.05\%$ on Linux full strings)",
            ),
            (
                r"covering the 3 strands $>27\text{ nt}$",
                r"covering the 3 rows (5 strands) $>27\text{ nt}$",
            ),
            (
                r"current \texttt{main} adds post-proposal \texttt{v1.2.6} audits, representation forensics, and prose refinements without minting a new DOI",
                r"current \texttt{main} adds post-proposal \texttt{v1.2.7} audits, complete 5-model representation replays with row-level OOF (\texttt{80a5356c...}), and provenance ledgers without minting a new DOI",
            ),
            # Note S1.1: Replace embedded-newline explanation with verified A5 partial-bulk provenance + SHA-256!
            (
                r"""\paragraph{S1.1 \texttt{CMsiRNAdb} One-Row OS Newline Reconciliation (31,138 vs.\ 31,139).}
The locked SAP specifies 31,139 rows based on Linux TSV parsing (used in Ridge Experiment~1), whereas the Windows RTX~4080 runs (neural Extension~A and Gate~3) parsed 31,138 rows because of a single embedded newline in \texttt{PNPLA3} (\texttt{FAM\_12}).""",
                r"""\paragraph{S1.1 \texttt{CMsiRNAdb} One-Row Roster Provenance Reconciliation (31,138 vs.\ 31,139).}
The locked SAP specifies 31,139 rows from the full 67.9\,MB Linux TSV (used in Ridge Experiment~1), whereas the Windows RTX~4080 runs (neural Extension~A, Gate~3, and Arm~A/B) evaluated 31,138 rows (roster ID SHA-256 \texttt{546af921...}). Forensic hashing (\texttt{ae2\_a5\_provenance\_audit.json}) withdraws our earlier embedded-newline attribution: the Windows cache merged an 18.86\,MB partial \texttt{CMsiRNA\_data\_update.tsv} (10,908 parsed rows; SHA-256 \texttt{19e21b6b...}) with the 12 per-gene TSVs (yielding 43,078 unique merged IDs), and the single absent \texttt{PNPLA3}/\texttt{FAM\_12} record (\texttt{011-04-02-03888-1n-24h-32.32}, \texttt{CN115176007A}) sits at the final parsed row (10,908) of that partial bulk file with \emph{no} embedded newline before dropping out of \texttt{S5\_mod}.""",
            ),
            # Note S1.2: 702 corrected + 60 additional
            (
                r"identified 762 Zenodo-only corrected HeLa records (\texttt{Takayuki}: 702, \texttt{Shabalina}: 45, \texttt{ui-tei}: 10, \texttt{harborth}: 5) and 611 legacy Hugging Face-only rows (net $+151$).",
                r"identified 762 Zenodo-only records (\texttt{Takayuki}: 702 with \texttt{sequence\_correction}, plus 60 additional \texttt{hela\_aligned} records: \texttt{Shabalina} 45, \texttt{ui-tei} 10, \texttt{harborth} 5) replacing 611 legacy Hugging Face rows (net $+151$).",
            ),
            # Note S3: 677 -> 801
            (
                r"\textbf{Verify all 677 manuscript table entries:} \texttt{make verify} (runs \texttt{methods/\allowbreak multi-source-regression/\allowbreak reviewer/\allowbreak verify\_tables.py -{}-strict}; expected final line: \texttt{677/677 numerical entries matched}).",
                r"\textbf{Verify all 801 manuscript table entries:} \texttt{make verify} (runs \texttt{methods/\allowbreak multi-source-regression/\allowbreak reviewer/\allowbreak verify\_tables.py -{}-strict}; expected final line: \texttt{801/801 numerical entries matched}).",
            ),
            # Table S6: remove unsupported "lower-bound"
            (
                r"\texttt{training\_mean} is a dummy lower-bound baseline.",
                r"\texttt{training\_mean} is a dummy constant baseline.",
            ),
            # Table S7: withdraw drift bound, marginal 97.5% intervals, 3 rows (5 strands), Windows passenger overlap + append S8 & S9!
            (
                r"cross-edge-free \texttt{B4}/\texttt{M3} shift $\le 0.21\text{ pp}$ overall ($\le 0.19\text{ pp}$ on the 20 strictly input-unchanged families), bounding re-implementation drift.",
                r"cross-edge-free \texttt{B4}/\texttt{M3} serve as descriptive reference models (shifting $\le 0.21\text{ pp}$ overall and $\le 0.19\text{ pp}$ on the 20 strictly input-unchanged families).",
            ),
            (
                r"Intervals are paired simultaneous 95\% $t_{8,0.9875}$ intervals over nine prime seeds (pp; negative favors \texttt{M1});",
                r"Intervals are exploratory paired marginal 97.5\% $t_{8,0.9875}$ intervals over nine prime seeds (Bonferroni simultaneous 95\% coverage applies only to a two-contrast family; negative favors \texttt{M1});",
            ),
            (
                r"3 strands $>27\text{ nt}$ ($0.0096\%$)",
                r"3 rows (5 strands) $>27\text{ nt}$ ($0.0096\%$)",
            ),
            (
                r"\bibliographystyle{unsrtnat}",
                TABLES_S8_S9_TEX + "\n" + r"\bibliographystyle{unsrtnat}",
            ),
        ],
    )

    # 4. Sync verify_pdf.py prose claim checks to match patched main.tex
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
    print("\nAll AE2 v1.2.7 A/B patches, Table 10, Failure Taxonomy, and Tables S8-S9 applied cleanly.")


if __name__ == "__main__":
    main()
