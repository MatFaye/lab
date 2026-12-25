# Multi-Source Regression Benchmark Audit & Evaluation Suite (`MatFaye/math@lab`)

Single source of truth for the independent methodology paper:  
**"Auditing Multi-Source Regression Benchmarks: Identifiability, Evaluation Validity and the Stability of Model Comparisons"**  
*(100% public benchmarks, completely decoupled from external/private course projects.)*

---

## 1. Directory Index

### A. Unified Mathematics, Statistical Reviews & Pre-Unblinding Lock (Domain-Abstracted)
- **`MATHEMATICAL_FRAMEWORK_UNIFIED_20261224.md`** — **Master mathematical & statistical compendium** integrating `identifiability.tex`, Locked SAP (`8742d747`), Astra Round 1 (`1460f75`) & Round 2 (`22ef4f5c`) proofs (joint feature absorption, cycle-space $q$ & cut-edge leverage $h_e \equiv 1$, exact $P_{\min}$ purge bound, exact covariance identity $\Delta_{\mathrm{row}} - \Delta_{\mathrm{macro}} = \operatorname{Cov}_G(n_g, d_g)/\bar n$, exact LOFO inversion $d_g = G\Delta - (G-1)\Delta_{-g}$, Binomial family-bootstrap multiplicity law $\mathbb{E}_*[\Delta^* \mid K_{10}=k]$, Owen 2007 width-ratio guardrail, and finalized claim rules).
- `identifiability.tex` — Formal 12-line linear-algebra proof of source $\times$ condition bipartite identifiability & gauge invariance.
- `statistical-review.pdf` & `main.tex` — Initial 6-page statistical review.
- `ASTRA_6_3_METHODOLOGY_AUDIT_BRIEF_20261224.md` — Domain-abstracted methodology audit brief (`dcacefa`).
- `PRE_UNBLINDING_SAP_20261224.md` — **Locked Pre-Unblinding Statistical Analysis Plan** (`8742d747`, UTC timestamp `2026-12-24 08:49:30 UTC`).
- `astra-6.3/`
  - `astra-preunblinding-review.pdf` & `equivalence_power.py` — 7-page pre-unblinding red-team review (`1460f75`).
  - `INDEPENDENT_EDITORIAL_REVIEW_20261224.md` — Independent fresh-eyes editorial review & P0/P1 checklist (`fefc4af`).
  - `POST_UNBLINDING_STATISTICAL_REVIEW_20261224.md` — Post-unblinding statistical verification & 8 prohibited-claim guardrails (`cedf554`).
  - `astra-postunblinding-review.tex` & `astra-postunblinding-review.pdf` — Final 6-page independent editorial & statistical audit (`22ef4f5c`, 8/10 verdict, `FAM_10` Binomial proof, updated 150-word Results paragraph).

### B. Production Open-Source Evaluation & Audit Packages (Domain-Abstracted)
- `sap_evaluator/` — `mypy --strict` + **190 pytest** production SAP evaluator & `sap-eval` CLI (`d840c66`, `6b338ce`).
- `../tabular-audit/` — `mypy --strict` + **63 pytest** general tabular benchmark audit CLI (`6b338ce`, all 3 audit bugs fixed).

### C. Empirical Execution, Unblinded Tables & Publication Figures (`stage5_eval/` & `stage5_top_tier/`)
- **Unblinded 450-Run SAP Outputs (`stage5_eval/unblinded_out/`)**:
  - `sap_unblinded_summary.md` & `sap_unblinded_analysis.json` — Locked Track 1 & Track 2 results (`3f05207`).
  - `stage5_split_certificates.json` — Machine-verifiable $G_{\mathrm{FC}}$ fold certificates (`Track 1: 5/5 PASS`, $P_{\min} = 34{,}406 \equiv \mathrm{RealizedPurge}$).
  - `diagnostics_summary.md` & `diagnostics_summary.json` — 4-interval uncertainty decomposition, exact $\operatorname{Cov}_G(n_g, d_g)/\bar n$ verification, LOFO diagnostics (`f699189`).
  - `fig_forest_4intervals.png` — 300 dpi 4-interval forest plot (paired $t_8$, seed-only, family-only, crossed).
  - `fig_family_scatter_3panel.png` — 300 dpi family-level $\log_{10}(n_g)$ vs. $d_g$ 3-panel scatter.
- **Controlled Audit Intervention & Graph Design Experiments (`stage5_eval/`, `5c13834`)**:
  - `exp1_controlled_audit_intervention_summary.md` & `.csv` / `.json` — Fixed common-test-set 3-arm Ridge audit intervention (`Original` / `Purged` / 20-seed `Matched_removal`).
  - `exp2_graph_resistance_and_s0s2_summary.md`, `cmsirnadb_13genes_cycle_rank.csv`, `pnpla3_resistance_and_cycle_mc.csv`, `cmsirnadb_s0_vs_s2_common_support.json` — 13-stratum $(E, |I|, |J|, K, q)$, effective resistance $b^\top L^+ b$, equal-budget redundant-cycle 200-rep MC, and `S0 -> S2` contamination propagation audit.
  - `model_capacity_and_architecture_table.md` & `.csv` — Exact nominal/active parameter counts (`B4 == M3 == 56,194`) and receptive fields.
  - `cmsirnadb_43078_duplicate_stratified.csv` & `cmsirnadb_43078_duplicate_forensic.json` — Stratified `K1–K4` cross-source duplicate counts.
  - `run_post_unblinding_diagnostics.py`, `export_stage5_oof_and_certificates.py`, `evaluate_stage5_sap_post_unblinding.py`, `run_exp1_controlled_audit_intervention.py`, `run_exp2_graph_resistance_and_s0s2_support.py`.
- **Gold-Standard Extensions A & B (`stage5_top_tier/`, `c5c1765`)**:
  - `run_top_tier_4080_extensions.py`, `TopTier_4080_NeuralAudit_and_siRBench.ipynb`, `README.md` — 3-arm neural audit intervention (`B3`/`B4`/`M1`, 270 jobs) and external Benchmark B frozen zero-shot + separate L1 affine recalibration (135 jobs).

### D. Dossiers, Strategy & Companion Tools (Internal / Domain-Specific)
- `FINAL_PAPER_DOSSIER_20261224.md` — Consolidated paper dossier (`3c7e013`).
- `TOP_TIER_UPGRADE_PLAN_AND_AE_REVIEW_20261224.md` — AE review synthesis & Gold-Standard upgrade plan (`592d455`).
- `STANDALONE_PAPER_BLUEPRINT_AND_BOUNDARY_20261223.md` — Asset-separation boundary & independent paper blueprint.
- `PAPER_STRATEGY_AND_TOOL_USAGE_20261224.md` — Full 4-layer strategy, tool usage guide, and asset ledger.
- `fig2_public_bipartite_audit.png` & `fig3_spec_curve_13genes.png` — Public benchmark audit figures (43,078-row edition).
- `../sirna-audit/` — `sirna-audit v0.2.0` domain CLI package (`a4aa4c8`).

---

## 2. Key Verified Milestones
1. **Pre-Unblinding SAP Lock (`8742d747`)**: 450/450 finite runs; Track 1 `5/5 PASS`; `M1−B4` (`+1.14 pp`, sim. 95% CI `[+0.59, +1.68]`) and `M1−M3` (`+1.08 pp`, `[+0.58, +1.58]`) both establish `MATERIAL_INFERIORITY` under the locked conditional estimand.
2. **Estimand, Leverage & Bootstrap Anatomy (`f699189`, `22ef4f5c`)**: Deterministic `B2 − B1` reverses sign from `-1.68 pp` (macro) to `+0.43 pp` (row-weighted); `M1 − B4` shifts from `+1.136` (family-macro) to `+0.155` (row-weighted) to `-0.508` (cluster-macro, descriptive); `FAM_10` ($n=1$, $692\times$ weight) has implied $d_{10} = +35.40 / +26.65\text{ pp}$ and Binomial multiplicity law $\mathbb{E}_*[\Delta^* \mid K_{10}=k] = 0.357 + 0.779k$; Family-only bootstrap width (`3.469 pp`) is **$4.75\times$** Seed-only (`0.731 pp`) and reaches **$93.5\%$** of Crossed width (`3.710 pp`).
3. **Controlled Audit Intervention (`5c13834`)**: Fixed common test set `Original -> Purged` shifts `B2 − B1` by `+0.75 pp` (macro; incremental overlap-targeted effect $\mathcal{B}_{\mathrm{matched}} = +0.4777\text{ pp}$, $63.8\%$) and flips sign under row-weighted MAE (`-0.14 -> +0.40 pp`; $\mathcal{B}_{\mathrm{matched}} = +0.5060\text{ pp}$, $94.5\%$).
4. **Graph Redundancy & Contamination Propagation (`5c13834`)**: Equal-budget `+1` redundant cycle cuts max effective-resistance variance $9.0\%$, lowers bridge leverage $1.000 \to 0.554$, cuts misspecified OffMAE $13.1\%$–$15.2\%$, and triggers residual alarms; raw `S0` contamination corrupts `18,934 / 38,002` ($49.82\%$) clean retained rows (`>300.39 pp` error).
