# When Do Benchmark Rankings Survive Scrutiny?

Public code, statistical analysis plan, mathematical compendium, and reproducibility artifacts for:

> **When Do Benchmark Rankings Survive Scrutiny? Identifiability, Leakage, and Estimand Sensitivity in Multi-Source siRNA Potency Prediction**  
> Bowen Liu — School of Mathematics, South China University of Technology  
> Zenodo Archive (`v1.0.0`): [`doi:10.5281/zenodo.25621489`](https://doi.org/10.5281/zenodo.25621489)

All experiments rely exclusively on two public benchmarks: `CMsiRNAdb` (He et al., *BMC Bioinformatics*, 2026) and the authoritative Zenodo v4 release of `siRBench` (`doi:10.5281/zenodo.23457018`, $N = 4{,}098$).

---

## Repository Layout

### 1. Manuscript & Mathematical Compendium (`methods/multi-source-regression/`)
- `manuscript/main.tex` & `manuscript/references.bib` — Complete 14-page LaTeX manuscript source and bibliography.
- `manuscript/fig1_three_gate_framework.png` … `fig4_sirbench_external_validity.png` — Publication figures (300 dpi).
- `MATHEMATICAL_FRAMEWORK_UNIFIED_20261224.md` — Unified mathematical and statistical compendium (Theorems 1–2, Propositions 1–3, Lemmas 1–2, and statistical claim guardrails).
- `PRE_UNBLINDING_SAP_20261224.md` — Locked pre-unblinding Statistical Analysis Plan (`2026-12-24 08:49:30 UTC`).
- `REPRODUCIBILITY.md` — End-to-end reproduction instructions.

### 2. Tested Reusable CLI Packages (305 Core Unit Tests + 10 Track 2 Regression Tests)
- `methods/sirna-audit/` — `sirna-audit v0.2.0` (52 tests): RNA normalization (`--normalize-rna`), source $\times$ dose bipartite component auditing, $k$-mer Union-Find clustering, and Kish effective cluster size $C_{\mathrm{eff}}$.
- `methods/tabular-audit/` — `tabular-audit` (63 pytest tests, `mypy --strict`): domain-agnostic multi-source tabular benchmark auditor.
- `methods/multi-source-regression/sap_evaluator/` — `sap_evaluator` (190 pytest tests, `mypy --strict`): locked-SAP confirmatory inference, exact rational-verified L1 affine recalibration, and six bootstrap streams.

### 3. Reviewer Notebooks & Automated Table Verification (`methods/multi-source-regression/reviewer/`)
- `01_Gate1_Identifiability_and_Cycles.ipynb`
- `02_Gate2_Leakage_and_ThreeArm_Intervention.ipynb`
- `03_Gate3_Estimand_Reversal_and_FAM10.ipynb`
- `04_External_Validity_siRBench_ZenodoV4.ipynb`
- `verify_tables.py` — Automated strict verifier reconciling all 339 numeric table entries in `manuscript/main.tex` against archived outputs (`python3 reviewer/verify_tables.py --strict`).

### 4. Empirical Outputs & Execution Scripts (`methods/multi-source-regression/stage5_eval/` & `stage5_top_tier/`)
- `stage5_eval/unblinded_out/` — Locked Track 1 & Track 2 SAP summaries, machine-verifiable $G_{\mathrm{FC}}$ split certificates, 4-interval bootstrap diagnostics, and replay exports.
- `stage5_eval/` — Controlled 3-arm Ridge audit intervention (`exp1`), 13-target graph resistance & `S0 -> S2` contamination audit (`exp2`), model capacity table, and stratified `K1–K4` duplicate forensics.
- `stage5_top_tier/` — RTX 4080 neural 3-arm audit (`Extension A`) and `siRBench` frozen zero-shot + 5-fold L1 recalibration (`Extension B`) runners and archived outputs.

---

## Citation

Please see [`CITATION.cff`](CITATION.cff) or cite the Zenodo archive [`10.5281/zenodo.25621489`](https://doi.org/10.5281/zenodo.25621489).
