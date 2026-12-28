# When Do Benchmark Rankings Survive Scrutiny?

Public code, statistical analysis plan, mathematical compendium, and reproducibility artifacts for:

> **When Do Benchmark Rankings Survive Scrutiny? Identifiability, Leakage, and Estimand Sensitivity in Multi-Source siRNA Potency Prediction**  
> Bowen Liu (School of Mathematics, South China University of Technology) & Deyou Tang\* (School of Software Engineering, South China University of Technology; Corresponding author: `dytang@scut.edu.cn`)

All experiments rely exclusively on two public benchmarks: `CMsiRNAdb` (He et al., *BMC Bioinformatics*, 2026) and the authoritative Zenodo v4 release of `siRBench` (`doi:10.5281/zenodo.23457018`, $N = 4{,}098$).

---

## Quickstart

Python >= 3.10, CPU only. Use a virtual environment. PDF verification also needs TeX Live (pdflatex and bibtex) and Poppler. Run the following in a new directory.

```bash
git clone https://github.com/MatFaye/lab.git && cd lab
pip install -r requirements.txt
sap-eval leverage --roster methods/multi-source-regression/stage5_eval/unblinded_out/stage5_split_rosters.csv.gz
make verify      # 801/801 numerical entries matched
make test        # 200 + 63 + 52 = 315 passed
make replay-oof  # both primary contrasts from 450 frozen model/fold/seed/track cells
make verify-pdf  # verify release PDF SHA-256, vector figures, prose claims, and clean rebuild
make all         # run verify + test + replay-oof + verify-pdf in one command
```

- `make verify` runs [`verify_tables.py`](methods/multi-source-regression/reviewer/verify_tables.py) `--strict`, reconciling 801 displayed numerical entries in `manuscript/main.tex` against the archived outputs.
- `make test` runs the unit tests of `sap_evaluator`, `tabular-audit`, and `sirna-audit`.
- `make replay-oof` checks 450 cells against the public outer test rosters. The archive does not identify the inner training sets. See the [five-step guide](methods/multi-source-regression/REPRODUCIBILITY.md) for scope, model mappings and the optional Ridge control.
- Optional `make figures` requires matplotlib and runs [`generate_figures_v120.py`](methods/multi-source-regression/manuscript/generate_figures_v120.py) to regenerate all vector publication figures (Figures 2–5 and S1).
- `make verify-pdf` runs [`verify_pdf.py`](methods/multi-source-regression/reviewer/verify_pdf.py) to check the release PDF digest, vector-only embedding, recomputed prose claims, and a clean `pdflatex`/`bibtex` rebuild.
- `requirements.txt` also installs the three CLI entry points: `sap-eval`, `sirna-audit`, and `tabular-audit`.
- If `python3` is older than 3.10, name an interpreter explicitly, e.g. `make test PYTHON=python3.12`.

[Replay the Track 1 post hoc audit on CPU](methods/multi-source-regression/reviewer/v127/README.md) to check 2,522,178 predictions and the paired contrasts. [Table ledger](methods/multi-source-regression/reviewer/table-ledger-v127.csv) · [Artifact manifest](methods/multi-source-regression/reviewer/v127/manifest.csv).

---

## Repository Layout

### 1. Manuscript & Mathematical Compendium (`methods/multi-source-regression/`)
- [`manuscript/main.tex`](methods/multi-source-regression/manuscript/main.tex) & [`manuscript/references.bib`](methods/multi-source-regression/manuscript/references.bib) — LaTeX source of the main text and Supplementary Notes S1–S4, with bibliography; Figure 1 is native TikZ inside `main.tex`.
- `manuscript/fig2_gate1_pnpla3_bridging.pdf`, `fig3_gate2_overlap_shift.pdf`, `fig4_estimand_and_4intervals.pdf`, `fig5_sirbench_external_validity.pdf`, `fig6_eb_specification_curve.pdf` — Vector publication Figures 2–5 and S1, regenerated from archived outputs by [`manuscript/generate_figures_v120.py`](methods/multi-source-regression/manuscript/generate_figures_v120.py). `fig3_estimand_and_4intervals.png` is the v4 raster artwork retained for historical reference.
- [`MATHEMATICAL_FRAMEWORK_UNIFIED_20261224.md`](methods/multi-source-regression/MATHEMATICAL_FRAMEWORK_UNIFIED_20261224.md) — Unified mathematical and statistical compendium (Theorems 1–4, Corollary 1, Proposition 1, named algebraic identities, and statistical claim guardrails).
- [`PRE_UNBLINDING_SAP_20261224.md`](methods/multi-source-regression/PRE_UNBLINDING_SAP_20261224.md) — Locked pre-unblinding Statistical Analysis Plan (`2026-12-24 08:49:30 UTC`).
- [`REPRODUCIBILITY.md`](methods/multi-source-regression/REPRODUCIBILITY.md) — End-to-end reproduction instructions.

### 2. Tested Reusable CLI Packages (315 unit tests, run by `make test`)
- [`methods/sirna-audit/`](methods/sirna-audit) — `sirna-audit` v0.2.0 (52 tests): RNA normalization (`--normalize-rna`), source $\times$ dose bipartite component auditing, $k$-mer Union-Find clustering, and Kish effective cluster size $C_{\mathrm{eff}}$.
- [`methods/tabular-audit/`](methods/tabular-audit) — `tabular-audit` v0.1.0 (63 tests, `mypy --strict`): domain-agnostic multi-source tabular benchmark auditor.
- [`methods/multi-source-regression/sap_evaluator/`](methods/multi-source-regression/sap_evaluator) — `sap_evaluator` v0.1.0, CLI `sap-eval` (200 tests, `mypy --strict`): locked-SAP confirmatory inference, exact rational-verified L1 affine recalibration, and six bootstrap streams.

**Standalone Companion Package:** [`MatFaye/bench-audit`](https://github.com/MatFaye/bench-audit) (`bench-audit` v0.1.0, MIT, NumPy-only, 136 unit tests) is an independent, domain-agnostic single-CLI package (`design`, `leverage`, `rankings`, `contract`) with opt-in replay adapters for `lab` tables. It is maintained separately outside this repository's locked 3-package / 315-test verification boundary.

### 3. Reviewer Notebooks & Automated Table Verification (`methods/multi-source-regression/reviewer/`)
Four executed walkthrough notebooks, one per gate plus external validity:
- [`01_Gate1_Identifiability_and_PNPLA3_Bridging.ipynb`](methods/multi-source-regression/reviewer/01_Gate1_Identifiability_and_PNPLA3_Bridging.ipynb)
- [`02_Gate2_Leakage_and_3Arm_Audit.ipynb`](methods/multi-source-regression/reviewer/02_Gate2_Leakage_and_3Arm_Audit.ipynb)
- [`03_Gate3_Locked_SAP_Estimands_and_FAM10.ipynb`](methods/multi-source-regression/reviewer/03_Gate3_Locked_SAP_Estimands_and_FAM10.ipynb)
- [`04_External_Validity_siRBench_ZenodoV4.ipynb`](methods/multi-source-regression/reviewer/04_External_Validity_siRBench_ZenodoV4.ipynb)
- [`verify_tables.py`](methods/multi-source-regression/reviewer/verify_tables.py) — Strict table verifier behind `make verify`.

### 4. Empirical Outputs & Execution Scripts (`methods/multi-source-regression/stage5_eval/` & `stage5_top_tier/`)
- `stage5_eval/v120_out/` — v1.2.2 outputs include the unified five-model replay and Table S11 estimates (`ext_b_all5_unified_replay.json`) and archived vectors (`ext_b_all5_sirbench_vectors.npz`). Earlier outputs include 20-seed Ridge $t_{19}$ intervals, nine paired Track 1 seed contrasts, empirical-Bayes specification curve (`compute_v120_cpu_diagnostics_and_a2.py`), Theorem 4 weighted cycle-space $F_W$ rejection rates (`compute_pnpla3_ftest_power.py`), and the post hoc exploratory `B3_MLP_SeqMod` and `M3_ModGNN_NoCrossEdge` transfers to Zenodo v4 `siRBench` (`ext_b_b3_exploratory.json`, `ext_b_m3_exploratory.json`).
- `stage5_eval/unblinded_out/` — Locked Track 1 & Track 2 SAP summaries, machine-verifiable $G_{\mathrm{FC}}$ split certificates, 4-interval bootstrap diagnostics, and replay exports.
- `stage5_eval/` — Controlled 3-arm Ridge audit intervention (`exp1`), 13-target graph resistance & `S0 -> S2` contamination audit (`exp2`), model capacity table, and stratified `K1–K4` duplicate forensics; `test_track2_support.py` adds 10 Track 2 regression tests (outside `make test`; needs `matplotlib`).
- `stage5_top_tier/` — RTX 4080 neural 3-arm audit (`Extension A`), `siRBench` frozen zero-shot + 5-fold L1 recalibration (`Extension B`), and the portable post hoc `B3` / `M3` transfer runners (`run_ext_b_b3_exploratory.py`, `run_ext_b_m3_exploratory.py`).

---

## Citation

Please cite via [`CITATION.cff`](CITATION.cff). Archived on Zenodo: release `v1.2.2` (`doi:10.5281/zenodo.25652557`) and concept DOI for all versions (`doi:10.5281/zenodo.25621488`).
