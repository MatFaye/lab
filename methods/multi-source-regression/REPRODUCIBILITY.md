# Reproducibility Guide (v1.2.2 DOI + main v1.2.7 Remediation)

The CPU checks cover **747/747** manuscript table entries (Tables 1--9 and S1--S7, including third-party Table S6), recomputed prose claims, vector figures, and **305/305** unit tests. The four reviewer notebooks run separately on CPU.

The [v1.2.2 Zenodo archive](https://doi.org/10.5281/zenodo.25652557) contains the frozen proposal release. Post-proposal audits and remediation commits on `main` retain that DOI without minting a new one.

---

## 1. One-Command Verification (CPU, < 1 Minute)

From the repository root (`lab/`), Python $\ge 3.10$:

```bash
pip install -r requirements.txt
make all
```

`make all` executes:
1. `make verify` — `methods/multi-source-regression/reviewer/verify_tables.py --strict` (**747/747 numerical entries matched** against archived outputs, covering core/new/v120/v122/v125 Table S6/v126 Table S7).
2. `make test` — `pytest -q` across all three reusable packages: `sap_evaluator` (190 tests), `tabular-audit` (63 tests), and `sirna-audit` (52 tests) (**305/305 passed**).
3. `make figures` — `methods/multi-source-regression/manuscript/generate_figures_v120.py` (regenerates vector PDF Figures 2--6 from archived outputs; Figure 1 is native TikZ in `main.tex`).
4. `make verify-pdf` — `methods/multi-source-regression/reviewer/verify_pdf.py` (checks release PDF SHA-256, vector-only figures with embedded fonts, recomputed prose claims, and a clean 4-pass `pdflatex`/`bibtex` rebuild using layout-preserving `pdftotext -layout` comparison).

---

## 2. Executed Reviewer Walkthrough Notebooks (CPU, One-Click Re-Run)

Open `methods/multi-source-regression/reviewer/` in JupyterLab and run **Restart Kernel and Run All Cells** on each notebook (no GPU, network access, or checkpoint downloads required):

| Order | Notebook | Manuscript Coverage |
|---|---|---|
| 1 | [`01_Gate1_Identifiability_and_PNPLA3_Bridging.ipynb`](reviewer/01_Gate1_Identifiability_and_PNPLA3_Bridging.ipynb) | Tables 2--3 (incl. Theorem 4 $F_W$ rejection rates), Figure 2 |
| 2 | [`02_Gate2_Leakage_and_3Arm_Audit.ipynb`](reviewer/02_Gate2_Leakage_and_3Arm_Audit.ipynb) | Tables 4--5, Figure 3 (S0/S2 contamination, K1--K4 duplicates, 3-arm audit) |
| 3 | [`03_Gate3_Locked_SAP_Estimands_and_FAM10.ipynb`](reviewer/03_Gate3_Locked_SAP_Estimands_and_FAM10.ipynb) | Tables 1, 6--8, S1--S3, Figures 4 & 6 (450 fits, LOFO, EB curve, 747/747 reconciliation) |
| 4 | [`04_External_Validity_siRBench_ZenodoV4.ipynb`](reviewer/04_External_Validity_siRBench_ZenodoV4.ipynb) | Section 7 covers Table 9, Table S5 and Figure 5 (all 5/5 models on Zenodo v4 `siRBench`: SAP §12 `M2`/`M1`/`B4` + post hoc `B3`/`M3`) |

---

## 3. Pure-CPU Secondary Diagnostics (No GPU Required)

All v1.2.x statistical diagnostics regenerate byte-for-byte on CPU from archived outputs:

```bash
# Theorem 4 weighted cycle-space F_W rejection rates (Table 3 lower block)
python3 methods/multi-source-regression/stage5_eval/compute_pnpla3_ftest_power.py

# 20-seed Ridge t_19 CIs, 9 paired Track 1 seed contrasts, and post-hoc EB specification curve (Tables 8, S2, S3)
python3 methods/multi-source-regression/stage5_eval/compute_v120_cpu_diagnostics_and_a2.py
```

---

## 4. Full From-Scratch Neural Retraining & AE2 v1.2.7 Remediation Runner (RTX 4080 CUDA)

All five capacity-controlled PyTorch architectures (`B3_MLP_SeqMod`, `B4_Pos1D_SeqMod`, `M3_ModGNN_NoCrossEdge`, `M2_ModGNN_NoMod`, `M1_ModGNN_Full`) are self-contained in [`stage5_top_tier/`](stage5_top_tier/README.md). To run the v1.2.7 provenance audit (A5), Gate 2 inner-fit & Windows passenger-overlap audit (A4), and complete 5-model Arm A `B3_MLP_SeqMod` + row-level OOF export (A1):

```bash
python methods/multi-source-regression/stage5_top_tier/run_ae2_v127_4080_patch.py \
  --cache-dir /path/to/cmsirnadb_cache --run-b3
```

---

## 5. Optional Track 2 Support Regression Tests

```bash
(cd methods/multi-source-regression/stage5_eval && python3 -m unittest test_track2_support)
```
