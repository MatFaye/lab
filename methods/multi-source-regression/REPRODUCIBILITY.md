# Reproducibility Guide (v1.2.2 DOI + v1.2.7 CPU Verification)

The strict CPU checks cover **747/747** table entries (including Supplementary Table S6 third-party `siRBench` v4 baselines and Table S7 post hoc representation forensics), recomputed prose claims, pure-vector figures, and **305/305** unit tests. The four reviewer notebooks run separately on CPU.

The [v1.2.2 Zenodo archive](https://doi.org/10.5281/zenodo.25652557) preserves the frozen proposal baseline (`proposal-submitted-f10e375`). Post-proposal refinements on `main` / `v1.2.7-ae2-triage` retain that DOI without minting a new archive.

---

## 1. One-Command Verification (CPU, < 1 Minute)

From the repository root (`lab/`), Python $\ge 3.10$:

```bash
pip install -r requirements.txt
make all
```

`make all` executes:
1. `make verify` — `methods/multi-source-regression/reviewer/verify_tables.py --strict` (**747/747 numerical entries matched** against archived outputs, covering Tables 1–9 and S1–S7).
2. `make test` — `pytest -q` across all three reusable packages: `sap_evaluator` (190 tests), `tabular-audit` (63 tests), and `sirna-audit` (52 tests) (**305/305 passed**).
3. `make figures` — `methods/multi-source-regression/manuscript/generate_figures_v120.py` (regenerates vector PDF Figures 2–6 from archived outputs; Figure 1 is native TikZ in `main.tex`).
4. `make verify-pdf` — `methods/multi-source-regression/reviewer/verify_pdf.py` (checks release PDF SHA-256, vector-only figures with embedded fonts, recomputed prose claims, and a clean 4-pass `pdflatex`/`bibtex` rebuild using layout-preserved token verification with 0 errors and 0 overfull boxes).

---

## 2. Executed Reviewer Walkthrough Notebooks (CPU, One-Click Re-Run)

Open `methods/multi-source-regression/reviewer/` in JupyterLab and run **Restart Kernel and Run All Cells** on each notebook (no GPU, network access, or checkpoint downloads required):

| Order | Notebook | Manuscript Coverage |
|---|---|---|
| 1 | [`01_Gate1_Identifiability_and_PNPLA3_Bridging.ipynb`](reviewer/01_Gate1_Identifiability_and_PNPLA3_Bridging.ipynb) | Tables 2–3 (incl. Theorem 4 $F_W$ rejection rates), Figure 2 |
| 2 | [`02_Gate2_Leakage_and_3Arm_Audit.ipynb`](reviewer/02_Gate2_Leakage_and_3Arm_Audit.ipynb) | Tables 4–5, Figure 3 (S0/S2 contamination, K1–K4 duplicates, 3-arm audit) |
| 3 | [`03_Gate3_Locked_SAP_Estimands_and_FAM10.ipynb`](reviewer/03_Gate3_Locked_SAP_Estimands_and_FAM10.ipynb) | Tables 1, 6–8, S1–S3, Figures 4 & 6 (450 fits, LOFO, EB curve, strict table reconciliation) |
| 4 | [`04_External_Validity_siRBench_ZenodoV4.ipynb`](reviewer/04_External_Validity_siRBench_ZenodoV4.ipynb) | Table 9, Table S5 and Figure 5 (all 5/5 models on Zenodo v4 `siRBench`: SAP §12 `M2`/`M1`/`B4` + post hoc `B3`/`M3`) |

---

## 3. Pure-CPU Secondary Diagnostics & Provenance Audits (No GPU Required)

All secondary statistical diagnostics and provenance checks regenerate on CPU:

```bash
# Theorem 4 weighted cycle-space F_W rejection rates (Table 3 lower block & Table S4)
python3 methods/multi-source-regression/stage5_eval/compute_pnpla3_ftest_power.py

# 20-seed Ridge t_19 CIs, 9 paired Track 1 seed contrasts, and post-hoc EB curve (Tables 8, S2, S3)
python3 methods/multi-source-regression/stage5_eval/compute_v120_cpu_diagnostics_and_a2.py

# A5 raw-TSV provenance, passenger-strand overlap (Windows vs. cache), Gate 2 inner-fit sizes, and artifact SHA-256 ledger
python3 methods/multi-source-regression/stage5_eval/audit_a5_provenance.py \
  --cache-dir /path/to/cmsirnadb_cache --fix-audit-only-default
```

---

## 4. Full From-Scratch Neural Retraining & Model Reuse (GPU / MPS)

All five capacity-controlled PyTorch architectures (`B3_MLP_SeqMod`, `B4_Pos1D_SeqMod`, `M3_ModGNN_NoCrossEdge`, `M2_ModGNN_NoMod`, `M1_ModGNN_Full`) are self-contained and reusable from [`stage5_top_tier/`](stage5_top_tier/README.md) using only the two public benchmarks:
- **Benchmark A (`CMsiRNAdb`)**: `CMsiRNA_data_update.tsv` and `patent_dataset_PNPLA3.tsv` (He et al., *BMC Bioinformatics*, 2026).
- **Benchmark B (`siRBench` Zenodo v4)**: `doi:10.5281/zenodo.23457018` (`corrected-v1/records_features.csv`, $N = 4{,}098$).

See [`stage5_top_tier/README.md`](stage5_top_tier/README.md) for exact commands to retrain the 450-run Gate 3 grid, Extension A (270-fit neural 3-arm audit), Extension B (135-fit SAP §12 transfer), and the portable post hoc `B3`/`M3` transfer runners.

---

## 5. Optional Track 2 Support Regression Tests

```bash
(cd methods/multi-source-regression/stage5_eval && python3 -m unittest test_track2_support)
```
