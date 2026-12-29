# Reproducibility Guide (v7 manuscript and v1.2.2 archive)

The ledger checks **879 selected values** in Tables 1–5, S1–S7, S9–S13 and S15. The 78 checks in Table S15 cover absolute errors for the three training arms. Tables 6 and 7 give decision rules and their limits. Notebook 02 checks the Table S8 training counts. The Table S14 manifest lists 39 input paths and hashes. For S15, strict mode also checks two ordered SHA-256 digests covering all 270 Original/Matched neural fold files and compares their row indices with the Purged test folds. The package suite contains **315 tests**.

The [v1.2.2 Zenodo archive](https://doi.org/10.5281/zenodo.25652557) contains the frozen proposal release. Post-proposal audits and remediation commits on `main` retain that DOI without minting a new one.

---

## 1. Verify a fresh checkout

From the repository root, use Python 3.10 or later in a virtual environment. PDF verification needs TeX Live with pdflatex and bibtex plus Poppler. The other checks run without TeX.

```bash
pip install -r requirements.txt
make all
```

`make all` executes:
1. `make verify` — `methods/multi-source-regression/reviewer/verify_tables.py --strict` (**879/879 numerical entries matched** against archived outputs).
2. `make test` — `pytest -q` across all three reusable packages: `sap_evaluator` (200 tests), `tabular-audit` (63 tests), and `sirna-audit` (52 tests) (**315/315 passed**).
3. `make replay-oof` — read both compressed archives and reproduce the two primary Track 1 contrasts and intervals at printed precision.
4. `make verify-pdf` — `methods/multi-source-regression/reviewer/verify_pdf.py` (checks release PDF SHA-256, vector-only figures with embedded fonts, recomputed prose claims, and a clean `pdflatex`/`bibtex` rebuild using layout-preserving `pdftotext -layout` comparison).

`make all` reads the archived figures. To regenerate Figures 2–5 and S2 separately, install matplotlib and run `make figures` in a scratch checkout. Figure 1 (audit protocol) and Figure S1 (provenance) are TikZ diagrams compiled from `main.tex`. The historical filename `fig6_eb_specification_curve.pdf` corresponds to Figure S2.

### Five-step protocol

| Step | Input and entry point | Output and limit |
|---|---|---|
| 1 | Source and condition columns, `sirna-audit bipartite data.csv --source-col lab --cond-col dose` | Connectivity and minimum bridge count. For the distinct-cell cycle rank use `sap_evaluator.graph.cycle_space(...).q_simple`. Check independent replication and variance assumptions before using the F test. |
| 2 | `tabular-audit contract --help` and `tabular-audit duplicates data.csv --source-col lab --item-col seq` | Contract and overlap diagnostics. The study's K4 key in `stage5_eval/run_cmsirnadb_pnpla3_and_dup_audit.py` uses normalized fields and two-decimal inhibition. Shared keys do not establish duplicate filings. |
| 3 | Frozen test and outer development memberships, Notebook 03 and `sap_evaluator.certificates.certify_splits` for complete standardized splits | Check intersections and minimum purge for the declared partition and overlap rule. Notebook 02 compares the archived three arms. Outer development size is matched, gradient-training size varies. |
| 4 | Before unblinding, `sap-eval leverage --sizes sizes.csv` with only `family_id,n_g`. After unblinding, `make replay-oof` for this archive. | Weight amplification conditional on the grouping. This study's original grouping included inhibition matching. The API replay uses observed test rosters, with 31,138 executed rows versus 31,139 planned. |
| 5 | Notebook 04 §7, `sap_evaluator.transfer.zero_shot_table` and `supervised_calibration_table` | Report discrimination separately from supervised recalibration. Target median and affine maps share the same five component-blocked folds. |

For a retrospective leverage check from the repository root, run

```sh
sap-eval leverage --roster methods/multi-source-regression/stage5_eval/unblinded_out/stage5_split_rosters.csv.gz
```

The default Equal-Family rule gives 31,138 rows, 45 families and a maximum leverage of 691.96 for FAM_10. For a new study, prefer the two-column size file and [choose a fixed working variance](sap_evaluator/README.md) before examining predictions. A size-only calculation cannot make outcome-derived grouping independent of labels.

Use `sap-eval --predictions preds.csv --splits splits.csv` for standardized input including `split_role`. The released gzip files use study-specific track names, model IDs and `outer_role`. [The replay adapter](reviewer/replay_public_oof.py) maps those IDs, selects the five scheduled models and passes test rosters to the evaluator. It neither invents an inner split from `dev_train_val` nor issues a full SAP §15 certificate.

### How to read the replay

| Decision | What the files show | What remains untested |
|---|---|---|
| Record the locked verdict | Both lower limits clear +0.50 pp on the original 31,138-row execution (Table 3). | Refitting after canonical ingestion and fresh split certification. |
| Restrict the model comparison | Joint repair changes the signs of both Equal-Family point estimates. Both intervals include zero (Tables 5 and S13). | Separate causal shares of each parser change. |
| Report the observed leader | B3 has the lowest nine-seed mean MAE across three weightings in Arm A. Its Equal-Family comparison with M1 spans zero. | Uniform superiority across models or future families. |
| Keep the external result conditional | Among five eligible third-party methods the MAE leader persists, while ranks 2 and 3 swap under Equal-Source MAE (Table S12). | Whether this persists for another metric or study panel. |

### Optional raw-data replay of the Gate 1 census

Run from the repository root. The download is separate from the offline checks.
Use the full [CMsiRNAdb export](https://cellknowledge.com.cn/CMsiRNAdb/download.html).
The script checks its SHA-256 before parsing. To use an existing copy, pass its path directly.

```sh
archive_dir=$(mktemp -d)
curl -fL https://cellknowledge.com.cn/CMsiRNAdb/download/CMsiRNA_data_update.tsv -o "$archive_dir/CMsiRNA_data_update.tsv"
python3 methods/multi-source-regression/reviewer/replay_gene_census.py "$archive_dir/CMsiRNA_data_update.tsv"
```

The original loader keeps the first record per ID. It normalizes doses with
`norm_conc_nm` and counts distinct patent–dose cells before outcome filtering.
The 30-cell PNPLA3 table is constructed in memory. The replay checks the
S1.1 counts and all 28 rows of `stage5_eval/cmsirnadb_13genes_cycle_rank.csv`.
It runs the census function alone, without the separate simulation or training scripts.
The full export and the executed Windows roster have different scopes.

### Which candidates enter Table 2?

Track `s5_leave_family` contains five scheduled models (B3, B4, M1, M2, M3)
and three single-run references (B0, B1, B2). The scheduled panel yields M1 ranks
5/4/1 by Equal-Family, Equal-Row and Equal-Cluster MAE. Including the references
gives 6/5/1. The scores and all contrasts within the five stay fixed. This is
a descriptive comparison of candidate sets, outside the two confirmatory tests.
`make verify-pdf` checks both ranks from unrounded archived means in
`sap_unblinded_analysis.json`.

### Optional fixed-fold Ridge sensitivity

Use the [full bulk file](reviewer/v127/README.md) rather than the partial Windows cache. The script validates its hash locally. No raw file is written to the repository.

```sh
python3 methods/multi-source-regression/reviewer/ridge_extreme.py /path/to/CMsiRNA_data_update.tsv --check
```

This post hoc control reuses the public 28 B1 features and adds a missing-molar-dose indicator, with both dose features set to zero when unavailable. It fixes the S0 patent assignment before training, standardizes within each training set and scores the same 38,002 in-range test rows. See [aggregate results](reviewer/ridge_extreme.json). The historical Exp 2 feature helper was external to this release. Compare the three training policies **within this control**.

| Training labels | Median absolute error (pp) | Errors above 300.39 pp |
|---|---:|---:|
| All | 521.33 | 23,946 |
| Omit the most negative record | 21.88 | 0 |
| Retain only [0,100] | 22.33 | 0 |

The extreme record belongs to the held-out patent in fold 0. The script checks that its deletion has no effect in that fold. The other four training sets each lose one row. This result does not determine the validity of mildly negative assay measurements.

---

## 2. Executed Reviewer Walkthrough Notebooks (CPU)

To rerun all five notebooks after installing the core requirements, use the same environment and a Python kernel with these optional dependencies:

```sh
python3 -m pip install nbconvert ipykernel matplotlib benchlint==0.1.0
make notebooks
```

This optional target executes the notebooks without overwriting their saved outputs. It runs separately from `make all`. For interactive use, start Jupyter in [the reviewer folder](reviewer/) and select the same kernel. Only Notebook 05 requires [bench-audit](https://github.com/MatFaye/bench-audit) (distribution `benchlint`, Python package `bench_audit`, CLI `bench-audit`).

| Order | Notebook | Manuscript Coverage |
|---|---|---|
| 1 | [`01_Gate1_Identifiability_and_PNPLA3_Bridging.ipynb`](reviewer/01_Gate1_Identifiability_and_PNPLA3_Bridging.ipynb) | Tables S3–S5 and Figure 2 (connectivity, bridging and simulation) |
| 2 | [`02_Gate2_Leakage_and_3Arm_Audit.ipynb`](reviewer/02_Gate2_Leakage_and_3Arm_Audit.ipynb) | Tables 1, S6–S8 and Figure 3 (contamination, normalized matches, deletion policies) |
| 3 | [`03_Gate3_Locked_SAP_Estimands_and_FAM10.ipynb`](reviewer/03_Gate3_Locked_SAP_Estimands_and_FAM10.ipynb) | Tables 2–3, 5, S1–S2, S9–S10 and S13, Figures 4 and S2, and the 879-entry ledger |
| 4 | [`04_External_Validity_siRBench_ZenodoV4.ipynb`](reviewer/04_External_Validity_siRBench_ZenodoV4.ipynb) | Tables 4 and S11 and Figure 5 (unified five-model replay) |
| 5 | [`05_Bench_Audit_Track1_Rankings.ipynb`](reviewer/05_Bench_Audit_Track1_Rankings.ipynb) | Table 2 and the eight-model reference panel. Counts distinct model pairs separately from reversals across pairs of weightings. |

Notebook 05 uses `stage5_eval/unblinded_out/stage5_oof_predictions.csv.gz`. Keep the archived `sap_unblinded_analysis.json` beside it (manifest L2 and L4). To use an identical copy elsewhere, set `BENCH_AUDIT_OOF` to its absolute path before starting the kernel. The file has 2,989,248 rows across both tracks. Track 1 has 1,494,624 predictions: 31,138 rows per run for five models with nine seeds each and three single-run references. This descriptive replay covers frozen predictions and rankings. Across three MAE weightings, 5/10 pairs reverse in the original panel, four involving M1. Adding references changes the count to 14/28, six involving M1. Count distinct pairs within MAE separately from the API records that combine row-relative MAE and MedAE comparisons. Use Notebook 03 or `make replay-oof` for the conditional primary contrasts. The separate repair archive below has different inputs and row counts.

---

## 3. v1.2.7 Remediation Artifacts (RTX 4080 + CPU Provenance)

Generated by `stage5_top_tier/run_ae2_v127_4080_patch.py` and archived in `stage5_eval/v120_out/`:
- `ae2_a5_provenance_audit.json` — SHA-256 hashes of all 13 Windows cache TSVs, roster ID digest (`546af921...`), and exact raw-field check for `011-04-02-03888-1n-24h-32.32`.
- `ae2_a4_passenger_audit.json` — Windows 31,138-row locked-parser sense-strand 15-mer residual overlap (Track 1: 1.88%, Track 2: 1.81%).
- `ae2_posthoc_v127_summary.json` — Complete 5-model Arm A (`B3/B4/M3/M2/M1`) and 4-model Arm B (`B3/B4/M3/M1`) MAEs, rankings, and paired contrasts.
- `ae2_posthoc_oof_predictions.csv.gz` — Row-level OOF predictions archive (SHA-256 `80a5356ccd12e1d85648eff02fa87612b812fe9e224e344176390f0d16c75083`).

## 4. CPU replay of the post hoc comparison

[Replay instructions and scope](reviewer/v127/README.md) · [S14 manifest](reviewer/v127/manifest.csv) · [Current 879-entry ledger](reviewer/table-ledger-v127.csv)

The ledger counts selected numerical values at printed precision. The verifier requires Table 5 and uses unrounded means computed from the stored OOF predictions. The separate replay checks those means against the row-level archive. The earlier v4 ledger is historical. To regenerate the ledger after a source edit, run `python3 reviewer/verify_tables.py --strict --csv reviewer/table-ledger-v127.csv` from this directory.
