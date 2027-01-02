# Reproducing the bioRxiv v1 preprint (manuscript v10.2)

The submitted internal manuscript revision v10.2 is now public as [bioRxiv v1](https://www.biorxiv.org/content/10.64898/2026.12.30.777652v1) (posted December 31, 2026, [DOI](https://doi.org/10.64898/2026.12.30.777652); not peer reviewed). The repository includes the [official posted PDF](manuscript/When_Do_Benchmark_Rankings_Survive_Scrutiny_bioRxiv_v1.pdf) and the [frozen v10.2 English draft](manuscript/When_Do_Benchmark_Rankings_Survive_Scrutiny_v10.2_EN.pdf). The latter was previously misnamed v8_FINAL.pdf. Published and draft files have separate digests; the draft differs in the title-page date line and biographical notes. See [version provenance](manuscript/VERSION.md). The figures, tables and notebooks cover different analyses. The [v1.2.2 Zenodo archive](https://doi.org/10.5281/zenodo.25652557) preserves the original release. Record the Git commit for the working revision and subsequent analyses.

| Manuscript result | Public verification inputs |
|---|---|
| Figure 2, Table 1 (retrospective estimates) and Table S21 | [Notebook 06](reviewer/06_Arm_C_Winner_and_Shortlist_Stability.ipynb), [Arm C scores and seed-level MAEs](reviewer/arm_c_summary.json), [outer 5-fold split & purge manifest](reviewer/arm_c_splits_manifest.csv.gz), [desensitized raw-input SHA-256 manifest](reviewer/arm_c_raw_input_sha256.json), [environment record](reviewer/arm_c_environment.json), and [`verify_arm_c.py`](reviewer/verify_arm_c.py) |
| Table 1 (historical estimates) and Table S18 | [Original prediction and outer-split archives](stage5_eval/unblinded_out/) and [CPU replay](reviewer/replay_public_oof.py) |
| Tables S1–S7, S9–S13 and S15–S20 | [Ledger of 879 selected numerical entries](reviewer/table-ledger-v127.csv) matched to earlier outputs |
| Table S8 and Table S14 | Notebook 02 checks training counts. The [manifest](reviewer/v127/manifest.csv) lists 39 historical input paths and SHA-256 hashes. |

## Reproduce the shortlist, winner, and outer splits in Figure 2 (Arm C)

Run these commands from the repository root with Python 3.10 or later (CPU only):

```sh
# 1) Offline check: summary, displays (Table 1 / S21 / Figure 2), outer 5-fold family isolation & P_min = 34,685
make verify-arm-c-splits

# 2) Full 1,401,255-row replay using arm_c_oof_predictions.csv.gz from fixed Zenodo Dataset v1 DOI 10.5281/zenodo.25760333
make replay-arm-c OOF=/path/to/arm_c_oof_predictions.csv.gz
```

The retrospective analysis rebuilt the family assignments (`48` label-independent families) and dual-strand 15-mer clusters (`1,189`), then refit five models on `31,139` canonical records (`stage5_top_tier/run_arm_c_canonical_4080.py`). Increasing the cluster weight from zero first changes the two-model shortlist at `8.2%` (`0.082437`), the winner at `21.2%` (`0.211753`), and the second shortlist at `79.8%` (`0.797836`). Across the three discrete MAE weightings, `7/10` model pairs change order at least once, while `B3 − B4` remains inconclusive under the `±0.50 pp` margin at all three.

**Two-DOI archiving & verification scope**: This repository carries the lightweight code, summary, desensitized raw-input SHA-256 manifest (`13` CMsiRNAdb TSVs), and outer 5-fold split/purge manifest (`arm_c_splits_manifest.csv.gz`, `253.5 KB`). The `21 MB` row-level `arm_c_oof_predictions.csv.gz` export (`1,401,255` predictions, SHA-256 `aae47feb4978b78874b2f8016bcffa06cac93b480193eff8b930c191ab67ada8`) is publicly archived under the [fixed dataset v1 DOI](https://doi.org/10.5281/zenodo.25760333) ([dataset concept DOI](https://doi.org/10.5281/zenodo.25760332)) so the Git repository stays fast to clone. Outer 5-fold test rosters (`0` cross-fold families) and `P_min = 34,685 / 124,556` are directly recorded from the 225 executed fold exports; inner train/validation memberships were not archived row-by-row and must be labeled **reconstructed** if regenerated deterministically from code.

---

## 1. Verify a fresh checkout

From the repository root, use Python 3.10 or later in a virtual environment. PDF verification needs TeX Live with pdflatex and bibtex plus Poppler. The other checks run without TeX.

```bash
pip install -r requirements.txt
make all
```

The four `make all` targets run on CPU.

1. `make verify` checks the Arm C summary and runs [`verify_tables.py --strict`](reviewer/verify_tables.py) on 879 historical entries. The 78 checks in Table S15 cover absolute errors for the three training arms. Strict mode also checks two ordered digests for 270 Original/Matched neural fold files and compares their test indices with the Purged folds.
2. `make test` runs 315 tests across `sap_evaluator` (200), `tabular-audit` (63) and `sirna-audit` (52).
3. `make replay-oof` checks 450 cells and reproduces the two locked Track 1 contrasts and intervals at printed precision.
4. `make verify-pdf` runs [`verify_pdf.py`](reviewer/verify_pdf.py) to check both pinned PDF digests, embedded figure fonts, vector figures and selected claims including Tables 1 and S21. It compares the page-by-page extracted manuscript body (excluding only the bioRxiv header band) with a clean `pdflatex`/`bibtex` rebuild. `python methods/multi-source-regression/reviewer/verify_pdf.py --artifacts-only` checks the pinned artifacts and numerical claims without compiling TeX; it does not certify a clean rebuild.

Figures 1 and 2 and Figure S1 use native TikZ. `make all` reads the five archived vector PDFs. To regenerate Figures S2–S6, install matplotlib and run `make figures` in a scratch checkout. The original filenames retain their old figure numbers. For example, `fig6_eb_specification_curve.pdf` supplies Figure S2.

### Five-step protocol

The commands below illustrate how to apply the protocol. The roster and transfer examples use the historical fits.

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

On the original roster the default Equal-Family rule gives 31,138 rows, 45 families and a maximum leverage of 691.96 for FAM_10. For a new study, prefer the two-column size file and [choose a fixed working variance](sap_evaluator/README.md) before examining predictions. A size-only calculation cannot make outcome-derived grouping independent of labels.

Use `sap-eval --predictions preds.csv --splits splits.csv` for standardized input including `split_role`. The released gzip files use study-specific track names, model IDs and `outer_role`. [The replay adapter](reviewer/replay_public_oof.py) maps those IDs, selects the five scheduled models and passes test rosters to the evaluator. It neither invents an inner split from `dev_train_val` nor issues a full SAP §15 certificate.

### How to read the historical replays

| Decision | What the files show | What remains untested |
|---|---|---|
| Record the locked verdict | Both lower limits clear +0.50 pp on the original 31,138-row execution (Table S18). | Performance on new families. The retrospective estimates in Table 1 use different splits and grouping. |
| Restrict the model comparison | In Arm A, repairing the representation on the earlier folds changes the signs of both Equal-Family point estimates. Both intervals include zero (Tables S20 and S13). | Separate causal shares of each parser change. |
| Report the observed leader | B3 has the lowest nine-seed mean MAE across three weightings in Arm A. Its Equal-Family comparison with M1 spans zero. | Uniform superiority across models or future families. |
| Keep the external result conditional | Among five eligible third-party methods the MAE leader persists, while ranks 2 and 3 swap under Equal-Source MAE (Table S12). | Whether the same leader would persist on new studies. |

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

### Which candidates enter the historical panel in Table S17?

Track `s5_leave_family` contains five scheduled models (B3, B4, M1, M2, M3)
and three single-run references (B0, B1, B2). The scheduled panel yields M1 ranks
5/4/1 by Equal-Family, Equal-Row and Equal-Cluster MAE. Including the references
gives 6/5/1. The scores and all contrasts within the five stay fixed. This is
a descriptive comparison of candidate sets, outside the two confirmatory tests.
`make verify-pdf` checks both ranks from unrounded archived means in
`sap_unblinded_analysis.json`.

### Optional fixed-fold Ridge sensitivity

Use the [full bulk file](reviewer/v127/README.md). The script validates its hash locally. No raw file is written to the repository.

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

The five notebooks cover the historical analyses. The index below retains the historical analyses and their table/figure mapping. For the refitted example in Figure 2, use the separate Arm C summary check above.

To rerun all five notebooks after installing the core requirements, use the same environment and a Python kernel with these optional dependencies.

```sh
python3 -m pip install nbconvert ipykernel matplotlib benchlint==0.1.0
make notebooks
```

This optional target executes the notebooks without overwriting their saved outputs. It runs separately from `make all`. For interactive use, start Jupyter in [the reviewer folder](reviewer/) and select the same kernel. Only Notebook 05 requires [bench-audit](https://github.com/MatFaye/bench-audit) (distribution `benchlint`, Python package `bench_audit`, CLI `bench-audit`).

| Order | Notebook | Manuscript Coverage |
|---|---|---|
| **0 (Start here)** | [`06_Arm_C_Winner_and_Shortlist_Stability.ipynb`](reviewer/06_Arm_C_Winner_and_Shortlist_Stability.ipynb) | **Arm C Main Example**: Figure 2, Table 1, Table S21, outer 5-fold family isolation & `P_min = 34,685`, plus optional 1,401,255-row OOF replay |
| 1 | [`01_Gate1_Identifiability_and_PNPLA3_Bridging.ipynb`](reviewer/01_Gate1_Identifiability_and_PNPLA3_Bridging.ipynb) | Tables S3–S4 and Figure S3 (connectivity, bridging and simulation) |
| 2 | [`02_Gate2_Leakage_and_3Arm_Audit.ipynb`](reviewer/02_Gate2_Leakage_and_3Arm_Audit.ipynb) | Tables S6–S8 and S16, Figure S4 (contamination, normalized matches, deletion policies) |
| 3 | [`03_Gate3_Locked_SAP_Estimands_and_FAM10.ipynb`](reviewer/03_Gate3_Locked_SAP_Estimands_and_FAM10.ipynb) | Tables S1–S2, S9–S10, S13, S17–S18 and S20, Figures S2 and S5, and the 879-entry ledger |
| 4 | [`04_External_Validity_siRBench_ZenodoV4.ipynb`](reviewer/04_External_Validity_siRBench_ZenodoV4.ipynb) | Tables S11 and S19, Figure S6 (unified five-model replay) |
| 5 | [`05_Bench_Audit_Track1_Rankings.ipynb`](reviewer/05_Bench_Audit_Track1_Rankings.ipynb) | Table S17 and the eight-model reference panel. Counts distinct model pairs separately from reversals across pairs of weightings. |

Notebook 05 uses `stage5_eval/unblinded_out/stage5_oof_predictions.csv.gz`. Keep the archived `sap_unblinded_analysis.json` beside it (manifest L2 and L4). To use an identical copy elsewhere, set `BENCH_AUDIT_OOF` to its absolute path before starting the kernel. The file has 2,989,248 rows across both tracks. Track 1 has 1,494,624 predictions from 31,138 rows per run for five models with nine seeds each and three single-run references. This descriptive replay covers frozen predictions and rankings. Across three MAE weightings, 5/10 pairs reverse in the original panel, four involving M1. Adding references changes the count to 14/28, six involving M1. Count distinct pairs within MAE separately from the API records that combine row-relative MAE and MedAE comparisons. Use Notebook 03 or `make replay-oof` for the conditional primary contrasts. The separate repair archive below has different inputs and row counts.

---

## 3. v1.2.7 Remediation Artifacts (RTX 4080 + CPU Provenance)

The script `stage5_top_tier/run_ae2_v127_4080_patch.py` generated the following files in `stage5_eval/v120_out/`.
- `ae2_a5_provenance_audit.json` — SHA-256 hashes of all 13 Windows cache TSVs, roster ID digest (`546af921...`), and exact raw-field check for `011-04-02-03888-1n-24h-32.32`.
- `ae2_a4_passenger_audit.json` — Windows 31,138-row locked-parser sense-strand 15-mer residual overlap (Track 1: 1.88%, Track 2: 1.81%).
- `ae2_posthoc_v127_summary.json` — Complete 5-model Arm A (`B3/B4/M3/M2/M1`) and 4-model Arm B (`B3/B4/M3/M1`) MAEs, rankings, and paired contrasts.
- `ae2_posthoc_oof_predictions.csv.gz` — Row-level OOF predictions archive (SHA-256 `80a5356ccd12e1d85648eff02fa87612b812fe9e224e344176390f0d16c75083`).

## 4. CPU replay of the earlier repairs (Arms A and B)

[Replay instructions and scope](reviewer/v127/README.md) · [S14 manifest](reviewer/v127/manifest.csv) · [Current 879-entry ledger](reviewer/table-ledger-v127.csv)

The ledger counts selected numerical values at printed precision. For Table S20, the verifier uses unrounded means computed from the stored OOF predictions. The separate replay checks those means against the row-level archive. The earlier v4 ledger is historical. To regenerate the ledger after a source edit, run `python3 reviewer/verify_tables.py --strict --csv reviewer/table-ledger-v127.csv` from this directory.
