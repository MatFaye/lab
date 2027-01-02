# When Do Benchmark Rankings Survive Scrutiny?

[**Read the public bioRxiv preprint (v1)**](https://www.biorxiv.org/content/10.64898/2026.12.30.777652v1) · [DOI](https://doi.org/10.64898/2026.12.30.777652) · [Repository copy of published v1 PDF](methods/multi-source-regression/manuscript/When_Do_Benchmark_Rankings_Survive_Scrutiny_bioRxiv_v1.pdf) · [Frozen v10.2 EN manuscript](methods/multi-source-regression/manuscript/When_Do_Benchmark_Rankings_Survive_Scrutiny_v10.2_EN.pdf) · [Reproduction guide](methods/multi-source-regression/REPRODUCIBILITY.md) · [Reviewer notebooks](methods/multi-source-regression/reviewer/) · [Citation](CITATION.cff)

A benchmark can keep the same winner while changing which two models a team would shortlist. This repository accompanies **When Do Benchmark Rankings Survive Scrutiny? Identifiability, Leakage, and Estimand Sensitivity in Multi-Source siRNA Potency Prediction** by Bowen Liu and Deyou Tang, South China University of Technology.

The protocol checks source comparability, split isolation and the influence of evaluation weights. The worked examples use patent-derived `CMsiRNAdb` records and [`siRBench` v4](https://doi.org/10.5281/zenodo.23457018). The preprint distinguishes three questions. Does the winner survive? Does the shortlist survive? Does the evidence still support a material difference?

**Publication status:** the submitted manuscript was internal revision **v10.2**, posted as **bioRxiv v1** on December 31, 2026 (not peer reviewed; CC BY 4.0). The repository copy of the posted preprint is the official 43-page bioRxiv PDF, including its DOI/license header. The previously misnamed v8_FINAL.pdf was byte-identical to the frozen v10.2 English draft; it is now named v10.2_EN.pdf and kept separately. The main LaTeX source contains the preprint-date line and omits the draft-only biographical notes. See [version provenance](methods/multi-source-regression/manuscript/VERSION.md).

## What can I verify?

| Analysis | Check | Evidence in this checkout |
|---|---|---|
| Retrospective refit on 31,139 records, 48 families and 1,189 dual-strand clusters (Arm C) | `make verify-arm-c-splits`, `make replay-arm-c`, and [Notebook 06](methods/multi-source-regression/reviewer/06_Arm_C_Winner_and_Shortlist_Stability.ipynb) | [Aggregate scores by seed](methods/multi-source-regression/reviewer/arm_c_summary.json), [outer 5-fold split & purge manifest](methods/multi-source-regression/reviewer/arm_c_splits_manifest.csv.gz) (`P_min = 34,685 / 124,556`), [desensitized raw-input SHA-256 manifest](methods/multi-source-regression/reviewer/arm_c_raw_input_sha256.json), and [training script](methods/multi-source-regression/stage5_top_tier/run_arm_c_canonical_4080.py). The 21 MB row-level OOF archive (`1,401,255` predictions) is published under companion Zenodo Dataset [fixed v1 DOI](https://doi.org/10.5281/zenodo.25760333) ([concept DOI](https://doi.org/10.5281/zenodo.25760332)) to keep this code repository lightweight. |
| Original locked analysis on 31,138 records and 45 families | `make replay-oof` | Frozen predictions and outer test rosters for 450 model/fold/seed/track cells. The replay reproduces both original primary comparisons. |
| Earlier representation repairs on the original folds (Arms A and B) | [CPU replay](methods/multi-source-regression/reviewer/v127/README.md) | 2,522,178 predictions and paired contrasts. These fits retained the earlier split assignments. |
| Supplementary results from the earlier analyses | `make verify` | [Table ledger](methods/multi-source-regression/reviewer/table-ledger-v127.csv) covering 879 selected numerical entries and a [39-file manifest](methods/multi-source-regression/reviewer/v127/manifest.csv). |

## Quickstart

Use Python 3.10 or later in a virtual environment. The checks run on CPU. PDF verification also needs TeX Live (`pdflatex` and `bibtex`) and Poppler.

```bash
git clone https://github.com/MatFaye/lab.git && cd lab
python3 -m pip install -r requirements.txt
make all
```

Run the targets separately to inspect a particular result.

- **Start here (Arm C main example)**: open [Notebook 06](methods/multi-source-regression/reviewer/06_Arm_C_Winner_and_Shortlist_Stability.ipynb), or run `make verify-arm-c-splits` (offline outer-split & `P_min = 34,685` certificate) and `make replay-arm-c OOF=/path/to/arm_c_oof_predictions.csv.gz` (full `1,401,255`-row replay using the [fixed v1 companion dataset](https://doi.org/10.5281/zenodo.25760333)).
- `make verify` checks the historical ledger with [`verify_tables.py --strict`](methods/multi-source-regression/reviewer/verify_tables.py), the Arm C summary/displays, and the outer 5-fold split & purge certificate with [`verify_arm_c.py --verify-splits`](methods/multi-source-regression/reviewer/verify_arm_c.py).
- `make test` runs 315 package tests across [sap_evaluator](methods/multi-source-regression/sap_evaluator) (200), [tabular-audit](methods/tabular-audit) (63) and [sirna-audit](methods/sirna-audit) (52).
- `make replay-oof` checks the historical locked archive against the outer test rosters. These files do not identify the inner training sets.
- `make verify-pdf` runs [`verify_pdf.py`](methods/multi-source-regression/reviewer/verify_pdf.py) to check the published v1 and frozen v10.2 PDF digests, figures, manuscript claims, and compare a clean rebuild with the unstamped body of the posted version.

To select a specific interpreter, use for example `make all PYTHON=python3.12`. The optional [`make notebooks` walkthroughs](methods/multi-source-regression/REPRODUCIBILITY.md#2-executed-reviewer-walkthrough-notebooks-cpu) and `make figures` run separately. No target in `make all` retrains a model.

## Apply the audit to another benchmark

Install [bench-audit](https://github.com/MatFaye/bench-audit) from [PyPI](https://pypi.org/project/benchlint/0.1.0/). For a single track, supply one table of matched predictions.

```bash
python3 -m pip install benchlint==0.1.0
bench-audit rankings preds.csv --model-col model --seed-col seed \
  --group-col family_id --cluster-col cluster_id \
  --y-true-col y_true --y-pred-col y_pred
```

The command compares each alternative weighting with row weighting. [Notebook 05](methods/multi-source-regression/reviewer/05_Bench_Audit_Track1_Rankings.ipynb) demonstrates how to use the `bench_audit` API to count each pair once across all three MAE rankings. It uses the original Track 1 predictions. The study-specific `sap-eval` package handles the locked interval decisions.

## Manuscript and supporting files

- [LaTeX source](methods/multi-source-regression/manuscript/main.tex) and [bibliography](methods/multi-source-regression/manuscript/references.bib). Figures 1 and 2 and the supplementary provenance diagram use TikZ. The [figure generator](methods/multi-source-regression/manuscript/generate_figures_v120.py) covers the other supplementary figures.
- [Pre-unblinding statistical analysis plan](methods/multi-source-regression/PRE_UNBLINDING_SAP_20261224.md) and [mathematical compendium](methods/multi-source-regression/MATHEMATICAL_FRAMEWORK_UNIFIED_20261224.md) for the original analysis.
- [Evaluation outputs](methods/multi-source-regression/stage5_eval/), [locked replay exports](methods/multi-source-regression/stage5_eval/unblinded_out/) and [historical training and transfer scripts](methods/multi-source-regression/stage5_top_tier/).
- [Reproduction guide](methods/multi-source-regression/REPRODUCIBILITY.md) with the five-step protocol, notebook index, data checks and optional fixed-fold Ridge sensitivity.

## Citation

**Paper (preprint):** Liu, B., & Tang, D. (2026). *When Do Benchmark Rankings Survive Scrutiny? Identifiability, Leakage, and Estimand Sensitivity in Multi-Source siRNA Potency Prediction*. bioRxiv [Preprint]. https://doi.org/10.64898/2026.12.30.777652

**Software and reproduction artifacts:** cite the software metadata in [`CITATION.cff`](CITATION.cff) separately from the paper. The [Zenodo v1.2.2 release](https://doi.org/10.5281/zenodo.25652557) predates the [v7 manuscript](https://github.com/MatFaye/lab/blob/171a9ee9918b8acdcbef2e07ae3d212e0f8484e9/methods/multi-source-regression/manuscript/When_Do_Benchmark_Rankings_Survive_Scrutiny_v7_FINAL.pdf) and the submitted v10.2 revision. Record the Git commit for analyses on `main`. The [concept DOI](https://doi.org/10.5281/zenodo.25621488) covers archived versions.

**Arm C dataset:** Liu, B., & Tang, D. (2026). *Arm C Row-Level Out-of-Fold Predictions and Split Manifest for Multi-Source siRNA Potency Benchmark Auditing* (v1) [Dataset]. Zenodo. https://doi.org/10.5281/zenodo.25760333. The [dataset concept DOI](https://doi.org/10.5281/zenodo.25760332) covers its versions.
