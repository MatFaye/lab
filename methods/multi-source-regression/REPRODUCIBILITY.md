# Reproducing the v4 benchmark audit

Start with the executed notebooks below. Each runs independently from `reviewer/` on a CPU. No training, network access or checkpoint download is needed. The signed error contrasts use the first model minus the second in percentage points. A positive MAE contrast favors the second model.

| Open in order | Manuscript | What is recomputed |
|---|---|---|
| [01 · Identifiability and PNPLA3](reviewer/01_Gate1_Identifiability_and_PNPLA3_Bridging.ipynb) | Table 2, Figures 1 and 2A | Graph ranks, cut-edge example and budget comparisons from the archived simulations |
| [02 · Three-arm audit](reviewer/02_Gate2_Leakage_and_3Arm_Audit.ipynb) | Tables 3–4, Figure 2B | Duplicate levels, S0/S2, purges, 20 removal draws and 270 new neural prediction files |
| [03 · Estimands, uncertainty and fitting support](reviewer/03_Gate3_Locked_SAP_Estimands_and_FAM10.ipynb) | Tables 1, 5–6 and S1, Figure 3 | Capacity arithmetic, all 450 neural cells, two test rosters, paired intervals, deletion checks, bootstrap streams and the supported panel |
| [04 · External validation](reviewer/04_External_Validity_siRBench_ZenodoV4.ipynb) | Table 7, Figure 4 | Per-fit and ensemble summaries, gains and a small independent calibration example |

## Quick start

Run these commands from `methods/multi-source-regression/` in an isolated Python environment. Python 3.12.2, NumPy 1.26.4, pandas 2.2.3, SciPy 1.13.1, Matplotlib 3.10.0, nbformat 5.10.4 and Pillow 11.1.0 were used for verification.

```sh
python3 -m pip install numpy==1.26.4 pandas==2.2.3 scipy==1.13.1 matplotlib==3.10.0 pillow==11.1.0 jupyterlab ipykernel
python3 reviewer/verify_tables.py --strict
python3 -m jupyter lab reviewer
```

Use **Restart Kernel and Run All Cells** inside each notebook. Notebook 03 reads about three million records. The ledger can also be checked without opening Jupyter. Append `--csv /path/to/checks.csv` to the verifier to write a fresh copy outside the checkout.

## What the checks cover

The [v4 ledger](reviewer/table-ledger-v4.csv) maps 339 displayed numerical comparisons to TeX lines and archived outputs. The 300 core checks follow the previous table scope with the transfer fields mapped to the revised per-fit analysis. The 39 additions cover 15 model scores, 15 ranks, six calibration SDs and three ensemble references. The repeated target-median value is compared against each model. The verifier checks decimal half-up rounding at the printed precision. It does not evaluate prose, mathematical assumptions or causal interpretations. Notebook 03 separately checks the two replay contrasts in the S1 caption.

- The [locked SAP](PRE_UNBLINDING_SAP_20261224.md) is unchanged. The [two compressed exports](stage5_eval/unblinded_out/) from `d4c50f1` contain 2,802,420 neural predictions plus 186,828 baseline records and 311,380 outer-role records. Notebook 03 verifies their SHA-256 digests before scoring.
- The [support replay](stage5_eval/TRACK2_SUPPORT.md) reconstructs seed-specific inner roles. The exports combine fitting and validation, omit raw sequences and do not record launch-time decisions. Aggregated certificate counts and replay cannot independently establish exact-item isolation, raw 15-mer isolation or checkpoint provenance.
- Use [the SAP output](stage5_eval/unblinded_out/sap_unblinded_analysis.json) for bootstrap intervals. The older diagnostic stream has a different draw order. Only the two primary Track 1 comparisons share the Bonferroni rule. The supported Track 2 analysis is descriptive.
- [Extension B JSON](stage5_top_tier/outputs/ext_b_sirbench_results.json) at `5fe4470` stores per-fit aggregates. Its older Markdown table B2 describes the ensemble. The 4,094-row panel uses a guide 15-mer screen. The archive does not contain a row-by-fit score matrix or a full family and item linkage manifest. Notebook 04 distinguishes these limits and the runner's numerical method from a full SAP §13 replay.

## Build and compare the manuscript

The 13-page [v4 PDF](manuscript/When_Do_Benchmark_Rankings_Survive_Scrutiny_FINAL_v4_20261224.pdf) uses the original v4 artwork with the revised M2 description, three Table 6 rounding corrections and the Track 2 replay in Note S1.3. Figure 3 has SHA-256 prefix `b788cc37`. The later v4b image (`992764ad`) is absent from this build.

With pdfLaTeX, BibTeX and Poppler available, run `python3 reviewer/verify_pdf.py`. This checks the release digest, builds in a temporary folder, compares extracted text and verifies all four embedded images including their alpha channels against the supplied PNGs. The notebooks reproduce numerical content and provide reviewer views. The PNGs in `manuscript/` are the release artwork.

```sh
cd manuscript
pdflatex -halt-on-error main.tex
bibtex main
pdflatex -halt-on-error main.tex
pdflatex -halt-on-error main.tex
```

## Optional software checks

From the method directory, with pytest installed, use separate invocations so each package uses its own configuration.

```sh
(cd sap_evaluator && python3 -m pytest -q)
(cd ../tabular-audit && python3 -m pytest -q)
(cd ../sirna-audit && python3 -m pytest -q)
(cd stage5_eval && python3 -m unittest test_track2_support)
```

The three package suites contain 190, 63 and 52 tests respectively. The ten Track 2 regression tests are separate. The Student t test inverts SciPy's CDF independently because older SciPy PPF values can miss the comparison tolerance. The evaluator's statistical code is unchanged.
