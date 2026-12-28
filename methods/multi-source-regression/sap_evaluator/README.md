# SAP evaluator

Install with `python -m pip install -r requirements.txt` from the repository root.
Run the examples below from that same directory. Use `python -m sap_evaluator`
in place of `sap-eval` if the scripts directory is outside your PATH.

## Before locking the evaluation rule

For a new study, prepare a CSV with just `family_id,n_g`, one row per frozen
family and a positive integer count. Inspect the leverage of each family before
choosing weights. For example, this input gives the singleton double its row
share under Equal-Family weighting.

```csv
family_id,n_g
A,1
B,3
```

```sh
sap-eval leverage --sizes sizes.csv
sap-eval leverage --sizes sizes.csv --tau2 1
```

The same calculation is available in Python.

```python
from sap_evaluator.leverage import leverage_report

report = leverage_report({"A": 1, "B": 3}, tau2=1)
print(report.families["A"].leverage)  # 1.6
```

For the historical benchmark, the command below counts each Track 1
(`s5_leave_family`) test ID once over the outer folds. Missing or repeated
test assignments among observed Track 1 IDs and inconsistent family assignments
are errors. IDs are opaque. No outcome or prediction column is needed.

```sh
sap-eval leverage --roster methods/multi-source-regression/stage5_eval/unblinded_out/stage5_split_rosters.csv.gz
```

The JSON on stdout gives 31,138 rows, 45 families and a maximum leverage of
691.9556 (rounded) for FAM_10. This retrospective check conditions on the
executed roster and group definitions. Historical family construction included
an inhibition-matching rule. The sizes-only calculation does not certify how
groups were defined or establish the effect of a family on any fitted model.

For a fixed `--tau2`, the raw family weight is `1 / (1/n_g + tau2)`.
The argument is a variance ratio in units of the assumed common row variance,
so `1/n_g` is the working variance of the family mean on that scale.
Zero gives Equal-Row weighting. The default `inf` gives Equal-Family weighting.
Each family's leverage is its normalized weight divided by its row share.
The command estimates no variance components and imposes no decision threshold.

## After unblinding

```sh
sap-eval --predictions oof_predictions.csv --splits split_assignments.csv --out-dir results
```

This separate command evaluates standardized SAP inputs, as described in
[the CLI module](src/sap_evaluator/cli.py), and writes JSON and Markdown reports.
It requires split roles for training, validation, testing and purging. The
archived outer roster above combines training and validation and cannot by
itself certify the inner assignments. See the [reviewer guide](../REPRODUCIBILITY.md)
for the scope of the public replay.
