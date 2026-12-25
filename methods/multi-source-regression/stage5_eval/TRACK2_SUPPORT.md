# Track 2 fitting support after validation

**Question.** For each held-out prediction, did the fitted model have a training row from the same family? A family appearing only in validation fails this check. The earlier diagnostic read absent lists of IDs as empty lists and copied full-panel estimates into the restricted panel. The repaired code treats missing evidence as unavailable unless an explicit replay is requested.

## Reproduce the archived correction

From `stage5_eval/` with Python 3.10+, NumPy and Matplotlib, run the following. This reads the original two compressed exports without altering them. The command writes JSON and Markdown to a separate directory.

```sh
python3 run_post_unblinding_diagnostics.py \
  --oof-csv unblinded_out/stage5_oof_predictions.csv.gz \
  --split-csv unblinded_out/stage5_split_rosters.csv.gz \
  --cert-json unblinded_out/stage5_split_certificates.json \
  --replay-inner --no-figures --out-dir ../reviewer/build/replay
```

[Notebook 03](../reviewer/03_Gate3_Locked_SAP_Estimands_and_FAM10.ipynb) independently derives the exclusions from the split roster, recomputes all four columns from the predictions and checks them against [the diagnostics](unblinded_out/diagnostics_summary.json). The small regression fixtures in `python3 -m unittest test_track2_support` cover pairing, missing support and malformed data.

## Scope of the evidence

The `d4c50f1` roster records **outer** roles. The development role `dev_train_val` combines fitting and validation. We verify all 311,380 role assignments, then reconstruct the inner holdout for each of 45 Track 2 fold–seed combinations. Track 2 has no purges. Sort development cluster IDs, shuffle with `random.Random(seed * 1009 + fold * 37)`, reserve the first `max(1, round(0.15 * n_clusters))` clusters for validation and use the remainder for fitting. The code checks roster, family, cluster and fold membership hashes, sizes, validation-size ranges and maximum missing counts of 0, 2, 2, 1 and 4. The provenance field is `deterministic_protocol_replay`. Training-time logs would be needed to independently verify that the launch used these splits.

The exporter can include `inner_splits` in new certificates. Those contain the validation clusters, seed, counts and missing family IDs. When they are available, omit `--replay-inner`. Only records actually captured during fitting should be labeled `training_manifest`.

## Denominators and results

Exclude a test row at seed s only if its family has zero fitting rows in its own outer fold at s. Apply one mask to all models. Recompute equal-family means of within-family equal-cluster means of row losses at each seed, then average over the nine seeds. Both common-support columns use family means of row losses on identical row–seed pairs across tracks. The fitted models and predictions stay frozen.

- FAM_08, FAM_19 and FAM_10 lack development support. FAM_05, FAM_17, FAM_25, FAM_42 and FAM_44 lose support on some inner splits.
- The 41 excluded family–fold–seed combinations span 12 distinct family–fold pairs. They remove 2,169 of 280,242 row–seed pairs per model. A total of 278,073 remain. Each seed retains 41 or 42 families, and 37 families have support throughout.
- The subset varies by fold and seed. Removing all eight families globally would answer a different question.

| Model | Full Track 2 | Supported Track 2 | Common Track 1 | Common Track 2 |
|---|---:|---:|---:|---:|
| B3 | 18.9837 | 19.0068 | 22.9005 | 19.3607 |
| B4 | 19.8473 | 20.0438 | 23.7075 | 20.5597 |
| M2 | 20.6890 | 20.8946 | 24.4489 | 21.4254 |
| M3 | 19.6004 | 19.7421 | 23.5564 | 20.2900 |
| M1 | 19.7589 | 18.9421 | 24.0423 | 19.4963 |

All values are MAE in percentage points. The supported hierarchical M1 minus B4 and M1 minus M2 contrasts are −1.1018 and −1.9525 pp. These are descriptive sensitivity results. The original full panel and singleton deletion in Table S1 are preserved.
