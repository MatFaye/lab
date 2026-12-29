# Track 1 replay and input checks

Run from the repository root after installing requirements.txt. Use Python 3.10 or later, with assertions enabled. Both commands write only to fresh output directories outside the checkout. No checkpoint or GPU is needed.

## Reproduce the public results

```bash
python3 methods/multi-source-regression/reviewer/v127/replay.py . "$(mktemp -d)"
```

This checks the archived SHA-256 and the 81 complete arm/model/seed blocks (2,522,178 predictions). It matches row keys to the locked roster, checks outcomes and compares recomputed MAEs, ranks and paired differences with the reference CSVs here. The post hoc OOF export lacks a fold column. The checks verify row alignment and coverage. They cannot independently attest to the training membership of each fit.

- **seed_mae.csv** and **ranks.csv** give nine-seed mean ranks within each arm. Arm A uses locked outcomes and five models. Arm B averages outcomes within normalized keys and omits M2. Arm B changes the endpoint. Table S20 in v8 (Table 5 in v7) rounds once from the means of the archived four-decimal predictions.
- **paired.csv** reports exploratory paired differences in percentage points. Negative values favor the first model. The marginal 97.5% intervals use the sample SD across nine paired differences and the 0.9875 quantile of Student's t distribution with eight degrees of freedom. They condition on the panel and splits and omit selection and multiplicity adjustments.
- **gate2_counts.csv** reconstructs gradient-training counts under the Matched and Purged rules for 45 fold/seed combinations shared by three models.
- **manifest.csv** maps Table S14 keys to paths relative to methods/multi-source-regression and to SHA-256 digests. D5 and D6 record the independent fixed-fold Ridge results and script. V1–V6 identify the replay, seed summaries and relevant implementations. The current branch includes post-release analyses beyond the v1.2.2 DOI.

## Reconstruct input-dependent diagnostics

Supply the full public CMsiRNAdb export locally. The expected 69,550,545-byte file has SHA-256 `dfddf5c7829a036029a59e822dc4faa73cded9c8ec6aafe1a74361c43831722b`. The script checks that its first 18,857,727 bytes match the Windows bulk digest in P1. Bulk-first ID retention skipped the later complete copy of the final truncated record. The mechanism that truncated the download is unknown.

```bash
python3 methods/multi-source-regression/reviewer/v127/replay.py . "$(mktemp -d)" --bulk /path/to/CMsiRNA_data_update.tsv
```

The additional checks use a full-export ID join to reconstruct raw fields for the Windows roster. All shared rows match in family, cluster and outcome. The script does not require the original Windows cache.

- **overlap.csv** counts outer test rows sharing a same-strand 15-mer with the outer development set. Windows counts use the archived folds. The full export uses newly balanced folds. Sequence windows containing an ambiguous N are excluded. Exact means equality of the complete string under that representation. Either counts the union. Track 2 under the revised parser is a representation diagnostic only.
- In the **all** panel every row is scored. **no_v2_guide** and **no_v2_either** exclude exposed test rows from scoring only, identically for all models. Group means are recomputed over retained groups. These post hoc restrictions do not estimate a causal leakage effect.
- **families.csv** counts changed rows by comparing active node vectors and typed cross-strand edges at strand-local coordinates, ignoring padding. A zero in the either column means both of those dimensions were unchanged.
- **no_y_crosswalk.csv** and **no_y_replay.csv** reconstruct 48 families without inhibition matching. The diagnostic reweights frozen predictions and retains the original training folds. The new family codes are local to this analysis.
