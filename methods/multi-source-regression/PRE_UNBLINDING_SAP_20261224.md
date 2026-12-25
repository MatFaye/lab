# ASTRA 6.3 — Pre-Unblinding Statistical Analysis Plan

**Version 1.0 · 24 December 2026 · Benchmark A and Benchmark B**

| Record | Locked value |
| --- | --- |
| SAP finalized (UTC) | `2026-12-24T08:49:26Z` |
| Version of record | First commit adding this file to `MatFaye/math` on `lab`. Use that commit's GitHub SHA and UTC committer timestamp when citing this plan. |
| Repository baseline checked before deposit | [`1460f75d5459eaac1014b838a817e23536f7a375`](https://github.com/MatFaye/math/commit/1460f75d5459eaac1014b838a817e23536f7a375) |
| Status | Post-launch analysis lock before inspection of aggregate and comparative GPU results, with one disclosed observation |
| Decision owner and custodian | Study team, which adopted the decision record and authorized this deposit |
| Prepared by | ChatGPT (Codex), 2026-12-24, at the study team's direction |
| Scope | Fixed benchmark evaluation, prospective external evaluation and reporting rules. The two Track 1 contrasts in §3 are the only confirmatory comparisons. |

## Disclosure and chronology

The study team reports viewing **one console progress line** while jobs were running. The exact line was

```text
M2_Graph_NoAnn fold=0 seed=127 ep=16 ho_mae=21.66
```

The team reports **no inspection of aggregated test tables, cross-model comparisons or confidence intervals** for the 450-job experiment before this lock. The track and whether `ho_mae` refers to validation or outer-test loss are not established by the line. Treat it as potential held-out exposure until documented. Retain this run under the same rules as every other run. Do not use the value to select a checkpoint, exclusion, margin, comparator or rerun. M2 is secondary. Record any effect on shared decisions, including changes to other configurations.

Earlier contract diagnostics, baseline summaries and the pre-unblinding audit were available. This is a post-launch SAP with partial exposure. The commit records when this plan was deposited. It cannot independently establish who saw which results. No GPU output files were opened to prepare this document.

## Locked decision record

### 1. Primary task and evaluation population

The primary task is **Track 1, leave-source-family-out prediction on Benchmark A**. The target cohort is the frozen annotated, variant-preserving panel of 31,139 eligible rows, 45 source families and 1,253 global shared-15-gram clusters. Confirm these counts against the launch roster before scoring. Keep the original group definitions, 5 outer folds, row identifiers, pairing of inputs and conditions, and all exclusions. Every intended row must be scored out of fold exactly once per configuration, track and seed. Any discrepancy requires reconciliation under §15.

Track 2 is secondary, with global clusters blocked within represented families. Both tracks use the following **complete scheduled roster**.

| ID | Configuration | Role |
| --- | --- | --- |
| B3 | `B3_MLP_Summary` | Summary-feature baseline |
| B4 | `B4_Pos1D_SeqAnn` | Annotated positional architecture comparator |
| M2 | `M2_Graph_NoAnn` | Graph with annotations masked |
| M3 | `M3_Graph_NoCrossEdge` | Annotated graph without cross-edges |
| M1 | `M1_Graph_Full` | Annotated graph with cross-edges |

One job is a unique tuple `(track, fold, seed, configuration)`. Fold IDs are 0–4. The ordered seeds are `101, 103, 107, 109, 113, 127, 131, 137, 139`. The design contains **2 × 5 × 9 × 5 = 450** scheduled cells, 90 per configuration. The confirmatory set contains 135 Track 1 cells across M1, B4 and M3. Scheduled counts do not certify successful fits. B0 is a deterministic reference outside this roster. **M4 was not run. There will be no interaction claim.**

### 2. Primary endpoint and weighting

Outcomes are measured on a 0–100 scale. Report absolute errors in percentage points (pp). Use final out-of-fold predictions returned by the frozen training and checkpoint procedure on the original target scale. Preserve any intrinsic output constraint. Apply no additional clipping, recalibration, winsorization, output-dependent filtering or rounding to the primary analysis.

Let $I_g$ be the fixed test rows of family $g$, $n_g$ its size and $G=45$. For model $m$ and full five-fold replicate $s$, define

$$
L_{ms}=\frac{1}{G}\sum_{g=1}^{G}\frac{1}{n_g}\sum_{i\in I_g}
\left|y_i-\widehat y^{\mathrm{OOF}}_{mis}\right|,
\qquad \widehat L_m=\frac{1}{9}\sum_{s=1}^9 L_{ms}.
$$

Each family receives equal weight and each row within its family receives equal weight. The primary estimand is **family-macro single-run MAE**. Average losses across runs. Scoring predictions averaged across runs measures a different, ensemble estimand. The earlier review's row-weighted estimator is a prespecified sensitivity analysis here.

### 3. Confirmatory contrasts

For $j\in\{\mathrm{B4},\mathrm{M3}\}$ compute the paired differences on exactly the same test rows and weights.

$$
D_{js}=L_{\mathrm{M1},s}-L_{j,s},\qquad
\bar D_j=\frac{1}{9}\sum_{s=1}^9 D_{js},\qquad
d_j=\mathbb{E}_U[D_{js}\mid H].
$$

Here $H$ fixes the benchmark, assignments, purges and training protocol. $U$ is the stochastic training replicate. M1−B4 compares implemented architectures. M1−M3 measures the effect of enabling the cross-edge pathway conditional on annotation access, provided other training and architecture settings match. If they differ, interpret the contrast as a system comparison. Changes in reach, normalization or active parameters can contribute. This contrast alone cannot establish the value of the specific pairing pattern.

### 4. Sign convention

Negative differences favor M1. Report the two estimates, paired run differences and confidence limits in this orientation at full computational precision for decisions. Display rounding occurs only after classification.

### 5. Practical tolerance

The team adopts the symmetric equivalence margin **±0.50 pp** ($\delta=0.50$) for both MAE contrasts. An absolute difference smaller than half a point is treated as too small, by itself, to change the model choice on predictive accuracy. This is an operational tolerance. Its approximate size relative to a historical 25-point MAE (2%) provides scale only. The margin does not depend on achieved precision or the exposed progress value. No margin is set for rank correlation. Do not widen the margin after release.

### 6. Confirmatory error control

Use one family of two Track 1 contrasts at familywise error rate 0.05. Construct **two two-sided 97.5% marginal intervals** to achieve at least **95% simultaneous coverage** by Bonferroni under the assumptions in §7. Each tail has probability 0.0125. No independence between contrasts is required. No alpha is transferred to another comparison if a contrast is unavailable.

The simultaneous intervals drive all decisions in §14. Equivalence requires both one-sided bounds to clear the margins. Do not use separate model intervals, failure to reject zero or unadjusted 90% intervals to make these decisions.

### 7. Conditional inference and pairing

A replicate comprises all five folds for one seed. Confirm common row assignments, paired replicate indices, seed derivation and the intended coupling of data order, initialization, augmentation and validation randomness. Document stochastic streams shared across jobs. Primality alone does not establish independence.

Under independent, identically distributed Gaussian paired run differences for each contrast conditional on $H$, use

$$
s_j^2=\frac{1}{8}\sum_{s=1}^9(D_{js}-\bar D_j)^2,\qquad
[l_j,u_j]=\bar D_j\ \pm\ t_{8,0.9875}\,s_j/3.
$$

Use the full quantile ($t_{8,0.9875}\approx2.75152360$). This is a model-based interval for training randomness on the fixed benchmark. Its exact coverage relies on the stated assumptions. Five folds, 45 fold-by-seed scores and 450 jobs are not independent replications of the same effect. Training overlap is held fixed. No claim of unconditional coverage across new training cohorts, alternative partitions or new families is authorized.

Show all nine differences, empirical SD and leave-one-seed-out estimates. No normality pretest or result-dependent switching of methods. If replication or pairing cannot be supported, or empirical SD is zero, flag the affected contrast as non-evaluable for confirmation. If independently sampled unpaired panels are documented, a Welch interval may be reported descriptively. Never infer equivalence from a degenerate standard error.

### 8. Fixed-prediction sensitivity analyses

Use **20,000 draws** per analysis and track. Use `numpy.random.SeedSequence(20261224).spawn(6)` with a separate `PCG64` generator per child, assigning six child streams in track-major order (Track 1 then 2, each group-only, seed-only, crossed). Sort families and clusters by canonical ID and use the seed order in §1. Record software versions. Within each replicate sample the group axis before the seed axis by uniform integer indices with replacement, omitting the axis held fixed.

- Track 1 resamples whole families. Track 2 resamples whole global 15-gram clusters. A shared cluster gets the same multiplicity everywhere it occurs.
- Draw as many groups as observed, uniformly with replacement. Independently draw nine whole run indices with replacement. Use the same group draws across methods and the same run indices across matched methods. Keep deterministic B0 fixed along the run axis.
- With normalized base row weights $w_i$, group multiplicities $W_{g(i)}$, seed counts $V_s$ and per-row paired loss differences $a_{jis}$, use

$$
D_j^*=\frac19\sum_s V_s\,
\frac{\sum_i w_i W_{g(i)} a_{jis}}{\sum_i w_i W_{g(i)}}.
$$

For this formula $g(i)$ is the resampling group for that track. Set omitted multiplicities to one. Normalize the weighted pooled rows once per draw. Track 2 resampling may change the family mix and is a composition sensitivity analysis. Recompute nonlinear statistics within each draw and run. Report the 2.5th and 97.5th percentiles using linear interpolation (type 7). Count undefined draws. Do not redraw them or impute values. For a statistic with fewer than 19,000 valid draws, suppress its interval and report the valid fraction. These are descriptive sensitivity intervals and cannot replace §6.

Report row-weighted MAE, equal-cluster sensitivity, individual family effects, deletion of each family and each seed, and deletion of the largest cluster. For each weighting give the largest group share and $C_{\mathrm{eff}}=1/\sum_c w_c^2$, where $w_c$ is the sum of normalized row weights in group $c$. This is a concentration diagnostic. Resampling saved predictions cannot reproduce training-cohort variability.

### 9. Secondary endpoints and attribution limits

Track 2 gives equal weight to represented test families, then distinct held-out clusters within each family and finally rows within each family–cluster cell. Compute each run's overall loss and average the nine results. Report the full roster of eligible and unsupported families. For descriptive side-by-side track comparisons use the same eligible rows and weights, and state the coverage loss.

Secondary analyses include B3, M2, M1−M2 conditional on the full topology, all other pairwise comparisons, row-weighted MedAE, Spearman correlation, Track 2 and any additional controls. For MedAE use the median of absolute errors over pooled rows per run, averaging the two central values for even counts. Compute Spearman with midranks per run on pooled out-of-fold rows and separately within each fold. Report the unweighted mean over defined folds with the number defined, then summarize across runs. If none are defined, report **NA**. Flag all constant-input cases and report failures by model.

**B0 within-fold Spearman = NA** for every fold because the training median is constant there. The pooled coefficient may be defined through between-fold differences. Its sign is not predetermined. Do not substitute zero for an undefined correlation.

Report tensor construction, masks, residual feature pathways, active and nominal parameters, receptive fields, tuning budgets, early stopping and compute. B4 cannot substitute for a double-ablation GNN. No factorial interaction, unconditional factorial main effect, signal saturation or state-of-the-art claim follows from this roster.

### 10. Failure and retry policy

Inventory all original attempts before opening comparative outputs. Retain the first valid completion of each scheduled cell under the original checkpoint rule. Permit one identical retry for a documented infrastructure interruption using the same tuple, configuration, data, preprocessing, stopping policy and random seed. Log interruptions, retry reasons, run IDs and outcomes. Disclose prior departures. Never replace a seed, tune a retry, discard a poor score or run additional seeds in response to a result. Record model divergence and invalid numerical predictions as failures.

### 11. Incomplete jobs and analysis eligibility

Require a unique eligible prediction for every required row of every cell. Check row keys, duplicate predictions, completeness, finite values and correct fold membership without viewing losses. Resolve demonstrable clerical duplication by provenance only. No complete-case intersection selected by model success and no imputation.

An unresolved primary cell blocks the affected contrast and the joint confirmatory verdict. An unaffected complete contrast may use its originally allocated interval. A secondary failure affects only the corresponding analysis unless it reveals a shared fault. Publish planned, attempted, retried, completed and failed counts separately. Report failures and available descriptive results for incomplete comparisons. Never relabel a non-evaluable comparison as a tie.

### 12. Benchmark B — frozen zero-shot table

Benchmark B is the separate 4,098-row unannotated panel. This is a secondary evaluation. Before accessing B labels, freeze the A-only checkpoint list, preprocessing, label scale, higher-is-higher orientation, stratum keys and missing-annotation map. Use the Track 1 A checkpoints from all five folds and nine seeds for M1, M2 and B4. Apply the launch-defined unannotated default wherever annotations are required. Record its exact encoding and whether it occurred during A training. If an encoding or comparison is unsupported, flag it rather than choosing one on B performance. Score each frozen fit separately on identical B rows and average the metrics with equal weight over the 45 fits per model. These fits are dependent. Never select a fold, seed, model, sign or threshold using B performance.

Audit B against the union of A training, validation and model-selection data. The strict transfer subset excludes overlapping source families, exact items and shared 15-grams using common canonicalization. Report exclusions, unknown provenance, retained support and the full-panel results separately. Unverified isolation cannot support a strict novelty claim. If no eligible support remains, withhold that claim.

Within each prespecified comparable source–condition stratum $h$, count concordant pairs $C_h$, discordant pairs $D_h$ and prediction ties $T_{p,h}$ among pairs with unequal outcomes. The primary B ranking summary is

$$
A_h=\frac{C_h+T_{p,h}/2}{C_h+D_h+T_{p,h}}.
$$

Average equally over strata having at least one unequal-outcome pair, using the same outcome-side eligibility rule for all models. Report stratum sizes and denominators. A constant score receives 0.5 on an eligible stratum. Also report Kendall $\tau_b$, midrank Spearman, raw row MAE, mean signed error (prediction minus target) and median residual. Report undefined coefficients as NA with their counts. Pairs sharing rows are dependent. Report group-specific results, without treating pairs or A fits as independent inferential units. Retrieval analyses without an independently specified decision budget are exploratory. On held-out A, separately compare M1 with and without annotations and masked M1 with M2 to contextualize missingness.

### 13. Benchmark B — supervised-calibration table

Label this table **supervised target calibration**. Separate it from §12. Use disjoint B groups for fitting and evaluation. On the same strict subset, group together rows linked by family, exact item or global cluster. Assign intact connected groups in descending size, breaking ties by canonical ID, to the currently smallest fold (lowest index on ties). Use up to five nonempty folds, limited by group count. If fewer than two independent candidate groups exist or role separation cannot be verified, omit the held-out calibration claim. Report any limitations to group independence.

For each A fit and held-out B fold, estimate the calibration parameters on the complementary B groups only. Evaluate identity, a shift-only correction, an affine correction and the calibration-set median on the held-out groups. The affine fit minimizes

$$
\sum_{i\in\mathcal C}\left|y_i-a-bp_i\right|,\qquad a\in\mathbb R,\quad b\ge0.
$$

Here $p_i$ is the frozen score. Fix $b=1$ for shift-only. For nonunique affine optima choose the smallest optimal slope and the midpoint median residual for its intercept. Use the midpoint median for the constant comparator. Pool held-out row losses per A fit, then average across the fixed fits. Report raw minus affine MAE and median-baseline minus affine MAE on identical held-out rows. No B-fitted estimate enters the zero-shot table.

### 14. Four-region decision rule

Apply the following rules separately to each valid simultaneous interval, using strict inequalities and unrounded values.

| Condition | Conclusion for M1 relative to that comparator |
| --- | --- |
| $u_j < -0.50$ | Material superiority |
| $l_j > -0.50$ and $u_j < +0.50$ | Practical equivalence |
| $l_j > +0.50$ | Material inferiority |
| All other valid intervals, including contact with either boundary | Inconclusive about practical magnitude |

Make a joint claim only when both contrasts establish the same substantive category. Otherwise report both decisions separately, with mixed or inconclusive evidence stated explicitly. Statistical improvement relative to zero can coexist with practical equivalence. B4 equivalence alone cannot establish negligible cross-edge benefit. A non-evaluable comparison falls outside this decision table. No narrative may be selected based on the most favorable track, metric, model or resampling scheme.

### 15. Documentation, fold certificates and change control

**Outcome-blind record.** Preserve the frozen data, row and item identifiers, family map, canonicalization, global 15-gram clustering, stratum definitions, fold and validation assignments, purge masks, training-code version, launch manifest, preprocessing and checkpoint-selection rules, analysis implementation, package versions and random-stream derivation. Record file digests or immutable identifiers in a separate dated execution record. The parent repository revision is a document reference, not a claim about which code was launched. The launch identifiers, seed coupling, meaning of the console metric and certificate results remain to be verified in that record. This deposit records the decision rules, not a completed execution audit.

**Machine-verifiable split certificates.** Define $G_{FC}$ with source families and global 15-gram clusters as vertices and one edge per row. Emit a component census with sizes, together with one machine-readable record per track and outer fold. Retain the referenced membership files so an independent verifier can recompute all fields. Required fields are

```text
track, fold, roster_id, family_map_id, cluster_map_id, component_map_id,
train_before_id, train_id, validation_id, test_id, purge_id,
n_train_before, n_train, n_validation, n_test, n_purged_by_reason,
n_shared_row_ids, n_shared_families, n_shared_exact_items,
n_shared_global_clusters, n_shared_raw_15grams,
n_test_families_absent_from_fit, n_test_rows_missing, n_test_rows_repeated,
validation_checks, fit_scope_checks, status, reason
```

Use $T_k$ for actual fitting rows, $V_k$ for validation or model selection, $E_k$ for outer test rows and $A_k=T_k\cup V_k$ for all development rows. Record any final refit separately and include all its rows in $A_k$. All counts must be recomputed from identifiers. Verify these predicates before interpreting results.

1. The five test sets partition the locked evaluation roster exactly once for each track. The development and test row IDs are disjoint. Confirm that all jobs use the certified assignments. If assignments vary by seed or configuration, emit certificates at that granularity and check pairing explicitly.
2. For both tracks the intersections of $A_k$ and $E_k$ in exact-item IDs, global cluster IDs and raw 15-gram sets must be empty for the corresponding isolation claims. Count raw substrings directly under the frozen representation. A zero count addresses only the specified similarity rule.
3. For Track 1 require $F(A_k)\cap F(E_k)=\varnothing$. For Track 2 require $F(E_k)\subseteq F(T_k)$, where $F$ maps rows to families. A validation-only appearance is insufficient. Record unsupported families after purging.
4. Audit validation separation and grouped inner selection under the relevant track rule, all learned transformations, tuning, stopping and checkpoint choice. No outer-test label may guide these decisions. Resolve the disclosed console metric's role from provenance. Mere logging and use for selection have different implications. Document remaining uncertainty. If outer-test information influenced a decision, or separation cannot be substantiated, withhold affected confirmatory claims.
5. Under exhaustive complementary CV, simultaneous family and cluster exclusivity forces every edge in a connected component of $G_{FC}$ into the same test fold. Five nonempty folds require at least five edge-containing components. If training is purged, disclose before/after sizes, all exclusions and changed support. Verify the realized intersections directly. Do not present a purged design as ordinary complementary CV.

A failed or unverified certificate blocks the affected confirmatory interpretation. Report the failure and any descriptive results under the actual split. Never silently repair the partition after release. A redesigned evaluation requires its own dated amendment and separate results.

**Reporting limits.** Distinguish $G_{FC}$ from source–condition connectivity. The additive rank result requires a fixed or separately identified feature term. Report stratum-specific and pooled assumptions separately. Separate contamination filtering from validity gates, distinguish duplicate keys, row pairs, source pairs and affected rows, and report common-support comparisons before attributing changes to an audit intervention. For bridging simulations state the reference constraint, topology, measurement budget, replication and Monte Carlo uncertainty. Do not transfer percentages between panels or infer a guaranteed reduction from rank recovery.

**Release and amendments.** Before comparative inspection, record the commit permalink and UTC time, custodian, prior plan and deviations, exposure log, roster reconciliation, certificate outcomes and analysis version. Preserve the original record. Date and justify every later change in a new commit, including who had access to which outputs. Preserve the original analysis where possible and label post-inspection changes exploratory. No silent revisions or retroactive changes to margins, weights, splits, contrasts or eligibility.

## Frozen supporting documents

- [Abstracted methodology brief](https://github.com/MatFaye/math/blob/1460f75d5459eaac1014b838a817e23536f7a375/methods/multi-source-regression/ASTRA_6_3_METHODOLOGY_AUDIT_BRIEF_20261224.md)
- [Pre-unblinding statistical review](https://github.com/MatFaye/math/blob/1460f75d5459eaac1014b838a817e23536f7a375/methods/multi-source-regression/astra-6.3/astra-preunblinding-review.pdf)
- [Prospective power calculation](https://github.com/MatFaye/math/blob/1460f75d5459eaac1014b838a817e23536f7a375/methods/multi-source-regression/astra-6.3/equivalence_power.py)

These documents provide background. The explicit roster, exposure disclosure and decisions in this SAP resolve ambiguities in the earlier documents. Power calculations are prospective design diagnostics and do not determine the decision threshold.
