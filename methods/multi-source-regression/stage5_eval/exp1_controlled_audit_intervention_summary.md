# Experiment 1: Controlled Audit Intervention on Fixed Outer Test Set $I$ (`S5_mod`, Track 1)

> **Protocol**: Exact ASTRA 6.3 §4.B.1 three-arm controlled intervention on `s5_leave_family` (5 outer folds, $N = 31,139$ fixed outer test rows across $G = 45$ equal-weight source families, $C = 1,253$ global 15-mer clusters).  
> **Models**: `B1_DoseSeq_Ridge` ($p=28, \lambda=25.0$) vs. `B2_DoseSeqMod_Ridge` ($p=72, \lambda=50.0$).  
> **Sign convention**: $\Delta_p = \mathrm{MAE}_p(\mathrm{B2}) - \mathrm{MAE}_p(\mathrm{B1})$ (negative $\Delta$ means modification chemistry lowers MAE).  
> **Exact decomposition**: $\mathcal B_{\mathrm{purge}} = \Delta_{\mathrm{purged}} - \Delta_{\mathrm{original}} = \underbrace{(\Delta_{\mathrm{purged}} - \Delta_{\mathrm{matched}})}_{\mathcal B_{\mathrm{matched}}:\ \text{pure leakage isolation}} + \underbrace{(\Delta_{\mathrm{matched}} - \Delta_{\mathrm{original}})}_{\mathcal B_{\mathrm{size}}:\ \text{sample-size shrinkage}}$.

## 1. Per-Fold Purge Audit and Unavoidable Exclusion Lower Bound $P_{\min}$

- Exact unavoidable exclusion lower bound: $P_{\min} = \sum_c n_c (r_c - 1) = \mathbf{34,371}$ row–fold exclusions across the 5 development sets (realized sum = `34,371`, exact identity verified).
- Cross-fold 15-mer clusters: **249** / 1,253, covering **20,142** / 31,139 (64.68%) outer test rows.

| Fold | Test Rows | Test Families | Test Rows in Cross-Fold Clusters | Train Before (`Original`) | Purged Overlap $m_f$ | Train After (`Purged` & `Matched`) | Purged % |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 6,229 | 6 | 3,054 | 24,910 | 4,461 | 20,449 | 17.91% |
| 1 | 6,229 | 10 | 4,352 | 24,910 | 7,337 | 17,573 | 29.45% |
| 2 | 6,228 | 9 | 5,673 | 24,911 | 7,846 | 17,065 | 31.50% |
| 3 | 6,227 | 9 | 3,300 | 24,912 | 7,187 | 17,725 | 28.85% |
| 4 | 6,226 | 11 | 3,763 | 24,913 | 7,540 | 17,373 | 30.27% |

## 2. Main Three-Arm Results (Fixed Outer Test Set $I$, 20 Matched-Removal Seeds)

| Metric / Support | `Original` (B1 / B2 / $\Delta$) | `Matched_row` 20-seed (B1 / B2 / $\Delta \pm$ SD) | `Purged` (B1 / B2 / $\Delta$) | $\mathcal B_{\mathrm{purge}}$ | $\mathcal B_{\mathrm{matched}}$ (row, $\pm$ SD) | $\mathcal B_{\mathrm{size}}$ (row) | $\mathcal B_{\mathrm{matched}}$ (cluster sens., $\pm$ SD) |
|---|---|---|---|---:|---:|---:|---:|
| `Family_Macro_MAE_Primary` | 24.074 / 22.248 / **-1.8254** | 23.917 / 22.363 / **-1.5540 ± 0.1638** | 24.516 / 23.440 / **-1.0763** | **+0.7491** | **+0.4777 ± 0.1638** | +0.2714 | +0.0307 ± 0.4128 |
| `Row_Weighted_MAE` | 24.856 / 24.720 / **-0.1362** | 25.096 / 24.990 / **-0.1065 ± 0.0657** | 24.610 / 25.010 / **+0.3994** | **+0.5356** | **+0.5060 ± 0.0657** | +0.0296 | +0.5570 ± 0.2099 |
| `MedAE` | 23.626 / 21.728 / **-1.8977** | 23.688 / 21.849 / **-1.8392 ± 0.0858** | 23.297 / 22.399 / **-0.8983** | **+0.9994** | **+0.9409 ± 0.0858** | +0.0586 | +0.9955 ± 0.1973 |
| `Test_Subset_CrossFoldOverlap_Macro_MAE` | 23.291 / 22.917 / **-0.3746** | 23.082 / 22.787 / **-0.2951 ± 0.0791** | 24.260 / 23.562 / **-0.6973** | **-0.3226** | **-0.4022 ± 0.0791** | +0.0795 | -0.4780 ± 0.1550 |
| `Test_Subset_Isolated_Macro_MAE` | 25.844 / 20.737 / **-5.1067** | 25.805 / 21.404 / **-4.4014 ± 0.4583** | 25.096 / 23.163 / **-1.9337** | **+3.1730** | **+2.4677 ± 0.4583** | +0.7053 | +1.1814 ± 1.1390 |
| `Test_Subset_CrossFoldOverlap_Row_MAE` | 25.352 / 25.681 / **+0.3292** | 25.603 / 25.777 / **+0.1739 ± 0.0994** | 25.299 / 25.647 / **+0.3476** | **+0.0184** | **+0.1737 ± 0.0994** | -0.1553 | +0.2181 ± 0.2266 |
| `Test_Subset_Isolated_Row_MAE` | 23.948 / 22.960 / **-0.9885** | 24.168 / 23.548 / **-0.6201 ± 0.0526** | 23.348 / 23.843 / **+0.4945** | **+1.4829** | **+1.1146 ± 0.0526** | +0.3683 | +1.1777 ± 0.2723 |

## 3. Per-Model Leakage-Isolation Shift (`Purged − Matched_row`) vs. Sample-Size Shift (`Matched_row − Original`)

| Weighting | Model | `Original` MAE | `Matched_row` MAE (mean ± SD) | `Purged` MAE | Pure Sample-Size Shift (`Matched − Orig`) | Pure Leakage-Isolation Shift (`Purged − Matched`) | Total Audit Shift (`Purged − Orig`) |
|---|---|---:|---:|---:|---:|---:|---:|
| **Family-Macro (Primary)** | `B1_DoseSeq_Ridge` | 24.0739 | 23.9168 ± 0.0402 | 24.5162 | -0.1571 | **+0.5994** | +0.4423 |
| **Family-Macro (Primary)** | `B2_DoseSeqMod_Ridge` | 22.2485 | 22.3628 ± 0.1586 | 23.4399 | +0.1143 | **+1.0770** | +1.1914 |
| Row-Weighted | `B1_DoseSeq_Ridge` | 24.8560 | 25.0962 ± 0.0398 | 24.6102 | +0.2402 | **-0.4859** | -0.2458 |
| Row-Weighted | `B2_DoseSeqMod_Ridge` | 24.7198 | 24.9896 ± 0.0651 | 25.0097 | +0.2698 | **+0.0200** | +0.2899 |

## 4. Ranking Metrics & Verification Checksum

- **Pooled Spearman $\rho$**: `Original` B1=+0.2149, B2=+0.2314 | `Matched_row` B1=+0.2144±0.0025, B2=+0.2265±0.0045 | `Purged` B1=+0.2154, B2=+0.2499.
- **Within-fold mean Spearman $\rho$**: `Original` B1=+0.3275, B2=+0.2924 | `Matched_row` B1=+0.3271±0.0018, B2=+0.2891±0.0032 | `Purged` B1=+0.3183, B2=+0.3154.
- **Exact solver parity**: Fold 0 sufficient-stat Ridge vs. reference `fit_predict_ridge` max|diff| = `3.86e-09` (B1) and `1.31e-08` (B2). Realized Purged arm on Linux fresh fetch ($N=31,139$, matching `stage5_s5_mod_corpus_audit.json`): `B1=24.5162` (Macro) / `24.6102` (Row), `B2=23.4399` (Macro) / `25.0097` (Row). *(Note: Windows 4080 locked roster had $N=31,138$ — 1 fewer row in `FAM_12` from OS CSV parsing of embedded-newline `PNPLA3` rows, shifting 1 tie-broken family between Fold 0 and Fold 1; all three arms in Experiment 1 are held strictly identical on the same fixed $N=31,139$ outer test set $I$, and re-running on the Windows cache reproduces the 31,138 roster verbatim.)*
- **Runtime**: `333.01 s` on pure CPU Python 3 stdlib.
