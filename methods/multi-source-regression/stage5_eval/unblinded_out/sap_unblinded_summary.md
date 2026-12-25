# ASTRA 6.3 Pre-Unblinding SAP Unblinded Summary

- Primary critical value: `t_{8, 0.9875} = 2.7515236` (Bonferroni simultaneous 95% across 2 Track 1 contrasts)
- Symmetric practical equivalence margin: `±0.50 pp`

## Track: `s5_leave_family` (Primary weighting: `family_macro`)

| Model | Seeds | Primary MAE ± SD | Row-W MAE | MedAE | Pooled ρ | Within-Fold ρ |
|---|---:|---:|---:|---:|---:|---:|
| `B0_ConstMedian` | 1 | 27.6180 ± 0.0000 | 25.5661 | 25.8750 | -0.2165 | NA |
| `B1_DoseSeq_Ridge` | 1 | 25.1116 ± 0.0000 | 24.5304 | 23.2360 | +0.2181 | +0.3155 |
| `B2_DoseSeqMod_Ridge` | 1 | 23.4313 ± 0.0000 | 24.9593 | 22.3024 | +0.2482 | +0.3128 |
| `B3_MLP_SeqMod` | 9 | 22.5798 ± 0.4381 | 24.1371 | 20.9767 | +0.2798 | +0.3350 |
| `B4_Pos1D_SeqMod` | 9 | 23.4905 ± 0.4968 | 24.5718 | 21.2192 | +0.2702 | +0.3403 |
| `M2_ModGNN_NoMod` | 9 | 24.5905 ± 0.6669 | 24.7972 | 21.6056 | +0.2357 | +0.3232 |
| `M3_ModGNN_NoCrossEdge` | 9 | 23.5443 ± 0.4477 | 24.6921 | 21.3790 | +0.2678 | +0.3405 |
| `M1_ModGNN_Full` | 9 | 24.6263 ± 0.3731 | 24.7266 | 21.0125 | +0.2657 | +0.3360 |

| Contrast | Confirmatory | Mean Δ (pp) | SD (pp) | Simultaneous 95% CI | Four-Region Verdict | 20k Crossed Boot 95% CI |
|---|---|---:|---:|---|---|---|
| `M1_minus_B4` | True | +1.1357 | 0.5963 | [+0.5888, +1.6826] | **MATERIAL_INFERIORITY** | [-0.4326, +3.2768] |
| `M1_minus_M3` | True | +1.0820 | 0.5443 | [+0.5828, +1.5811] | **MATERIAL_INFERIORITY** | [-0.1897, +2.7628] |
| `M1_minus_M2` | False | +0.0357 | 0.6007 | [-0.5152, +0.5867] | **SECONDARY_OR_DESCRIPTIVE** | [-1.9437, +2.1307] |
| `M1_minus_B3` | False | +2.0465 | 0.4972 | [+1.5905, +2.5025] | **SECONDARY_OR_DESCRIPTIVE** | [+0.1992, +4.4978] |
| `B4_minus_B3` | False | +0.9108 | 0.6572 | [+0.3080, +1.5135] | **SECONDARY_OR_DESCRIPTIVE** | [-0.2275, +2.1720] |

## Track: `s5_within_family_target` (Primary weighting: `track2_hier`)

| Model | Seeds | Primary MAE ± SD | Row-W MAE | MedAE | Pooled ρ | Within-Fold ρ |
|---|---:|---:|---:|---:|---:|---:|
| `B0_ConstMedian` | 1 | 27.0040 ± 0.0000 | 25.0248 | 25.4000 | -0.0553 | NA |
| `B1_DoseSeq_Ridge` | 1 | 23.6677 ± 0.0000 | 23.1487 | 22.1436 | +0.3254 | +0.3395 |
| `B2_DoseSeqMod_Ridge` | 1 | 20.6335 ± 0.0000 | 21.3089 | 19.2401 | +0.4445 | +0.4517 |
| `B3_MLP_SeqMod` | 9 | 18.9837 ± 0.4617 | 20.7807 | 16.9636 | +0.4663 | +0.4723 |
| `B4_Pos1D_SeqMod` | 9 | 19.8473 ± 0.2580 | 20.7781 | 17.0966 | +0.4706 | +0.4810 |
| `M2_ModGNN_NoMod` | 9 | 20.6890 ± 0.5495 | 22.3035 | 18.7988 | +0.3742 | +0.3841 |
| `M3_ModGNN_NoCrossEdge` | 9 | 19.6004 ± 0.4637 | 20.2759 | 16.6850 | +0.4967 | +0.5015 |
| `M1_ModGNN_Full` | 9 | 19.7589 ± 0.6823 | 20.3344 | 16.7115 | +0.4894 | +0.4958 |

| Contrast | Confirmatory | Mean Δ (pp) | SD (pp) | Simultaneous 95% CI | Four-Region Verdict | 20k Crossed Boot 95% CI |
|---|---|---:|---:|---|---|---|
| `M1_minus_B4` | False | -0.0884 | 0.6160 | [-0.6533, +0.4766] | **SECONDARY_OR_DESCRIPTIVE** | [-1.3297, +1.9699] |
| `M1_minus_M3` | False | +0.1586 | 0.7533 | [-0.5324, +0.8495] | **SECONDARY_OR_DESCRIPTIVE** | [-1.1375, +2.2864] |
| `M1_minus_M2` | False | -0.9301 | 0.9246 | [-1.7781, -0.0820] | **SECONDARY_OR_DESCRIPTIVE** | [-2.2044, +1.0860] |
| `M1_minus_B3` | False | +0.7752 | 0.6192 | [+0.2073, +1.3431] | **SECONDARY_OR_DESCRIPTIVE** | [-0.3921, +2.5284] |
| `B4_minus_B3` | False | +0.8636 | 0.4092 | [+0.4883, +1.2389] | **SECONDARY_OR_DESCRIPTIVE** | [+0.1043, +1.5487] |
