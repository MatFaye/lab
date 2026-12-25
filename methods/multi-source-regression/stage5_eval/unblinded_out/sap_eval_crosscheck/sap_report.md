# Pre-unblinding SAP evaluation

- Plan: `methods/multi-source-regression/PRE_UNBLINDING_SAP_20261224.md` at commit `8742d747704288cb5921f99362804fcb208ba32e`
- Units: absolute error in percentage points on the 0-100 scale; sign convention: focal - comparator; negative favors M1_Graph_Full
- Decision margin: +/-0.50 pp; Bonferroni family of 2; marginal level 0.9750; t_(8, 0.9875) = 2.751524
- Bootstrap draws per analysis: 20,000
- predictions: `preds_sap.csv` (sha256 `e69b11e895bcd1bc...`, 2,864,696 records)
- splits: `splits_sap.csv` (sha256 `3b3d02844d08fbb8...`, 311,380 records)

## Eligibility (section 11)

Planned cells 450; present 450; eligible 450; ineligible 0; missing 0; unplanned present 10.

| Track | Roster source | Rows | Families | Clusters | Matches locked counts | Fold conflicts |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | roster | 31,138 | 45 | 1,253 | no | 0 |
| 2 | roster | 31,138 | 45 | 1,253 | NA | 0 |

## Track 1 - leave-source-family-out: MAE

31,138 rows, 45 families, 1,253 clusters. Primary estimand: **Family-macro MAE** (mean over complete runs).

| Model | Runs | Family-macro MAE | Row MAE | MedAE | Spearman (within-fold) | Spearman (pooled) | Note |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| B3_MLP_Summary | 9 | 22.580 | 24.137 | 20.977 | 0.335 | 0.280 |  |
| B4_Pos1D_SeqAnn | 9 | 23.491 | 24.572 | 21.219 | 0.340 | 0.270 |  |
| M2_Graph_NoAnn | 9 | 24.591 | 24.797 | 21.606 | 0.323 | 0.236 |  |
| M3_Graph_NoCrossEdge | 9 | 23.544 | 24.692 | 21.379 | 0.341 | 0.268 |  |
| M1_Graph_Full | 9 | 24.626 | 24.727 | 21.012 | 0.336 | 0.266 |  |
| B0_ConstMedian | 1 | 27.618 | 25.566 | 25.875 | NA | -0.216 |  |

Spearman is `NA` for a constant predictor (for example B0_ConstMedian) or outcome.

## Track 2 - clusters within families: MAE

31,138 rows, 45 families, 1,253 clusters. Primary estimand: **Equal-family equal-cluster MAE** (mean over complete runs).

| Model | Runs | Equal-family equal-cluster MAE | Row MAE | MedAE | Spearman (within-fold) | Spearman (pooled) | Note |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| B3_MLP_Summary | 9 | 18.984 | 20.781 | 16.964 | 0.472 | 0.466 |  |
| B4_Pos1D_SeqAnn | 9 | 19.847 | 20.778 | 17.097 | 0.481 | 0.471 |  |
| M2_Graph_NoAnn | 9 | 20.689 | 22.303 | 18.799 | 0.384 | 0.374 |  |
| M3_Graph_NoCrossEdge | 9 | 19.600 | 20.276 | 16.685 | 0.501 | 0.497 |  |
| M1_Graph_Full | 9 | 19.759 | 20.334 | 16.712 | 0.496 | 0.489 |  |
| B0_ConstMedian | 1 | 27.004 | 25.025 | 25.400 | NA | -0.055 |  |

Spearman is `NA` for a constant predictor (for example B0_ConstMedian) or outcome.

## Confirmatory family: paired t_8, Bonferroni 97.5% (sections 3-7, 14)

Track 1, Family-macro MAE; margin +/-0.50 pp; simultaneous level 0.950.

| Contrast | n | Mean diff | SD | t crit | 97.5% CI | Region |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| M1_Graph_Full - B4_Pos1D_SeqAnn | 9 | +1.136 | 0.596 | 2.7515 | [+0.589, +1.683] | MATERIAL_INFERIORITY |
| M1_Graph_Full - M3_Graph_NoCrossEdge | 9 | +1.082 | 0.544 | 2.7515 | [+0.583, +1.581] | MATERIAL_INFERIORITY |

**Joint verdict: JOINT** - Both contrasts establish MATERIAL_INFERIORITY for M1.

Regions use strict inequalities: an interval touching +/-0.50 is INCONCLUSIVE.

Alternative weightings (sensitivity, not confirmatory):

| Contrast | n | Mean diff | SD | t crit | 97.5% CI | Region |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| M1_Graph_Full - B4_Pos1D_SeqAnn (Equal-family equal-cluster MAE) | 9 | +1.110 | 0.669 | 2.7515 | [+0.496, +1.724] | INCONCLUSIVE |
| M1_Graph_Full - B4_Pos1D_SeqAnn (Cluster-macro MAE) | 9 | -0.508 | 0.428 | 2.7515 | [-0.901, -0.115] | INCONCLUSIVE |
| M1_Graph_Full - B4_Pos1D_SeqAnn (Row MAE) | 9 | +0.155 | 0.750 | 2.7515 | [-0.533, +0.843] | INCONCLUSIVE |
| M1_Graph_Full - M3_Graph_NoCrossEdge (Equal-family equal-cluster MAE) | 9 | +0.967 | 0.556 | 2.7515 | [+0.457, +1.477] | INCONCLUSIVE |
| M1_Graph_Full - M3_Graph_NoCrossEdge (Cluster-macro MAE) | 9 | -0.382 | 0.451 | 2.7515 | [-0.796, +0.032] | INCONCLUSIVE |
| M1_Graph_Full - M3_Graph_NoCrossEdge (Row MAE) | 9 | +0.035 | 0.664 | 2.7515 | [-0.574, +0.643] | INCONCLUSIVE |

## Secondary contrasts (descriptive)

| Track | Contrast | n | Mean diff | SD | t crit | 97.5% CI | Region |
| --- | --- | ---: | ---: | ---: | ---: | --- | --- |
| Track 1 | M1_Graph_Full - M2_Graph_NoAnn | 9 | +0.036 | 0.601 | 2.7515 | [-0.515, +0.587] | INCONCLUSIVE |
| Track 2 | M1_Graph_Full - B4_Pos1D_SeqAnn | 9 | -0.088 | 0.616 | 2.7515 | [-0.653, +0.477] | INCONCLUSIVE |
| Track 2 | M1_Graph_Full - M3_Graph_NoCrossEdge | 9 | +0.159 | 0.753 | 2.7515 | [-0.532, +0.849] | INCONCLUSIVE |
| Track 2 | M1_Graph_Full - M2_Graph_NoAnn | 9 | -0.930 | 0.925 | 2.7515 | [-1.778, -0.082] | INCONCLUSIVE |

Track 2 regions are descriptive; only the Track 1 family is confirmatory.

## Paired group x seed bootstrap (section 8)

20,000 draws per analysis; entropy 20261224; percentile interval [2.5, 97.5] (type 7); suppressed when fewer than 95% of draws are valid.

| Track | Resampled | Statistic | Kind | Estimate | 95% CI | Valid fraction |
| --- | --- | --- | --- | ---: | --- | ---: |
| Track 1 | family only | B3_MLP_Summary | model MAE | 22.580 | [20.766, 24.517] | 1.0000 |
| Track 1 | family only | B4_Pos1D_SeqAnn | model MAE | 23.491 | [21.341, 25.779] | 1.0000 |
| Track 1 | family only | M2_Graph_NoAnn | model MAE | 24.591 | [22.894, 26.379] | 1.0000 |
| Track 1 | family only | M3_Graph_NoCrossEdge | model MAE | 23.544 | [21.173, 26.029] | 1.0000 |
| Track 1 | family only | M1_Graph_Full | model MAE | 24.626 | [21.902, 27.669] | 1.0000 |
| Track 1 | family only | B0_ConstMedian | model MAE | 27.618 | [25.826, 29.468] | 1.0000 |
| Track 1 | family only | M1_Graph_Full - B4_Pos1D_SeqAnn | paired difference | +1.136 | [-0.322, +3.147] | 1.0000 |
| Track 1 | family only | M1_Graph_Full - M3_Graph_NoCrossEdge | paired difference | +1.082 | [-0.111, +2.599] | 1.0000 |
| Track 1 | family only | M1_Graph_Full - M2_Graph_NoAnn | paired difference | +0.036 | [-1.889, +2.013] | 1.0000 |
| Track 1 | seed only | B3_MLP_Summary | model MAE | 22.580 | [22.330, 22.863] | 1.0000 |
| Track 1 | seed only | B4_Pos1D_SeqAnn | model MAE | 23.491 | [23.177, 23.787] | 1.0000 |
| Track 1 | seed only | M2_Graph_NoAnn | model MAE | 24.591 | [24.159, 24.968] | 1.0000 |
| Track 1 | seed only | M3_Graph_NoCrossEdge | model MAE | 23.544 | [23.274, 23.825] | 1.0000 |
| Track 1 | seed only | M1_Graph_Full | model MAE | 24.626 | [24.388, 24.846] | 1.0000 |
| Track 1 | seed only | B0_ConstMedian | model MAE | 27.618 | [27.618, 27.618] | 1.0000 |
| Track 1 | seed only | M1_Graph_Full - B4_Pos1D_SeqAnn | paired difference | +1.136 | [+0.750, +1.481] | 1.0000 |
| Track 1 | seed only | M1_Graph_Full - M3_Graph_NoCrossEdge | paired difference | +1.082 | [+0.751, +1.420] | 1.0000 |
| Track 1 | seed only | M1_Graph_Full - M2_Graph_NoAnn | paired difference | +0.036 | [-0.311, +0.427] | 1.0000 |
| Track 1 | family x seed | B3_MLP_Summary | model MAE | 22.580 | [20.697, 24.577] | 1.0000 |
| Track 1 | family x seed | B4_Pos1D_SeqAnn | model MAE | 23.491 | [21.301, 25.825] | 1.0000 |
| Track 1 | family x seed | M2_Graph_NoAnn | model MAE | 24.591 | [22.844, 26.526] | 1.0000 |
| Track 1 | family x seed | M3_Graph_NoCrossEdge | model MAE | 23.544 | [21.145, 26.128] | 1.0000 |
| Track 1 | family x seed | M1_Graph_Full | model MAE | 24.626 | [21.886, 27.790] | 1.0000 |
| Track 1 | family x seed | B0_ConstMedian | model MAE | 27.618 | [25.867, 29.501] | 1.0000 |
| Track 1 | family x seed | M1_Graph_Full - B4_Pos1D_SeqAnn | paired difference | +1.136 | [-0.433, +3.277] | 1.0000 |
| Track 1 | family x seed | M1_Graph_Full - M3_Graph_NoCrossEdge | paired difference | +1.082 | [-0.190, +2.763] | 1.0000 |
| Track 1 | family x seed | M1_Graph_Full - M2_Graph_NoAnn | paired difference | +0.036 | [-1.944, +2.131] | 1.0000 |
| Track 2 | cluster only | B3_MLP_Summary | model MAE | 18.984 | [18.283, 19.723] | 1.0000 |
| Track 2 | cluster only | B4_Pos1D_SeqAnn | model MAE | 19.847 | [18.942, 20.877] | 1.0000 |
| Track 2 | cluster only | M2_Graph_NoAnn | model MAE | 20.689 | [19.801, 21.650] | 1.0000 |
| Track 2 | cluster only | M3_Graph_NoCrossEdge | model MAE | 19.600 | [18.687, 20.607] | 1.0000 |
| Track 2 | cluster only | M1_Graph_Full | model MAE | 19.759 | [18.353, 21.723] | 1.0000 |
| Track 2 | cluster only | B0_ConstMedian | model MAE | 27.004 | [25.683, 28.352] | 1.0000 |
| Track 2 | cluster only | M1_Graph_Full - B4_Pos1D_SeqAnn | paired difference | -0.088 | [-1.242, +1.823] | 1.0000 |
| Track 2 | cluster only | M1_Graph_Full - M3_Graph_NoCrossEdge | paired difference | +0.159 | [-1.046, +2.098] | 1.0000 |
| Track 2 | cluster only | M1_Graph_Full - M2_Graph_NoAnn | paired difference | -0.930 | [-2.097, +0.801] | 1.0000 |
| Track 2 | seed only | B3_MLP_Summary | model MAE | 18.984 | [18.704, 19.265] | 1.0000 |
| Track 2 | seed only | B4_Pos1D_SeqAnn | model MAE | 19.847 | [19.685, 19.997] | 1.0000 |
| Track 2 | seed only | M2_Graph_NoAnn | model MAE | 20.689 | [20.347, 21.024] | 1.0000 |
| Track 2 | seed only | M3_Graph_NoCrossEdge | model MAE | 19.600 | [19.324, 19.890] | 1.0000 |
| Track 2 | seed only | M1_Graph_Full | model MAE | 19.759 | [19.324, 20.159] | 1.0000 |
| Track 2 | seed only | B0_ConstMedian | model MAE | 27.004 | [27.004, 27.004] | 1.0000 |
| Track 2 | seed only | M1_Graph_Full - B4_Pos1D_SeqAnn | paired difference | -0.088 | [-0.491, +0.266] | 1.0000 |
| Track 2 | seed only | M1_Graph_Full - M3_Graph_NoCrossEdge | paired difference | +0.159 | [-0.290, +0.635] | 1.0000 |
| Track 2 | seed only | M1_Graph_Full - M2_Graph_NoAnn | paired difference | -0.930 | [-1.503, -0.364] | 1.0000 |
| Track 2 | cluster x seed | B3_MLP_Summary | model MAE | 18.984 | [18.206, 19.827] | 1.0000 |
| Track 2 | cluster x seed | B4_Pos1D_SeqAnn | model MAE | 19.847 | [18.885, 20.897] | 1.0000 |
| Track 2 | cluster x seed | M2_Graph_NoAnn | model MAE | 20.689 | [19.703, 21.739] | 1.0000 |
| Track 2 | cluster x seed | M3_Graph_NoCrossEdge | model MAE | 19.600 | [18.618, 20.669] | 1.0000 |
| Track 2 | cluster x seed | M1_Graph_Full | model MAE | 19.759 | [18.267, 21.848] | 1.0000 |
| Track 2 | cluster x seed | B0_ConstMedian | model MAE | 27.004 | [25.708, 28.359] | 1.0000 |
| Track 2 | cluster x seed | M1_Graph_Full - B4_Pos1D_SeqAnn | paired difference | -0.088 | [-1.330, +1.970] | 1.0000 |
| Track 2 | cluster x seed | M1_Graph_Full - M3_Graph_NoCrossEdge | paired difference | +0.159 | [-1.137, +2.286] | 1.0000 |
| Track 2 | cluster x seed | M1_Graph_Full - M2_Graph_NoAnn | paired difference | -0.930 | [-2.204, +1.086] | 1.0000 |

## Deletion sensitivity: leave-one-family-out and leave-one-seed-out

### Track 1: M1_Graph_Full - B4_Pos1D_SeqAnn

Leave one family out:

| Deleted | Runs | Rows | Families | Mean diff | 97.5% CI | Region |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| FAM_01 | 9 | 30,342 | 44 | +1.173 | [+0.617, +1.729] | MATERIAL_INFERIORITY |
| FAM_02 | 9 | 30,696 | 44 | +1.169 | [+0.616, +1.722] | MATERIAL_INFERIORITY |
| FAM_03 | 9 | 27,492 | 44 | +1.156 | [+0.600, +1.712] | MATERIAL_INFERIORITY |
| FAM_04 | 9 | 31,131 | 44 | +1.122 | [+0.620, +1.624] | MATERIAL_INFERIORITY |
| FAM_05 | 9 | 31,134 | 44 | +1.213 | [+0.693, +1.732] | MATERIAL_INFERIORITY |
| FAM_06 | 9 | 29,322 | 44 | +1.136 | [+0.565, +1.706] | MATERIAL_INFERIORITY |
| FAM_07 | 9 | 28,194 | 44 | +1.169 | [+0.617, +1.721] | MATERIAL_INFERIORITY |
| FAM_08 | 9 | 31,081 | 44 | +1.144 | [+0.602, +1.687] | MATERIAL_INFERIORITY |
| FAM_09 | 9 | 30,147 | 44 | +1.161 | [+0.595, +1.727] | MATERIAL_INFERIORITY |
| FAM_10 | 9 | 31,137 | 44 | +0.357 | [-0.105, +0.819] | INCONCLUSIVE |
| FAM_11 | 9 | 31,076 | 44 | +1.108 | [+0.564, +1.651] | MATERIAL_INFERIORITY |
| FAM_12 | 9 | 25,346 | 44 | +1.152 | [+0.595, +1.709] | MATERIAL_INFERIORITY |
| FAM_13 | 9 | 31,122 | 44 | +0.964 | [+0.350, +1.578] | INCONCLUSIVE |
| FAM_14 | 9 | 30,727 | 44 | +1.190 | [+0.645, +1.735] | MATERIAL_INFERIORITY |
| FAM_15 | 9 | 31,107 | 44 | +1.240 | [+0.739, +1.740] | MATERIAL_INFERIORITY |
| FAM_16 | 9 | 30,969 | 44 | +1.166 | [+0.606, +1.726] | MATERIAL_INFERIORITY |
| FAM_17 | 9 | 30,618 | 44 | +1.224 | [+0.679, +1.768] | MATERIAL_INFERIORITY |
| FAM_18 | 9 | 31,050 | 44 | +1.139 | [+0.599, +1.679] | MATERIAL_INFERIORITY |
| FAM_19 | 9 | 31,118 | 44 | +1.146 | [+0.613, +1.678] | MATERIAL_INFERIORITY |
| FAM_20 | 9 | 31,125 | 44 | +1.160 | [+0.589, +1.730] | MATERIAL_INFERIORITY |
| FAM_21 | 9 | 30,666 | 44 | +1.142 | [+0.601, +1.683] | MATERIAL_INFERIORITY |
| FAM_22 | 9 | 30,895 | 44 | +1.181 | [+0.595, +1.767] | MATERIAL_INFERIORITY |
| FAM_23 | 9 | 30,830 | 44 | +1.127 | [+0.564, +1.691] | MATERIAL_INFERIORITY |
| FAM_24 | 9 | 31,034 | 44 | +1.201 | [+0.664, +1.739] | MATERIAL_INFERIORITY |
| FAM_25 | 9 | 31,134 | 44 | +1.041 | [+0.532, +1.551] | MATERIAL_INFERIORITY |
| FAM_26 | 9 | 30,759 | 44 | +1.192 | [+0.666, +1.718] | MATERIAL_INFERIORITY |
| FAM_27 | 9 | 29,056 | 44 | +1.161 | [+0.600, +1.722] | MATERIAL_INFERIORITY |
| FAM_28 | 9 | 30,711 | 44 | +1.159 | [+0.591, +1.727] | MATERIAL_INFERIORITY |
| FAM_29 | 9 | 31,126 | 44 | +1.213 | [+0.701, +1.724] | MATERIAL_INFERIORITY |
| FAM_30 | 9 | 30,764 | 44 | +1.147 | [+0.585, +1.710] | MATERIAL_INFERIORITY |
| FAM_31 | 9 | 31,112 | 44 | +1.278 | [+0.759, +1.797] | MATERIAL_INFERIORITY |
| FAM_32 | 9 | 30,841 | 44 | +1.365 | [+0.866, +1.864] | MATERIAL_INFERIORITY |
| FAM_33 | 9 | 31,048 | 44 | +1.222 | [+0.681, +1.764] | MATERIAL_INFERIORITY |
| FAM_34 | 9 | 31,039 | 44 | +1.058 | [+0.481, +1.634] | INCONCLUSIVE |
| FAM_35 | 9 | 28,698 | 44 | +1.158 | [+0.607, +1.709] | MATERIAL_INFERIORITY |
| FAM_36 | 9 | 29,920 | 44 | +1.199 | [+0.631, +1.768] | MATERIAL_INFERIORITY |
| FAM_37 | 9 | 30,154 | 44 | +1.104 | [+0.516, +1.692] | MATERIAL_INFERIORITY |
| FAM_38 | 9 | 29,867 | 44 | +1.147 | [+0.583, +1.710] | MATERIAL_INFERIORITY |
| FAM_39 | 9 | 31,005 | 44 | +1.158 | [+0.595, +1.720] | MATERIAL_INFERIORITY |
| FAM_40 | 9 | 31,005 | 44 | +1.110 | [+0.431, +1.789] | INCONCLUSIVE |
| FAM_41 | 9 | 29,815 | 44 | +1.142 | [+0.583, +1.700] | MATERIAL_INFERIORITY |
| FAM_42 | 9 | 30,899 | 44 | +1.125 | [+0.573, +1.677] | MATERIAL_INFERIORITY |
| FAM_43 | 9 | 30,868 | 44 | +1.144 | [+0.560, +1.729] | MATERIAL_INFERIORITY |
| FAM_44 | 9 | 31,095 | 44 | +0.923 | [+0.332, +1.513] | INCONCLUSIVE |
| FAM_45 | 9 | 30,797 | 44 | +1.124 | [+0.537, +1.712] | MATERIAL_INFERIORITY |

Leave one seed out:

| Deleted | Runs | Rows | Families | Mean diff | 97.5% CI | Region |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| 101 | 8 | 31,138 | 45 | +1.112 | [+0.476, +1.748] | INCONCLUSIVE |
| 103 | 8 | 31,138 | 45 | +1.069 | [+0.466, +1.673] | INCONCLUSIVE |
| 107 | 8 | 31,138 | 45 | +1.271 | [+0.800, +1.741] | MATERIAL_INFERIORITY |
| 109 | 8 | 31,138 | 45 | +1.116 | [+0.479, +1.753] | INCONCLUSIVE |
| 113 | 8 | 31,138 | 45 | +1.143 | [+0.503, +1.783] | MATERIAL_INFERIORITY |
| 127 | 8 | 31,138 | 45 | +1.226 | [+0.656, +1.796] | MATERIAL_INFERIORITY |
| 131 | 8 | 31,138 | 45 | +1.166 | [+0.534, +1.799] | MATERIAL_INFERIORITY |
| 137 | 8 | 31,138 | 45 | +1.057 | [+0.469, +1.644] | INCONCLUSIVE |
| 139 | 8 | 31,138 | 45 | +1.062 | [+0.467, +1.656] | INCONCLUSIVE |

Largest cluster deleted:

| Deleted | Runs | Rows | Families | Mean diff | 97.5% CI | Region |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| KM15_01164 | 9 | 29,948 | 45 | +1.268 | [+0.701, +1.834] | MATERIAL_INFERIORITY |

### Track 1: M1_Graph_Full - M3_Graph_NoCrossEdge

Leave one family out:

| Deleted | Runs | Rows | Families | Mean diff | 97.5% CI | Region |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| FAM_01 | 9 | 30,342 | 44 | +1.109 | [+0.587, +1.631] | MATERIAL_INFERIORITY |
| FAM_02 | 9 | 30,696 | 44 | +1.105 | [+0.598, +1.612] | MATERIAL_INFERIORITY |
| FAM_03 | 9 | 27,492 | 44 | +1.105 | [+0.588, +1.621] | MATERIAL_INFERIORITY |
| FAM_04 | 9 | 31,131 | 44 | +0.994 | [+0.480, +1.509] | INCONCLUSIVE |
| FAM_05 | 9 | 31,134 | 44 | +1.087 | [+0.606, +1.569] | MATERIAL_INFERIORITY |
| FAM_06 | 9 | 29,322 | 44 | +1.028 | [+0.446, +1.610] | INCONCLUSIVE |
| FAM_07 | 9 | 28,194 | 44 | +1.103 | [+0.600, +1.607] | MATERIAL_INFERIORITY |
| FAM_08 | 9 | 31,081 | 44 | +1.070 | [+0.598, +1.542] | MATERIAL_INFERIORITY |
| FAM_09 | 9 | 30,147 | 44 | +1.088 | [+0.573, +1.603] | MATERIAL_INFERIORITY |
| FAM_10 | 9 | 31,137 | 44 | +0.501 | [+0.103, +0.900] | INCONCLUSIVE |
| FAM_11 | 9 | 31,076 | 44 | +1.051 | [+0.558, +1.544] | MATERIAL_INFERIORITY |
| FAM_12 | 9 | 25,346 | 44 | +1.121 | [+0.598, +1.643] | MATERIAL_INFERIORITY |
| FAM_13 | 9 | 31,122 | 44 | +0.938 | [+0.461, +1.415] | INCONCLUSIVE |
| FAM_14 | 9 | 30,727 | 44 | +1.101 | [+0.603, +1.599] | MATERIAL_INFERIORITY |
| FAM_15 | 9 | 31,107 | 44 | +1.093 | [+0.587, +1.600] | MATERIAL_INFERIORITY |
| FAM_16 | 9 | 30,969 | 44 | +1.101 | [+0.565, +1.637] | MATERIAL_INFERIORITY |
| FAM_17 | 9 | 30,618 | 44 | +1.172 | [+0.726, +1.618] | MATERIAL_INFERIORITY |
| FAM_18 | 9 | 31,050 | 44 | +1.060 | [+0.549, +1.571] | MATERIAL_INFERIORITY |
| FAM_19 | 9 | 31,118 | 44 | +1.081 | [+0.571, +1.590] | MATERIAL_INFERIORITY |
| FAM_20 | 9 | 31,125 | 44 | +1.082 | [+0.594, +1.571] | MATERIAL_INFERIORITY |
| FAM_21 | 9 | 30,666 | 44 | +1.193 | [+0.693, +1.694] | MATERIAL_INFERIORITY |
| FAM_22 | 9 | 30,895 | 44 | +1.137 | [+0.637, +1.637] | MATERIAL_INFERIORITY |
| FAM_23 | 9 | 30,830 | 44 | +1.069 | [+0.562, +1.576] | MATERIAL_INFERIORITY |
| FAM_24 | 9 | 31,034 | 44 | +1.141 | [+0.647, +1.635] | MATERIAL_INFERIORITY |
| FAM_25 | 9 | 31,134 | 44 | +1.039 | [+0.579, +1.500] | MATERIAL_INFERIORITY |
| FAM_26 | 9 | 30,759 | 44 | +1.135 | [+0.640, +1.630] | MATERIAL_INFERIORITY |
| FAM_27 | 9 | 29,056 | 44 | +1.113 | [+0.623, +1.602] | MATERIAL_INFERIORITY |
| FAM_28 | 9 | 30,711 | 44 | +1.124 | [+0.602, +1.646] | MATERIAL_INFERIORITY |
| FAM_29 | 9 | 31,126 | 44 | +1.040 | [+0.464, +1.617] | INCONCLUSIVE |
| FAM_30 | 9 | 30,764 | 44 | +1.112 | [+0.610, +1.615] | MATERIAL_INFERIORITY |
| FAM_31 | 9 | 31,112 | 44 | +1.205 | [+0.687, +1.722] | MATERIAL_INFERIORITY |
| FAM_32 | 9 | 30,841 | 44 | +1.310 | [+0.806, +1.814] | MATERIAL_INFERIORITY |
| FAM_33 | 9 | 31,048 | 44 | +1.191 | [+0.654, +1.728] | MATERIAL_INFERIORITY |
| FAM_34 | 9 | 31,039 | 44 | +0.979 | [+0.491, +1.468] | INCONCLUSIVE |
| FAM_35 | 9 | 28,698 | 44 | +1.103 | [+0.592, +1.614] | MATERIAL_INFERIORITY |
| FAM_36 | 9 | 29,920 | 44 | +1.141 | [+0.567, +1.715] | MATERIAL_INFERIORITY |
| FAM_37 | 9 | 30,154 | 44 | +1.082 | [+0.589, +1.575] | MATERIAL_INFERIORITY |
| FAM_38 | 9 | 29,867 | 44 | +1.086 | [+0.609, +1.563] | MATERIAL_INFERIORITY |
| FAM_39 | 9 | 31,005 | 44 | +1.104 | [+0.596, +1.611] | MATERIAL_INFERIORITY |
| FAM_40 | 9 | 31,005 | 44 | +1.057 | [+0.599, +1.514] | MATERIAL_INFERIORITY |
| FAM_41 | 9 | 29,815 | 44 | +1.087 | [+0.577, +1.597] | MATERIAL_INFERIORITY |
| FAM_42 | 9 | 30,899 | 44 | +1.074 | [+0.567, +1.581] | MATERIAL_INFERIORITY |
| FAM_43 | 9 | 30,868 | 44 | +1.082 | [+0.565, +1.598] | MATERIAL_INFERIORITY |
| FAM_44 | 9 | 31,095 | 44 | +1.010 | [+0.420, +1.599] | INCONCLUSIVE |
| FAM_45 | 9 | 30,797 | 44 | +1.084 | [+0.583, +1.584] | MATERIAL_INFERIORITY |

Leave one seed out:

| Deleted | Runs | Rows | Families | Mean diff | 97.5% CI | Region |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| 101 | 8 | 31,138 | 45 | +1.145 | [+0.596, +1.693] | MATERIAL_INFERIORITY |
| 103 | 8 | 31,138 | 45 | +1.034 | [+0.470, +1.598] | INCONCLUSIVE |
| 107 | 8 | 31,138 | 45 | +1.084 | [+0.499, +1.668] | INCONCLUSIVE |
| 109 | 8 | 31,138 | 45 | +1.004 | [+0.476, +1.531] | INCONCLUSIVE |
| 113 | 8 | 31,138 | 45 | +0.984 | [+0.492, +1.475] | INCONCLUSIVE |
| 127 | 8 | 31,138 | 45 | +1.179 | [+0.686, +1.673] | MATERIAL_INFERIORITY |
| 131 | 8 | 31,138 | 45 | +1.112 | [+0.536, +1.689] | MATERIAL_INFERIORITY |
| 137 | 8 | 31,138 | 45 | +1.144 | [+0.594, +1.693] | MATERIAL_INFERIORITY |
| 139 | 8 | 31,138 | 45 | +1.053 | [+0.476, +1.630] | INCONCLUSIVE |

Largest cluster deleted:

| Deleted | Runs | Rows | Families | Mean diff | 97.5% CI | Region |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| KM15_01164 | 9 | 29,948 | 45 | +1.202 | [+0.677, +1.726] | MATERIAL_INFERIORITY |

### Track 2: M1_Graph_Full - B4_Pos1D_SeqAnn

Leave one family out:

| Deleted | Runs | Rows | Families | Mean diff | 97.5% CI | Region |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| FAM_01 | 9 | 30,342 | 44 | -0.082 | [-0.654, +0.491] | INCONCLUSIVE |
| FAM_02 | 9 | 30,696 | 44 | -0.090 | [-0.666, +0.485] | INCONCLUSIVE |
| FAM_03 | 9 | 27,492 | 44 | -0.067 | [-0.638, +0.504] | INCONCLUSIVE |
| FAM_04 | 9 | 31,131 | 44 | -0.040 | [-0.615, +0.534] | INCONCLUSIVE |
| FAM_05 | 9 | 31,134 | 44 | -0.063 | [-0.648, +0.521] | INCONCLUSIVE |
| FAM_06 | 9 | 29,322 | 44 | -0.103 | [-0.678, +0.473] | INCONCLUSIVE |
| FAM_07 | 9 | 28,194 | 44 | -0.086 | [-0.674, +0.502] | INCONCLUSIVE |
| FAM_08 | 9 | 31,081 | 44 | -0.104 | [-0.590, +0.381] | INCONCLUSIVE |
| FAM_09 | 9 | 30,147 | 44 | -0.093 | [-0.670, +0.484] | INCONCLUSIVE |
| FAM_10 | 9 | 31,137 | 44 | -0.940 | [-1.331, -0.550] | MATERIAL_SUPERIORITY |
| FAM_11 | 9 | 31,076 | 44 | -0.112 | [-0.670, +0.446] | INCONCLUSIVE |
| FAM_12 | 9 | 25,346 | 44 | -0.058 | [-0.651, +0.535] | INCONCLUSIVE |
| FAM_13 | 9 | 31,122 | 44 | -0.073 | [-0.656, +0.511] | INCONCLUSIVE |
| FAM_14 | 9 | 30,727 | 44 | -0.067 | [-0.624, +0.490] | INCONCLUSIVE |
| FAM_15 | 9 | 31,107 | 44 | -0.006 | [-0.565, +0.554] | INCONCLUSIVE |
| FAM_16 | 9 | 30,969 | 44 | -0.077 | [-0.653, +0.499] | INCONCLUSIVE |
| FAM_17 | 9 | 30,618 | 44 | -0.023 | [-0.571, +0.526] | INCONCLUSIVE |
| FAM_18 | 9 | 31,050 | 44 | -0.101 | [-0.649, +0.448] | INCONCLUSIVE |
| FAM_19 | 9 | 31,118 | 44 | -0.100 | [-0.674, +0.474] | INCONCLUSIVE |
| FAM_20 | 9 | 31,125 | 44 | -0.150 | [-0.696, +0.397] | INCONCLUSIVE |
| FAM_21 | 9 | 30,666 | 44 | -0.070 | [-0.643, +0.504] | INCONCLUSIVE |
| FAM_22 | 9 | 30,895 | 44 | -0.078 | [-0.683, +0.527] | INCONCLUSIVE |
| FAM_23 | 9 | 30,830 | 44 | -0.094 | [-0.672, +0.484] | INCONCLUSIVE |
| FAM_24 | 9 | 31,034 | 44 | -0.063 | [-0.655, +0.529] | INCONCLUSIVE |
| FAM_25 | 9 | 31,134 | 44 | -0.145 | [-0.717, +0.428] | INCONCLUSIVE |
| FAM_26 | 9 | 30,759 | 44 | -0.100 | [-0.679, +0.479] | INCONCLUSIVE |
| FAM_27 | 9 | 29,056 | 44 | -0.075 | [-0.645, +0.496] | INCONCLUSIVE |
| FAM_28 | 9 | 30,711 | 44 | -0.094 | [-0.657, +0.468] | INCONCLUSIVE |
| FAM_29 | 9 | 31,126 | 44 | -0.086 | [-0.641, +0.469] | INCONCLUSIVE |
| FAM_30 | 9 | 30,764 | 44 | -0.071 | [-0.647, +0.506] | INCONCLUSIVE |
| FAM_31 | 9 | 31,112 | 44 | +0.010 | [-0.569, +0.590] | INCONCLUSIVE |
| FAM_32 | 9 | 30,841 | 44 | +0.001 | [-0.585, +0.587] | INCONCLUSIVE |
| FAM_33 | 9 | 31,048 | 44 | -0.060 | [-0.618, +0.498] | INCONCLUSIVE |
| FAM_34 | 9 | 31,039 | 44 | -0.051 | [-0.651, +0.548] | INCONCLUSIVE |
| FAM_35 | 9 | 28,698 | 44 | -0.069 | [-0.651, +0.513] | INCONCLUSIVE |
| FAM_36 | 9 | 29,920 | 44 | -0.077 | [-0.654, +0.500] | INCONCLUSIVE |
| FAM_37 | 9 | 30,154 | 44 | -0.084 | [-0.666, +0.497] | INCONCLUSIVE |
| FAM_38 | 9 | 29,867 | 44 | +0.026 | [-0.546, +0.597] | INCONCLUSIVE |
| FAM_39 | 9 | 31,005 | 44 | -0.057 | [-0.628, +0.514] | INCONCLUSIVE |
| FAM_40 | 9 | 31,005 | 44 | -0.030 | [-0.613, +0.552] | INCONCLUSIVE |
| FAM_41 | 9 | 29,815 | 44 | -0.063 | [-0.642, +0.516] | INCONCLUSIVE |
| FAM_42 | 9 | 30,899 | 44 | -0.125 | [-0.726, +0.475] | INCONCLUSIVE |
| FAM_43 | 9 | 30,868 | 44 | +0.010 | [-0.555, +0.576] | INCONCLUSIVE |
| FAM_44 | 9 | 31,095 | 44 | -0.033 | [-0.599, +0.533] | INCONCLUSIVE |
| FAM_45 | 9 | 30,797 | 44 | -0.063 | [-0.640, +0.513] | INCONCLUSIVE |

Leave one seed out:

| Deleted | Runs | Rows | Families | Mean diff | 97.5% CI | Region |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| 101 | 8 | 31,138 | 45 | -0.064 | [-0.720, +0.593] | INCONCLUSIVE |
| 103 | 8 | 31,138 | 45 | +0.075 | [-0.324, +0.475] | PRACTICAL_EQUIVALENCE |
| 107 | 8 | 31,138 | 45 | -0.181 | [-0.772, +0.410] | INCONCLUSIVE |
| 109 | 8 | 31,138 | 45 | -0.179 | [-0.773, +0.416] | INCONCLUSIVE |
| 113 | 8 | 31,138 | 45 | -0.042 | [-0.687, +0.602] | INCONCLUSIVE |
| 127 | 8 | 31,138 | 45 | -0.103 | [-0.763, +0.557] | INCONCLUSIVE |
| 131 | 8 | 31,138 | 45 | -0.097 | [-0.758, +0.563] | INCONCLUSIVE |
| 137 | 8 | 31,138 | 45 | -0.086 | [-0.747, +0.576] | INCONCLUSIVE |
| 139 | 8 | 31,138 | 45 | -0.119 | [-0.773, +0.535] | INCONCLUSIVE |

Largest cluster deleted:

| Deleted | Runs | Rows | Families | Mean diff | 97.5% CI | Region |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| KM15_01164 | 9 | 29,948 | 45 | -0.093 | [-0.657, +0.472] | INCONCLUSIVE |

### Track 2: M1_Graph_Full - M3_Graph_NoCrossEdge

Leave one family out:

| Deleted | Runs | Rows | Families | Mean diff | 97.5% CI | Region |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| FAM_01 | 9 | 30,342 | 44 | +0.174 | [-0.529, +0.877] | INCONCLUSIVE |
| FAM_02 | 9 | 30,696 | 44 | +0.155 | [-0.551, +0.861] | INCONCLUSIVE |
| FAM_03 | 9 | 27,492 | 44 | +0.197 | [-0.506, +0.901] | INCONCLUSIVE |
| FAM_04 | 9 | 31,131 | 44 | +0.165 | [-0.556, +0.886] | INCONCLUSIVE |
| FAM_05 | 9 | 31,134 | 44 | +0.154 | [-0.533, +0.842] | INCONCLUSIVE |
| FAM_06 | 9 | 29,322 | 44 | +0.136 | [-0.575, +0.846] | INCONCLUSIVE |
| FAM_07 | 9 | 28,194 | 44 | +0.163 | [-0.545, +0.871] | INCONCLUSIVE |
| FAM_08 | 9 | 31,081 | 44 | +0.156 | [-0.559, +0.872] | INCONCLUSIVE |
| FAM_09 | 9 | 30,147 | 44 | +0.158 | [-0.543, +0.858] | INCONCLUSIVE |
| FAM_10 | 9 | 31,137 | 44 | -0.700 | [-1.114, -0.286] | INCONCLUSIVE |
| FAM_11 | 9 | 31,076 | 44 | +0.122 | [-0.580, +0.825] | INCONCLUSIVE |
| FAM_12 | 9 | 25,346 | 44 | +0.153 | [-0.550, +0.855] | INCONCLUSIVE |
| FAM_13 | 9 | 31,122 | 44 | +0.142 | [-0.561, +0.845] | INCONCLUSIVE |
| FAM_14 | 9 | 30,727 | 44 | +0.180 | [-0.520, +0.881] | INCONCLUSIVE |
| FAM_15 | 9 | 31,107 | 44 | +0.206 | [-0.490, +0.903] | INCONCLUSIVE |
| FAM_16 | 9 | 30,969 | 44 | +0.162 | [-0.524, +0.848] | INCONCLUSIVE |
| FAM_17 | 9 | 30,618 | 44 | +0.251 | [-0.406, +0.908] | INCONCLUSIVE |
| FAM_18 | 9 | 31,050 | 44 | +0.116 | [-0.585, +0.817] | INCONCLUSIVE |
| FAM_19 | 9 | 31,118 | 44 | +0.127 | [-0.570, +0.825] | INCONCLUSIVE |
| FAM_20 | 9 | 31,125 | 44 | +0.122 | [-0.579, +0.823] | INCONCLUSIVE |
| FAM_21 | 9 | 30,666 | 44 | +0.185 | [-0.518, +0.889] | INCONCLUSIVE |
| FAM_22 | 9 | 30,895 | 44 | +0.136 | [-0.581, +0.852] | INCONCLUSIVE |
| FAM_23 | 9 | 30,830 | 44 | +0.153 | [-0.551, +0.857] | INCONCLUSIVE |
| FAM_24 | 9 | 31,034 | 44 | +0.187 | [-0.517, +0.891] | INCONCLUSIVE |
| FAM_25 | 9 | 31,134 | 44 | +0.159 | [-0.524, +0.843] | INCONCLUSIVE |
| FAM_26 | 9 | 30,759 | 44 | +0.171 | [-0.524, +0.866] | INCONCLUSIVE |
| FAM_27 | 9 | 29,056 | 44 | +0.172 | [-0.534, +0.878] | INCONCLUSIVE |
| FAM_28 | 9 | 30,711 | 44 | +0.168 | [-0.534, +0.870] | INCONCLUSIVE |
| FAM_29 | 9 | 31,126 | 44 | +0.174 | [-0.508, +0.856] | INCONCLUSIVE |
| FAM_30 | 9 | 30,764 | 44 | +0.168 | [-0.544, +0.881] | INCONCLUSIVE |
| FAM_31 | 9 | 31,112 | 44 | +0.228 | [-0.430, +0.887] | INCONCLUSIVE |
| FAM_32 | 9 | 30,841 | 44 | +0.243 | [-0.458, +0.944] | INCONCLUSIVE |
| FAM_33 | 9 | 31,048 | 44 | +0.225 | [-0.469, +0.920] | INCONCLUSIVE |
| FAM_34 | 9 | 31,039 | 44 | +0.223 | [-0.466, +0.911] | INCONCLUSIVE |
| FAM_35 | 9 | 28,698 | 44 | +0.164 | [-0.537, +0.866] | INCONCLUSIVE |
| FAM_36 | 9 | 29,920 | 44 | +0.170 | [-0.540, +0.879] | INCONCLUSIVE |
| FAM_37 | 9 | 30,154 | 44 | +0.161 | [-0.550, +0.873] | INCONCLUSIVE |
| FAM_38 | 9 | 29,867 | 44 | +0.205 | [-0.500, +0.909] | INCONCLUSIVE |
| FAM_39 | 9 | 31,005 | 44 | +0.190 | [-0.518, +0.899] | INCONCLUSIVE |
| FAM_40 | 9 | 31,005 | 44 | +0.234 | [-0.487, +0.954] | INCONCLUSIVE |
| FAM_41 | 9 | 29,815 | 44 | +0.169 | [-0.539, +0.877] | INCONCLUSIVE |
| FAM_42 | 9 | 30,899 | 44 | +0.125 | [-0.593, +0.844] | INCONCLUSIVE |
| FAM_43 | 9 | 30,868 | 44 | +0.227 | [-0.484, +0.939] | INCONCLUSIVE |
| FAM_44 | 9 | 31,095 | 44 | +0.355 | [-0.293, +1.004] | INCONCLUSIVE |
| FAM_45 | 9 | 30,797 | 44 | +0.200 | [-0.507, +0.907] | INCONCLUSIVE |

Leave one seed out:

| Deleted | Runs | Rows | Families | Mean diff | 97.5% CI | Region |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| 101 | 8 | 31,138 | 45 | +0.249 | [-0.505, +1.004] | INCONCLUSIVE |
| 103 | 8 | 31,138 | 45 | +0.256 | [-0.489, +1.002] | INCONCLUSIVE |
| 107 | 8 | 31,138 | 45 | +0.033 | [-0.668, +0.734] | INCONCLUSIVE |
| 109 | 8 | 31,138 | 45 | +0.079 | [-0.688, +0.847] | INCONCLUSIVE |
| 113 | 8 | 31,138 | 45 | +0.260 | [-0.481, +1.000] | INCONCLUSIVE |
| 127 | 8 | 31,138 | 45 | +0.125 | [-0.677, +0.926] | INCONCLUSIVE |
| 131 | 8 | 31,138 | 45 | +0.223 | [-0.559, +1.005] | INCONCLUSIVE |
| 137 | 8 | 31,138 | 45 | +0.034 | [-0.668, +0.735] | INCONCLUSIVE |
| 139 | 8 | 31,138 | 45 | +0.168 | [-0.640, +0.977] | INCONCLUSIVE |

Largest cluster deleted:

| Deleted | Runs | Rows | Families | Mean diff | 97.5% CI | Region |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| KM15_01164 | 9 | 29,948 | 45 | +0.157 | [-0.532, +0.847] | INCONCLUSIVE |

### Track 2: M1_Graph_Full - M2_Graph_NoAnn

Leave one family out:

| Deleted | Runs | Rows | Families | Mean diff | 97.5% CI | Region |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| FAM_01 | 9 | 30,342 | 44 | -0.958 | [-1.800, -0.116] | INCONCLUSIVE |
| FAM_02 | 9 | 30,696 | 44 | -0.956 | [-1.827, -0.085] | INCONCLUSIVE |
| FAM_03 | 9 | 27,492 | 44 | -0.944 | [-1.800, -0.087] | INCONCLUSIVE |
| FAM_04 | 9 | 31,131 | 44 | -0.923 | [-1.795, -0.052] | INCONCLUSIVE |
| FAM_05 | 9 | 31,134 | 44 | -0.978 | [-1.884, -0.071] | INCONCLUSIVE |
| FAM_06 | 9 | 29,322 | 44 | -0.892 | [-1.754, -0.030] | INCONCLUSIVE |
| FAM_07 | 9 | 28,194 | 44 | -0.919 | [-1.786, -0.051] | INCONCLUSIVE |
| FAM_08 | 9 | 31,081 | 44 | -1.054 | [-1.926, -0.182] | INCONCLUSIVE |
| FAM_09 | 9 | 30,147 | 44 | -0.926 | [-1.780, -0.073] | INCONCLUSIVE |
| FAM_10 | 9 | 31,137 | 44 | -1.699 | [-2.194, -1.203] | MATERIAL_SUPERIORITY |
| FAM_11 | 9 | 31,076 | 44 | -0.899 | [-1.776, -0.022] | INCONCLUSIVE |
| FAM_12 | 9 | 25,346 | 44 | -0.886 | [-1.749, -0.024] | INCONCLUSIVE |
| FAM_13 | 9 | 31,122 | 44 | -0.873 | [-1.724, -0.021] | INCONCLUSIVE |
| FAM_14 | 9 | 30,727 | 44 | -0.807 | [-1.654, +0.039] | INCONCLUSIVE |
| FAM_15 | 9 | 31,107 | 44 | -1.147 | [-1.993, -0.301] | INCONCLUSIVE |
| FAM_16 | 9 | 30,969 | 44 | -0.955 | [-1.791, -0.119] | INCONCLUSIVE |
| FAM_17 | 9 | 30,618 | 44 | -0.814 | [-1.663, +0.034] | INCONCLUSIVE |
| FAM_18 | 9 | 31,050 | 44 | -0.862 | [-1.749, +0.025] | INCONCLUSIVE |
| FAM_19 | 9 | 31,118 | 44 | -0.976 | [-1.829, -0.123] | INCONCLUSIVE |
| FAM_20 | 9 | 31,125 | 44 | -0.892 | [-1.747, -0.037] | INCONCLUSIVE |
| FAM_21 | 9 | 30,666 | 44 | -0.790 | [-1.660, +0.079] | INCONCLUSIVE |
| FAM_22 | 9 | 30,895 | 44 | -0.861 | [-1.730, +0.008] | INCONCLUSIVE |
| FAM_23 | 9 | 30,830 | 44 | -0.916 | [-1.774, -0.059] | INCONCLUSIVE |
| FAM_24 | 9 | 31,034 | 44 | -0.951 | [-1.822, -0.080] | INCONCLUSIVE |
| FAM_25 | 9 | 31,134 | 44 | -0.853 | [-1.667, -0.039] | INCONCLUSIVE |
| FAM_26 | 9 | 30,759 | 44 | -0.898 | [-1.773, -0.023] | INCONCLUSIVE |
| FAM_27 | 9 | 29,056 | 44 | -0.934 | [-1.795, -0.073] | INCONCLUSIVE |
| FAM_28 | 9 | 30,711 | 44 | -0.982 | [-1.836, -0.127] | INCONCLUSIVE |
| FAM_29 | 9 | 31,126 | 44 | -0.909 | [-1.767, -0.051] | INCONCLUSIVE |
| FAM_30 | 9 | 30,764 | 44 | -0.918 | [-1.783, -0.053] | INCONCLUSIVE |
| FAM_31 | 9 | 31,112 | 44 | -0.875 | [-1.655, -0.095] | INCONCLUSIVE |
| FAM_32 | 9 | 30,841 | 44 | -0.881 | [-1.735, -0.027] | INCONCLUSIVE |
| FAM_33 | 9 | 31,048 | 44 | -0.922 | [-1.764, -0.081] | INCONCLUSIVE |
| FAM_34 | 9 | 31,039 | 44 | -0.796 | [-1.656, +0.065] | INCONCLUSIVE |
| FAM_35 | 9 | 28,698 | 44 | -0.960 | [-1.823, -0.096] | INCONCLUSIVE |
| FAM_36 | 9 | 29,920 | 44 | -0.901 | [-1.757, -0.045] | INCONCLUSIVE |
| FAM_37 | 9 | 30,154 | 44 | -0.861 | [-1.726, +0.003] | INCONCLUSIVE |
| FAM_38 | 9 | 29,867 | 44 | -0.858 | [-1.723, +0.008] | INCONCLUSIVE |
| FAM_39 | 9 | 31,005 | 44 | -0.942 | [-1.807, -0.078] | INCONCLUSIVE |
| FAM_40 | 9 | 31,005 | 44 | -0.987 | [-1.869, -0.106] | INCONCLUSIVE |
| FAM_41 | 9 | 29,815 | 44 | -0.920 | [-1.796, -0.044] | INCONCLUSIVE |
| FAM_42 | 9 | 30,899 | 44 | -0.922 | [-1.811, -0.034] | INCONCLUSIVE |
| FAM_43 | 9 | 30,868 | 44 | -0.779 | [-1.617, +0.059] | INCONCLUSIVE |
| FAM_44 | 9 | 31,095 | 44 | -0.938 | [-1.805, -0.071] | INCONCLUSIVE |
| FAM_45 | 9 | 30,797 | 44 | -0.939 | [-1.786, -0.093] | INCONCLUSIVE |

Leave one seed out:

| Deleted | Runs | Rows | Families | Mean diff | 97.5% CI | Region |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| 101 | 8 | 31,138 | 45 | -0.751 | [-1.560, +0.058] | INCONCLUSIVE |
| 103 | 8 | 31,138 | 45 | -0.844 | [-1.797, +0.109] | INCONCLUSIVE |
| 107 | 8 | 31,138 | 45 | -1.037 | [-1.968, -0.106] | INCONCLUSIVE |
| 109 | 8 | 31,138 | 45 | -1.046 | [-1.966, -0.126] | INCONCLUSIVE |
| 113 | 8 | 31,138 | 45 | -0.812 | [-1.730, +0.105] | INCONCLUSIVE |
| 127 | 8 | 31,138 | 45 | -0.877 | [-1.855, +0.101] | INCONCLUSIVE |
| 131 | 8 | 31,138 | 45 | -0.953 | [-1.943, +0.038] | INCONCLUSIVE |
| 137 | 8 | 31,138 | 45 | -1.086 | [-1.943, -0.229] | INCONCLUSIVE |
| 139 | 8 | 31,138 | 45 | -0.964 | [-1.951, +0.023] | INCONCLUSIVE |

Largest cluster deleted:

| Deleted | Runs | Rows | Families | Mean diff | 97.5% CI | Region |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| KM15_01164 | 9 | 29,948 | 45 | -0.946 | [-1.797, -0.095] | INCONCLUSIVE |

## G_FC census and per-fold certificates (section 15)

K_max = 15 edge-containing components (supports 5 folds); largest component 6,776 rows (0.218 of rows).

Cycle space of the family x cluster graph (one edge per row; q = E - |I| - |J| + K):

| Stratum | E | \|I\| families | \|J\| clusters | K | q | Distinct edges | q (simple) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| all_rows | 31,138 | 45 | 1,253 | 15 | 29,855 | 1,674 | 391 |
| track1_roster | 31,138 | 45 | 1,253 | 15 | 29,855 | 1,674 | 391 |
| track2_roster | 31,138 | 45 | 1,253 | 15 | 29,855 | 1,674 | 391 |

| Track | Roster | Rows | Missing | Repeated | Outside | Exact partition | G_FC components split across test folds |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | provided | 31,138 | 0 | 0 | 0 | yes | 9 |
| 2 | provided | 31,138 | 0 | 0 | 0 | yes | 14 |

Track 1 keeps every component in one test fold; Track 2 splits families across folds by design (clusters, not families, are exclusive).

Unavoidable purge P_min = sum_c n_c (r_c - 1) against realized purges:

| Track | P_min | Clusters in >1 test fold | Max folds per cluster | Sum of fold bounds | Realized purge | Excess | Identity holds | Meets bound |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 34,406 | 253 | 5 | 34,406 | 34,406 | 0 | yes | yes |
| 2 | 0 | 0 | 1 | 0 | 0 | 0 | yes | yes |

Track 2 family support: 45 families; degree < 2: FAM_08, FAM_10, FAM_19; tested with degree < 2: FAM_08, FAM_10, FAM_19; zero fitting rows: FAM_08 (fold 1), FAM_19 (fold 2), FAM_10 (fold 4). **FAIL**

| Track | Fold | Train before | Train | Val | Test | Purged | P_min fold | Excess | Shared rows | Shared fam. | Shared items | Shared clusters | Shared 15-grams | Test fam. absent from fit | Status |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 1 | 0 | 24,909 | 20,235 | 0 | 6,229 | 4,674 | 4,674 | 0 | 0 | 0 | NA | 0 | NA | 7 | UNVERIFIED |
| 1 | 1 | 24,910 | 17,751 | 0 | 6,228 | 7,159 | 7,159 | 0 | 0 | 0 | NA | 0 | NA | 9 | UNVERIFIED |
| 1 | 2 | 24,910 | 17,064 | 0 | 6,228 | 7,846 | 7,846 | 0 | 0 | 0 | NA | 0 | NA | 9 | UNVERIFIED |
| 1 | 3 | 24,911 | 17,724 | 0 | 6,227 | 7,187 | 7,187 | 0 | 0 | 0 | NA | 0 | NA | 9 | UNVERIFIED |
| 1 | 4 | 24,912 | 17,372 | 0 | 6,226 | 7,540 | 7,540 | 0 | 0 | 0 | NA | 0 | NA | 11 | UNVERIFIED |
| 2 | 0 | 24,910 | 24,910 | 0 | 6,228 | 0 | 0 | 0 | 0 | 36 | NA | 0 | NA | 0 | UNVERIFIED |
| 2 | 1 | 24,910 | 24,910 | 0 | 6,228 | 0 | 0 | 0 | 0 | 39 | NA | 0 | NA | 1 | FAIL |
| 2 | 2 | 24,910 | 24,910 | 0 | 6,228 | 0 | 0 | 0 | 0 | 36 | NA | 0 | NA | 1 | FAIL |
| 2 | 3 | 24,911 | 24,911 | 0 | 6,227 | 0 | 0 | 0 | 0 | 35 | NA | 0 | NA | 0 | UNVERIFIED |
| 2 | 4 | 24,911 | 24,911 | 0 | 6,227 | 0 | 0 | 0 | 0 | 37 | NA | 0 | NA | 1 | FAIL |

- Track 1 fold 0: UNVERIFIED - unverified: exact_items_disjoint, raw_15grams_disjoint
- Track 1 fold 1: UNVERIFIED - unverified: exact_items_disjoint, raw_15grams_disjoint
- Track 1 fold 2: UNVERIFIED - unverified: exact_items_disjoint, raw_15grams_disjoint
- Track 1 fold 3: UNVERIFIED - unverified: exact_items_disjoint, raw_15grams_disjoint
- Track 1 fold 4: UNVERIFIED - unverified: exact_items_disjoint, raw_15grams_disjoint
- Track 2 fold 0: UNVERIFIED - unverified: exact_items_disjoint, raw_15grams_disjoint
- Track 2 fold 1: FAIL - failed: test_families_supported_by_fit, test_families_degree_ge_2; unverified: exact_items_disjoint, raw_15grams_disjoint
- Track 2 fold 2: FAIL - failed: test_families_supported_by_fit, test_families_degree_ge_2; unverified: exact_items_disjoint, raw_15grams_disjoint
- Track 2 fold 3: UNVERIFIED - unverified: exact_items_disjoint, raw_15grams_disjoint
- Track 2 fold 4: FAIL - failed: test_families_supported_by_fit, test_families_degree_ge_2; unverified: exact_items_disjoint, raw_15grams_disjoint

All certificates pass: **no**. On Track 1 every test family is absent from fit by design; on Track 2 the count must be 0. Shared items and 15-grams are `NA` (status UNVERIFIED) unless `item_id` and `sequence` columns are supplied.
