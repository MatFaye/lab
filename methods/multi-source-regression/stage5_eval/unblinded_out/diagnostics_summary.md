# Post-Unblinding ASTRA 6.3 Diagnostics Summary

## 1. Four-Interval Uncertainty Decomposition (Track 1 Family-Macro MAE, pp)

| Contrast | Mean Δ | Confirmatory t_8 Sim 95% CI | Seed-Only Boot 95% CI | Family-Only Boot 95% CI | Crossed Boot 95% CI |
|---|---:|---|---|---|---|
| `M1_minus_B4` | +1.1357 | [+0.5888, +1.6826] | [+0.7520, +1.4803] | [-0.3338, +3.1505] | [-0.4121, +3.2008] |
| `M1_minus_M3` | +1.0820 | [+0.5828, +1.5811] | [+0.7513, +1.4196] | [-0.1264, +2.6381] | [-0.1978, +2.7067] |
| `M1_minus_B3` | +2.0465 | [+1.5905, +2.5025] | [+1.7315, +2.3439] | [+0.3017, +4.4348] | [+0.1854, +4.4392] |
| `M1_minus_M2` | +0.0357 | [-0.5152, +0.5867] | [-0.3097, +0.4198] | [-1.8834, +2.0112] | [-1.9231, +2.0424] |
| `B4_minus_B3` | +0.9108 | [+0.3080, +1.5135] | [+0.5054, +1.3094] | [-0.1282, +2.0398] | [-0.2281, +2.1830] |

## 2. Exact Covariance Identity & Leave-One-Family-Out (LOFO) Diagnostics

| Contrast | Macro Δ | Row-W Δ | Row − Macro | Cov(n_g, d_g)/n_bar | LOFO Range |
|---|---:|---:|---:|---:|---|
| `M1_minus_B4` | +1.1357 | +0.1549 | -0.9809 | -0.9809 | [+0.3567, +1.3646] |
| `M1_minus_M3` | +1.0820 | +0.0346 | -1.0474 | -1.0474 | [+0.5011, +1.3100] |
| `M1_minus_B3` | +2.0465 | +0.5895 | -1.4569 | -1.4569 | [+1.1351, +2.2622] |
| `M1_minus_M2` | +0.0357 | -0.0706 | -0.1063 | -0.1063 | [-0.3880, +0.3641] |
| `B4_minus_B3` | +0.9108 | +0.4347 | -0.4761 | -0.4761 | [+0.6146, +1.0619] |
| `B2_minus_B1_deterministic` | -1.6803 | +0.4289 | +2.1092 | +2.1092 | — |

## 3. Track 2 fitting support after inner validation

Membership source `deterministic_protocol_replay`. Remove test rows only in family–fold–seed combinations with no fitting rows. Use the identical retained row–seed pairs for the two macro columns.
Maximum test families absent from fitting by fold (0–4): 0, 2, 2, 1, 4.

| Seed | Retained rows | Excluded rows | Retained families |
|---|---:|---:|---:|
| 101 | 30672 | 466 | 42 |
| 103 | 30821 | 317 | 41 |
| 107 | 30672 | 466 | 42 |
| 109 | 31030 | 108 | 42 |
| 113 | 31060 | 78 | 42 |
| 127 | 31060 | 78 | 42 |
| 131 | 30669 | 469 | 42 |
| 137 | 31058 | 80 | 42 |
| 139 | 31031 | 107 | 42 |

MAE in pp, mean ± seed SD. Hierarchical MAE weights families, then clusters within families, then rows within each cell. Macro MAE weights families, then rows.

| Model | T2 Full (hier) | T2 Supported (hier) | T1 Common (macro) | T2 Common (macro) |
|---|---:|---:|---:|---:|
| `B3_MLP_SeqMod` | 18.9837 ± 0.4617 | 19.0068 ± 0.4057 | 22.9005 ± 0.5728 | 19.3607 ± 0.4243 |
| `B4_Pos1D_SeqMod` | 19.8473 ± 0.2580 | 20.0438 ± 0.2790 | 23.7075 ± 0.4895 | 20.5597 ± 0.3815 |
| `M2_ModGNN_NoMod` | 20.6890 ± 0.5495 | 20.8946 ± 0.4835 | 24.4489 ± 0.6650 | 21.4254 ± 0.5652 |
| `M3_ModGNN_NoCrossEdge` | 19.6004 ± 0.4637 | 19.7421 ± 0.4263 | 23.5564 ± 0.3929 | 20.2900 ± 0.4917 |
| `M1_ModGNN_Full` | 19.7589 ± 0.6823 | 18.9421 ± 0.4460 | 24.0423 ± 0.2450 | 19.4963 ± 0.3878 |
