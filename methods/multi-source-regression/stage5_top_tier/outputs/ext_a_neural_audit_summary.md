# Extension A (Gold Standard) — 3-Arm Neural Controlled Audit Intervention (`Original` / `Matched` / `Purged`)

- Fixed common outer test set: $N=31138$, $G=45$ families, 9 prime seeds.
- Exact decomposition: $\mathcal B_{\mathrm{purge}} = \Delta_{\mathrm{purged}} - \Delta_{\mathrm{original}} = \mathcal B_{\mathrm{matched}} + \mathcal B_{\mathrm{size}}$, where $\mathcal B_{\mathrm{matched}} = \Delta_{\mathrm{purged}} - \Delta_{\mathrm{matched}}$ isolates pure anti-leakage at identical training size.

## Contrast: `M1_minus_B4` (`M1_ModGNN_Full − B4_Pos1D_SeqMod`)

| Metric | `Original` $\Delta_0$ | `Matched` $\Delta_m$ | `Purged` $\Delta_1$ | $\mathcal B_{\mathrm{purge}}$ (Total) | $\mathcal B_{\mathrm{matched}}$ (Pure Anti-Leakage, 95% CI) | $\mathcal B_{\mathrm{size}}$ |
|---|---:|---:|---:|---:|---|---:|
| **Family-Macro MAE** | +1.3142 ± 0.3641 | +1.0976 ± 0.9131 | +1.1357 ± 0.5963 | -0.1784 | **+0.0381** ([-0.9523, +1.0285]) | -0.2165 |
| **Row-Weighted MAE** | +0.5130 ± 0.5147 | +0.7521 ± 0.3465 | +0.1549 ± 0.7504 | -0.3582 | **-0.5972** ([-1.0693, -0.1252]) | +0.2390 |
| **MedAE** | +0.2629 ± 0.8527 | +0.4867 ± 0.5093 | -0.2068 ± 0.7617 | -0.4697 | **-0.6935** ([-1.0561, -0.3310]) | +0.2238 |

## Contrast: `B4_minus_B3` (`B4_Pos1D_SeqMod − B3_MLP_SeqMod`)

| Metric | `Original` $\Delta_0$ | `Matched` $\Delta_m$ | `Purged` $\Delta_1$ | $\mathcal B_{\mathrm{purge}}$ (Total) | $\mathcal B_{\mathrm{matched}}$ (Pure Anti-Leakage, 95% CI) | $\mathcal B_{\mathrm{size}}$ |
|---|---:|---:|---:|---:|---|---:|
| **Family-Macro MAE** | +1.4839 ± 0.9084 | +1.1300 ± 0.5836 | +0.9108 ± 0.6572 | -0.5731 | **-0.2193** ([-1.0797, +0.6411]) | -0.3538 |
| **Row-Weighted MAE** | +0.7342 ± 0.7655 | +0.6447 ± 0.8284 | +0.4347 ± 0.4587 | -0.2995 | **-0.2100** ([-0.9165, +0.4965]) | -0.0895 |
| **MedAE** | +0.6403 ± 0.7713 | +0.5132 ± 0.7906 | +0.2426 ± 0.4341 | -0.3977 | **-0.2706** ([-0.7490, +0.2078]) | -0.1271 |

## Contrast: `M1_minus_B3` (`M1_ModGNN_Full − B3_MLP_SeqMod`)

| Metric | `Original` $\Delta_0$ | `Matched` $\Delta_m$ | `Purged` $\Delta_1$ | $\mathcal B_{\mathrm{purge}}$ (Total) | $\mathcal B_{\mathrm{matched}}$ (Pure Anti-Leakage, 95% CI) | $\mathcal B_{\mathrm{size}}$ |
|---|---:|---:|---:|---:|---|---:|
| **Family-Macro MAE** | +2.7980 ± 0.8260 | +2.2277 ± 0.4941 | +2.0465 ± 0.4972 | -0.7515 | **-0.1812** ([-0.8810, +0.5186]) | -0.5704 |
| **Row-Weighted MAE** | +1.2473 ± 0.4605 | +1.3968 ± 0.6012 | +0.5895 ± 0.6419 | -0.6577 | **-0.8072** ([-1.6552, +0.0408]) | +0.1495 |
| **MedAE** | +0.9032 ± 0.5114 | +0.9999 ± 0.4862 | +0.0358 ± 0.5752 | -0.8674 | **-0.9641** ([-1.7260, -0.2023]) | +0.0967 |

