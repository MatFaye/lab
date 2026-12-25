# Extension B — Benchmark B (`siRBench`) Frozen Zero-Shot Transfer & Supervised Recalibration

- Source: `siRBench_zenodo_v4_4098.csv` ($N=4098$); **Cross-panel 15-mer overlap with `CMsiRNAdb`**: `4` rows (`0.10%`); **strictly 15-mer-disjoint zero-shot subset**: `4094/4098` rows.
- Checkpoint reproduction audit vs. prior 450-run Track 1 grid (`n=135`): `max|diff| = 0.0246 pp`, `mean|diff| = 0.0006 pp`.
- Note: Raw MAE under modified-to-unmodified domain shift is reported strictly as a reference baseline; within-stratum concordance $A_h$ and Kendall $\tau_b$ are the primary zero-shot readouts.

## Table B1 — Strict Frozen Zero-Shot Evaluation (45 fits scored separately before averaging)

| Model | Subset | Within-Stratum $A_h$ (mean ± SD) | Kendall $\tau_b$ | Raw MAE (pp, ref only) |
|---|---|---:|---:|---:|
| `M1_ModGNN_Full` | `15mer_disjoint_strict` | **0.6036 ± 0.0223** | +0.1963 | 16.82 |
| `M1_ModGNN_Full` | `all_rows` | **0.6034 ± 0.0223** | +0.1961 | 16.83 |
| `M2_ModGNN_NoMod` | `15mer_disjoint_strict` | **0.6256 ± 0.0200** | +0.2389 | 19.15 |
| `M2_ModGNN_NoMod` | `all_rows` | **0.6257 ± 0.0200** | +0.2391 | 19.15 |
| `B4_Pos1D_SeqMod` | `15mer_disjoint_strict` | **0.5699 ± 0.0387** | +0.1330 | 17.47 |
| `B4_Pos1D_SeqMod` | `all_rows` | **0.5698 ± 0.0387** | +0.1328 | 17.48 |

## Table B2 — Strictly Separate Supervised 5-Fold Cross-Fitted L1 Recalibration

| Model | Subset | Raw MAE | Shift-Only MAE | Affine MAE | Target Median MAE | $G_{\mathrm{cal}}$ | $G_{\mathrm{pred}}$ |
|---|---|---:|---:|---:|---:|---:|---:|
| `M1_ModGNN_Full` | `15mer_disjoint_strict` | 14.90 | 14.85 | 14.85 | 16.51 | +0.05 | **+1.66** |
| `M1_ModGNN_Full` | `all_rows` | 14.91 | 14.86 | 14.87 | 16.52 | +0.04 | **+1.66** |
| `M2_ModGNN_NoMod` | `15mer_disjoint_strict` | 16.18 | 14.60 | 14.37 | 16.51 | +1.81 | **+2.14** |
| `M2_ModGNN_NoMod` | `all_rows` | 16.19 | 14.59 | 14.37 | 16.52 | +1.82 | **+2.15** |
| `B4_Pos1D_SeqMod` | `15mer_disjoint_strict` | 15.50 | 15.41 | 15.43 | 16.51 | +0.07 | **+1.08** |
| `B4_Pos1D_SeqMod` | `all_rows` | 15.51 | 15.42 | 15.44 | 16.52 | +0.08 | **+1.09** |
