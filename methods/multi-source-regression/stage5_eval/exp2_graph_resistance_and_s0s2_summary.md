# Experiment 2: Graph-Theoretic Cycle-Rank Census, PNPLA3 Effective-Resistance & Redundant-Cycle Bridging, and S0→S2 Common-Support Contamination

> Pure-CPU verification on complete 13-gene `CMsiRNAdb` (`43,078` unique IDs), addressing ASTRA 6.3 Editorial Review §2.1, §2.3, and §4.B.2. Zero HBV-499 references.

## 2a. Complete 13-Gene (+ Pooled) Bipartite Graph Census: $(E, |I|, |J|, K, q = E - |I| - |J| + K)$

### All Dosed Observations (`patent_ID x norm_dose`)

| Scope | Obs | $E$ (cells) | $|I|$ (patents) | $|J|$ (doses) | $K$ (comps) | $q = E - |I| - |J| + K$ | Min Bridges ($K-1$) | Shared-Dose Obs % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `ALL_13_GENES` | 41,282 | 365 | 86 | 95 | **3** | **187** | 2 | 96.3% |
| `GENE:PNPLA3` | 10,200 | 30 | 8 | 16 | **2** | **8** | 1 | 85.0% |
| `GENE:HSD17B13` | 6,683 | 105 | 9 | 63 | **1** | **34** | 0 | 80.2% |
| `GENE:AGT` | 5,278 | 76 | 17 | 43 | **3** | **19** | 2 | 90.7% |
| `GENE:LPA` | 4,182 | 49 | 7 | 33 | **1** | **10** | 0 | 70.6% |
| `GENE:INHBE` | 3,690 | 5 | 1 | 5 | **1** | **0** | 0 | 0.0% |
| `GENE:PCSK9` | 3,063 | 25 | 11 | 12 | **1** | **3** | 0 | 64.3% |
| `GENE:APP` | 2,414 | 8 | 3 | 5 | **2** | **2** | 1 | 90.1% |
| `GENE:MAPT` | 1,849 | 16 | 5 | 11 | **2** | **2** | 1 | 79.8% |
| `GENE:MARC1` | 1,414 | 11 | 3 | 8 | **1** | **1** | 0 | 51.1% |
| `GENE:CTNNB1` | 1,285 | 4 | 2 | 4 | **2** | **0** | 1 | 0.0% |
| `GENE:ANGPTL3` | 1,074 | 31 | 17 | 13 | **3** | **4** | 2 | 96.1% |
| `GENE:PLN` | 135 | 1 | 1 | 1 | **1** | **0** | 0 | 0.0% |
| `GENE:MSTN` | 15 | 4 | 2 | 4 | **2** | **0** | 1 | 0.0% |

### Convertible Molar `nM` Observations Only (Post Unit-Homogeneity Filter)

| Scope | Obs | $E$ (cells) | $|I|$ (patents) | $|J|$ (doses) | $K$ (comps) | $q = E - |I| - |J| + K$ | Min Bridges ($K-1$) | Shared-Dose Obs % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `ALL_13_GENES` | 37,163 | 261 | 59 | 69 | **1** | **134** | 0 | 96.1% |
| `GENE:PNPLA3` | 8,782 | 15 | 4 | 9 | **1** | **3** | 0 | 84.1% |
| `GENE:HSD17B13` | 6,384 | 88 | 7 | 53 | **2** | **30** | 1 | 79.9% |
| `GENE:AGT` | 4,784 | 53 | 13 | 28 | **2** | **14** | 1 | 91.6% |
| `GENE:LPA` | 3,482 | 40 | 6 | 27 | **1** | **8** | 0 | 72.9% |
| `GENE:INHBE` | 3,690 | 5 | 1 | 5 | **1** | **0** | 0 | 0.0% |
| `GENE:PCSK9` | 3,051 | 22 | 11 | 9 | **1** | **3** | 0 | 64.6% |
| `GENE:APP` | 2,366 | 7 | 3 | 4 | **2** | **2** | 1 | 91.9% |
| `GENE:MAPT` | 1,833 | 15 | 5 | 10 | **2** | **2** | 1 | 80.5% |
| `GENE:MARC1` | 871 | 5 | 2 | 4 | **1** | **0** | 0 | 49.3% |
| `GENE:CTNNB1` | 1,285 | 4 | 2 | 4 | **2** | **0** | 1 | 0.0% |
| `GENE:ANGPTL3` | 496 | 5 | 3 | 3 | **2** | **1** | 1 | 99.6% |
| `GENE:PLN` | 135 | 1 | 1 | 1 | **1** | **0** | 0 | 0.0% |
| `GENE:MSTN` | 4 | 1 | 1 | 1 | **1** | **0** | 0 | 0.0% |

## 2b. Real `PNPLA3` Effective-Resistance Variance $b^\top L^+ b$, Cut-Edge Leverage $h_e$, and Equal-Budget Redundant-Cycle MC (200 Reps)

- **Anchor constraint**: $\alpha[CN113166761A] = 0$ (base graph: $E=30, |I|=8, |J|=16, K=2, q=8$).
- **Minimal spanning bridge (`Span_Hub`, $q=8$ unchanged)**: `[('CN115176007A', '3_mg/kg')]` (cut-edge leverage $h_e = 1.0000$ identically; zero cycle residual across the cut).
- **Alternative peripheral spanning bridge (`Span_Periph`, $q=8$)**: `[('US20220117999A1', '4_mg/kg')]`.
- **Redundant +1 cycle (`CyclePlus1`, $q=9$)**: `[('CN115176007A', '3_mg/kg'), ('WO2022256395A1', '1_mg/kg')]`.
- **Redundant +2 cycles (`CyclePlus2`, $q=10$)**: `[('CN115176007A', '3_mg/kg'), ('WO2022256395A1', '1_mg/kg'), ('CN113166761A', '10_nM')]`.
- **Redundant +3 cycles (`CyclePlus3`, $q=11$)**: `[('CN115176007A', '3_mg/kg'), ('CN115176007A', '1_mg/kg'), ('WO2022256395A1', '3_mg/kg'), ('CN113166761A', '10_nM')]`.

### Structural Precision & Additive Regime ($\sigma_{\mathrm{int}} = 0.0$ pp)

| Design | Budget | $E$ | $K$ | $q$ ($\Delta q$) | Mean Anchor $b^\top L^+ b$ ($\text{pp}^2$) | Max Pair $b^\top L^+ b$ ($\text{pp}^2$) | Bridge Leverage $h_e$ | Bridge Cell Resid (pp) | OffMAE ± MCSE (pp) | P95 (pp) | CF_MAE ± MCSE (pp) |
|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| `Unbridged_q8_0obs` | 0 | 30 | 2 | 8 (+0) | inf | inf | NA | NA | **18.669 ± 0.173** | 22.67 | 16.523 ± 0.152 |
| `Span_Hub_q8_1c4b_12obs` | 12 | 31 | 1 | 8 (+0) | 4.5782 | 8.9647 | 1.0 | 0.0037 | **1.652 ± 0.066** | 3.41 | 1.673 ± 0.049 |
| `CyclePlus1_q9_2c2b_12obs` | 12 | 32 | 1 | 9 (+1) | 4.3641 | 8.3198 | 0.5373 | 1.7648 | **1.592 ± 0.064** | 3.54 | 1.633 ± 0.048 |
| `Span_Hub_q8_1c6b_18obs` | 18 | 31 | 1 | 8 (+0) | 3.5623 | 7.187 | 1.0 | 0.0025 | **1.586 ± 0.055** | 3.27 | 1.633 ± 0.040 |
| `Span_Periph_q8_1c6b_18obs` | 18 | 31 | 1 | 8 (+0) | 5.9354 | 11.9358 | 1.0 | 0.0025 | **1.905 ± 0.080** | 4.28 | 1.865 ± 0.058 |
| `CyclePlus1_q9_2c3b_18obs` | 18 | 32 | 1 | 9 (+1) | 3.3466 | 6.5381 | 0.554 | 1.3159 | **1.520 ± 0.052** | 2.99 | 1.594 ± 0.036 |
| `CyclePlus2_q10_3c2b_18obs` | 18 | 33 | 1 | 10 (+2) | 3.1743 | 6.5868 | 0.3785 | 2.0464 | **1.424 ± 0.047** | 2.80 | 1.518 ± 0.037 |
| `Span_Hub_q8_1c8b_24obs` | 24 | 31 | 1 | 8 (+0) | 3.0544 | 6.2981 | 1.0 | 0.0019 | **1.327 ± 0.047** | 2.67 | 1.426 ± 0.035 |
| `CyclePlus1_q9_2c4b_24obs` | 24 | 32 | 1 | 9 (+1) | 2.8371 | 5.6455 | 0.5695 | 1.068 | **1.272 ± 0.043** | 2.62 | 1.400 ± 0.033 |
| `CyclePlus3_q11_4c2b_24obs` | 24 | 34 | 1 | 11 (+3) | 2.6997 | 5.6469 | 0.2924 | 2.0055 | **1.275 ± 0.043** | 2.42 | 1.406 ± 0.029 |
| `CyclePlus3_q11_4c6b_72obs` | 72 | 34 | 1 | 11 (+3) | 1.6558 | 3.8429 | 0.3624 | 0.9856 | **1.046 ± 0.030** | 1.80 | 1.207 ± 0.020 |

### Equal-Budget Sensitivity Under Source × Dose Interaction Misspecification ($\sigma_{\mathrm{int}} \in \{0, 3, 6\}$ pp, Budget = 18 obs)

| Design | $q$ ($\Delta q$) | Bridge $h_e$ | $\sigma_{\mathrm{int}}=0$ OffMAE / Resid | $\sigma_{\mathrm{int}}=3$ pp OffMAE / Resid | $\sigma_{\mathrm{int}}=6$ pp OffMAE / Resid |
|---|---|---:|---|---|---|
| `Unbridged_q8_0obs` | 8 (+0) | NA | 18.669 ± 0.173 / NA | 19.053 ± 0.183 / NA | 20.052 ± 0.197 / NA |
| `Span_Hub_q8_1c6b_18obs` | 8 (+0) | 1.0 | 1.586 ± 0.055 / 0.0025 | 3.512 ± 0.115 / 0.0025 | 6.579 ± 0.224 / 0.0025 |
| `Span_Periph_q8_1c6b_18obs` | 8 (+0) | 1.0 | 1.905 ± 0.080 / 0.0025 | 4.112 ± 0.149 / 0.0025 | 7.694 ± 0.273 / 0.0024 |
| `CyclePlus1_q9_2c3b_18obs` | 9 (+1) | 0.554 | 1.520 ± 0.052 / 1.3159 | 3.052 ± 0.086 / 2.4679 | 5.579 ± 0.163 / 4.2481 |
| `CyclePlus2_q10_3c2b_18obs` | 10 (+2) | 0.3785 | 1.424 ± 0.047 / 2.0464 | 2.880 ± 0.086 / 3.0741 | 5.115 ± 0.138 / 4.9688 |
| `Span_Hub_q8_1c4b_12obs` | 8 (+0) | 1.0 | 1.652 ± 0.066 / 0.0037 | 3.505 ± 0.117 / 0.0037 | 6.378 ± 0.205 / 0.0037 |
| `CyclePlus1_q9_2c2b_12obs` | 9 (+1) | 0.5373 | 1.592 ± 0.064 / 1.7648 | 3.216 ± 0.107 / 2.2385 | 5.721 ± 0.181 / 3.7968 |
| `Span_Hub_q8_1c8b_24obs` | 8 (+0) | 1.0 | 1.327 ± 0.047 / 0.0019 | 3.362 ± 0.103 / 0.0019 | 6.207 ± 0.193 / 0.0019 |
| `CyclePlus1_q9_2c4b_24obs` | 9 (+1) | 0.5695 | 1.272 ± 0.043 / 1.068 | 2.990 ± 0.075 / 2.014 | 5.461 ± 0.135 / 3.548 |
| `CyclePlus3_q11_4c2b_24obs` | 11 (+3) | 0.2924 | 1.275 ± 0.043 / 2.0055 | 2.732 ± 0.062 / 3.0728 | 4.829 ± 0.110 / 5.0807 |

## 2c. Exact `S0 → S2` Common-Support Contamination Propagation Verification

- **Full-support reproduction**: `S0` ($n=43,078$) MedAE = **`300.39` pp** (MAE = `563.42` pp) $\to$ `S2` ($n=38,002$) MedAE = **`22.32` pp** (MAE = `23.58` pp).
- **Removed rows (`S0 \ S2`)**: `5,076` rows (`5,076` with `y < 0`, `0` with `y > 100`, `0` missing/non-numeric). Worst negative outlier: `-7,103,597.0%` (`011-04-04-03959-10n-24h--7103597.00`, `CN115176007A`).
- **Strictly common retained `S2` support ($n = 38,002$ valid `[0, 100]` rows evaluated identically under both fits)**:
  - Under raw `S0` fit: **MedAE = `298.42` pp**, MAE = `399.14` pp, P90 = `939.68` pp, P99 = `1533.09` pp.
  - Under clean `S2` fit: **MedAE = `22.32` pp**, MAE = `23.58` pp, P90 = `43.60` pp, P99 = `64.01` pp.
  - **Exact verification of ASTRA §2.3 bound**: **`18,934`** / `38,002` (`49.82%`) retained `S2` rows suffer $|y_i - \hat y_i^{(S0)}| > 300.39$ pp (confirming and exceeding the theoretical lower bound $\ge 16,463$!).

| Error Threshold ($|e| > \tau$) | Retained `S2` Rows Exceeding $\tau$ under `S0` Fit | % of `38,002` | Retained `S2` Rows Exceeding $\tau$ under `S2` Fit | % of `38,002` |
|---:|---:|---:|---:|---:|
| `> 25.00 pp` | **32,246** | **84.85%** | 16,708 | 43.97% |
| `> 50.00 pp` | **28,842** | **75.90%** | 1,871 | 4.92% |
| `> 100.00 pp` | **26,683** | **70.21%** | 1 | 0.00% |
| `> 200.00 pp` | **22,893** | **60.24%** | 0 | 0.00% |
| `> 300.39 pp` | **18,934** | **49.82%** | 0 | 0.00% |
| `> 500.00 pp` | **12,588** | **33.12%** | 0 | 0.00% |
| `> 1000.00 pp` | **3,235** | **8.51%** | 0 | 0.00% |

### Per-Fold `S0` Contamination Trace on Retained `S2` Rows

| Fold | Train Rows | Train `y_mean` (pp) | Train `y_min` (pp) | Retained `S2` Test Rows | `S0` MedAE on Retained `S2` (pp) | Retained Rows with $|e_{S0}| > 300.39$ pp |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 34,462 | 41.74 | -7395.00 | 7,561 | **19.07** | 0 |
| 1 | 34,462 | -165.06 | -7103597.00 | 7,339 | **451.31** | 4,800 |
| 2 | 34,462 | -165.88 | -7103597.00 | 7,841 | **410.73** | 4,827 |
| 3 | 34,463 | -163.87 | -7103597.00 | 7,661 | **458.01** | 4,992 |
| 4 | 34,463 | -165.59 | -7103597.00 | 7,600 | **352.98** | 4,315 |

*Runtime: `24.38 s` on pure CPU Python 3 stdlib.*
