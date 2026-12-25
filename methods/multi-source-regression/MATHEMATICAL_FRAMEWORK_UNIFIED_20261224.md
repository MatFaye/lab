# Unified Mathematical & Statistical Framework (`MatFaye/math@lab`)

> **Repository / Branch**: `MatFaye/math@lab` (`methods/multi-source-regression/`)  
> **Scope**: Single authoritative mathematical synthesis integrating `identifiability.tex`, Pre-Unblinding SAP (`8742d747`), GPT-6.3 Astra Round 1 (`1460f75`) & Round 2 (`22ef4f5c`) statistical audits, dual-codebase verification (`sap_evaluator` & `tabular-audit` at `6b338ce`), and empirical proofs (`3f05207`, `f699189`, `5c13834`).  
> **Domain Abstraction**: 100% domain-abstracted (sources, source-families, conditions, strata, $k$-gram clusters, discrete token annotations) for safe cross-model verification and direct LaTeX manuscript integration.

---

## 0. Master Notation Table

| Symbol | Definition |
|---|---|
| $I, J$ | Index sets of distinct sources ($|I|$) and experimental conditions ($|J|$) in a stratum |
| $G_{\mathrm{sc}} = (I \sqcup J, E)$ | Source $\times$ condition bipartite observation graph with $E$ observed cells and $K$ connected components |
| $q = E - |I| - |J| + K$ | Cycle-space dimension (first Betti number / cyclomatic number) of $G_{\mathrm{sc}}$ |
| $D \in \mathbb{R}^{N \times (|I|+|J|)}$ | Bipartite incidence/design matrix for additive source offsets $\alpha \in \mathbb{R}^{|I|}$ and condition effects $\beta \in \mathbb{R}^{|J|}$, with $\theta = (\alpha^\top, \beta^\top)^\top$ |
| $X \in \mathbb{R}^{N \times p}$ | Covariate/feature design matrix (e.g., sequence descriptors or embeddings) |
| $L = B^\top W B$ | Weighted graph Laplacian of $G_{\mathrm{sc}}$ ($B$: edge-vertex incidence matrix; $W = \operatorname{diag}(w_e)$ cell-count/precision weights; $L^+$: Moore–Penrose pseudoinverse) |
| $h_e = w_e b_e^\top (D^\top W D)^+ b_e$ | Hat-matrix leverage of cell/edge $e$ in the weighted additive source-condition regression |
| $G_{\mathrm{FC}}$ | Source-family $\times$ $k$-gram cluster bipartite graph used for anti-leakage CV splitting |
| $P_{\min}$ | Exact graph-theoretic lower bound on cross-fold row purges needed for zero family-and-cluster overlap |
| $G = 45$ | Number of source-families in the locked Benchmark A panel ($N = 31{,}138$ rows on Windows / $31{,}139$ on Linux; $C = 1{,}253$ 15-gram clusters) |
| $n_g, d_g$ | Row count and paired model-contrast MAE difference ($\mathrm{MAE}_{A,g} - \mathrm{MAE}_{B,g}$) for source-family $g \in \{1,\dots,G\}$ |
| $H$ | Fixed audited benchmark realization (frozen rows, families, fold assignments, and purges) |
| $U = (U_1, \dots, U_R)$ | Independent training-seed randomization draws ($R = 9$ prime seeds `101..139`) |
| $\Delta_{\mathrm{macro}}, \Delta_{\mathrm{row}}, \Delta_{\mathrm{cluster}}$ | Family-macro (equal-family), row-weighted (equal-row), and cluster-macro (equal-cluster) paired MAE contrasts |
| $\delta_0 = 0.50\text{ pp}$ | Pre-registered practical equivalence / material-difference margin (percentage points) |

---

## 1. Pillar I — Bipartite Identifiability, Feature Absorption & Cycle-Space Design

### 1.1 Pure Additive Bipartite Identifiability (`identifiability.tex`)
Consider the additive source $\times$ condition model on $G_{\mathrm{sc}} = (I \sqcup J, E)$:
$$y_{ijk} = \alpha_i + \beta_j + \varepsilon_{ijk}, \qquad (i, j) \in E, \quad \mathbb{E}[\varepsilon_{ijk}] = 0.$$
Let $D = [D_I \; D_J]$ be the indicator design matrix.

**Theorem 1 (Connectedness & Gauge Invariance).**
1. $\dim\ker(D) = K$, spanned by the $K$ component-wise shift vectors $v^{(c)} = (\mathbf{1}_{I_c}^\top, -\mathbf{1}_{J_c}^\top)^\top$ for each connected component $c \in \{1,\dots,K\}$.
2. Every pairwise source contrast $\alpha_i - \alpha_{i'}$ and condition contrast $\beta_j - \beta_{j'}$ is linearly estimable if and only if $K = 1$ (equivalently, $\operatorname{rank}(D) = |I| + |J| - 1$).
3. When $K \ge 2$, any cross-component contrast $\alpha_i - \alpha_{i'}$ with $i \in I_c, i' \in I_{c'}$ ($c \neq c'$) has non-zero projection onto $\ker(D)$ and is mathematically non-identifiable regardless of sample size $N \to \infty$.

### 1.2 Joint Feature-Absorption Condition (Astra Round 1)
When covariates $X \in \mathbb{R}^{N \times p}$ are jointly modeled,
$$y = D\theta + X\gamma + \varepsilon,$$
bipartite connectivity ($K=1$) is **necessary but not sufficient** for estimability of source/condition contrasts.

**Proposition 1 (Joint Identifiability Boundary).** A linear contrast $a^\top \theta$ is unbiasedly estimable under $y = D\theta + X\gamma + \varepsilon$ if and only if
$$(a^\top, \mathbf{0}_p^\top)^\top \perp \ker([D \; X]).$$
In particular, if a source indicator lies in $\operatorname{col}(X)$ (e.g., source-specific annotation protocol or constant-feature proxy), source offsets are absorbed into $X\gamma$ and become non-identifiable even when $G_{\mathrm{sc}}$ is connected.

*Empirical verification (`exp2`)*: Across 13 Benchmark A strata, `7/13` are disconnected under all-dosed observations; even when the pooled molar graph is connected ($E = 261, |I| = 59, |J| = 69, K = 1, q = 134$), **`6/13` individual strata remain disconnected ($K \ge 2$)** (e.g., `Stratum P`: $8 \times 16, E = 30, K = 2, q = 8$; `Stratum A`: $17 \times 43, K = 3, q = 19$).

### 1.3 Cycle Space, Effective Resistance & Minimal-Bridge Blindness
Let $L = B^\top W B$ be the cell-precision weighted Laplacian of $G_{\mathrm{sc}}$ (with $W = \operatorname{diag}(n_e / \sigma^2)$) and let $q = E - |I| - |J| + K$ be its cycle-space dimension.

**Theorem 2 (Effective-Resistance Variance & Cut-Edge Leverage).**
1. For any connected component ($K = 1$), the Gauss–Markov variance of an estimated contrast $b^\top \hat\theta$ (where $b = e_u - e_v$ for $u, v \in I \sqcup J$) equals the effective electrical resistance between $u$ and $v$:
   $$\operatorname{Var}(b^\top \hat\theta) = \sigma^2 \, b^\top L^+ b.$$
2. For any edge $e \in E$ with incidence vector $b_e$, its hat-matrix leverage is
   $$h_e = w_e \, b_e^\top (D^\top W D)^+ b_e \in (0, 1].$$
3. **Minimal-Bridge Blindness**: Any cut edge (bridge) $e^*$ whose removal increases $K$ by $1$ lies in **no cycle** of $G_{\mathrm{sc}}$, satisfies **$h_{e^*} \equiv 1$**, and therefore yields **identically zero exact WLS residual** ($r_{e^*} = (1 - h_{e^*}) y_{e^*} - \sum_{e' \neq e^*} H_{e^* e'} y_{e'} \equiv 0$). Adding $K - 1$ minimal spanning bridges restores rank ($K \to 1$) while leaving $q$ unchanged ($\Delta q = 0$), rendering the design completely blind to source $\times$ condition interaction misspecification $\eta_{ij} \sim \mathcal{N}(0, \sigma_{\mathrm{int}}^2)$.
4. **Redundant-Cycle Diagnostic Gain**: Splitting the same experimental budget into at least one redundant cycle ($\Delta q \ge 1$) strictly reduces bridge leverage ($h_e < 1$), decreases worst-case effective resistance $\max_{u,v} b_{uv}^\top L^+ b_{uv}$, and exposes interaction misspecification via non-zero cycle residuals (projection onto the $q$-dimensional cycle space $\ker(B^\top)$).

*Empirical verification (`exp2`, 200-rep MC at equal 18-observation budget on `Stratum P`)*:
- `Span_Hub` ($q = 8, \Delta q = 0$): $h_e = 1.0000$, max $b^\top L^+ b = 7.187$, residual $= 0.0025\text{ pp}$ (strictly due to tiny ridge regularization/solver tolerance vs. exact WLS $0$), OffMAE $= 1.59 / 3.51 / 6.58\text{ pp}$ at $\sigma_{\mathrm{int}} = 0 / 3 / 6\text{ pp}$.
- `CyclePlus1` ($q = 9, \Delta q = +1$, identical 18-obs budget): $h_e = 0.5540$, max $b^\top L^+ b = 6.538$ (**$-9.0\%$**), misspecified OffMAE drops **$-13.1\%$ / $-15.2\%$** ($3.05 / 5.58\text{ pp}$), and residual alarms trigger clearly ($2.47 / 4.25\text{ pp}$).
- `CyclePlus2` ($q = 10, \Delta q = +2$): $h_e = 0.3785$, mean anchor $b^\top L^+ b = 3.174$, OffMAE $= 1.42 / 2.88 / 5.12\text{ pp}$.

*References*: Bailey & Cameron (2011); Jochmans & Weidner (*Econometrica*, 2019).

---

## 2. Pillar II — Anti-Leakage Graph Partitioning & Controlled Audit Decomposition

### 2.1 Exact Purge Lower Bound on $G_{\mathrm{FC}}$
Given a $F$-fold partition of source-families $\{ \mathcal{F}_1, \dots, \mathcal{F}_F \}$ in Track 1, any $k$-gram cluster $c$ spanning multiple folds creates cross-fold near-duplicate leakage unless rows from non-test folds sharing cluster $c$ with the test fold $\mathcal{F}_f$ are purged from fold $f$'s development set.

**Proposition 2 (Exact Minimal Purge Identity).** For a fixed fold assignment $\pi: \mathcal{F} \to \{1,\dots,F\}$, the minimum number of development row–fold positions that must be purged to guarantee zero family overlap **and** zero $k$-gram cluster overlap across all $F$ folds is
$$P_{\min}(\pi) = \sum_{f=1}^{F} \sum_{c \in \mathcal{C}(\mathcal{F}_f)} \bigl| \{ i \notin \mathcal{F}_f : \mathrm{cluster}(i) = c \} \bigr|,$$
where $\mathcal{C}(\mathcal{F}_f)$ is the set of clusters appearing in test fold $f$. Any fold certificate satisfies $\mathrm{RealizedPurge} \ge P_{\min}(\pi)$, with excess $\mathrm{RealizedPurge} - P_{\min}(\pi) = 0$ certifying minimal necessary purging.

*Empirical verification (`stage5_split_certificates.json`)*:
- Track 1 (`s5_leave_family`, $G_{\mathrm{FC}}$ has $15$ connected components): `5/5 PASS`, $0$ row/family/cluster overlap, **$P_{\min} = 34{,}406 \equiv \mathrm{RealizedPurge} = 34{,}406$ (Excess $= 0$, $27.62\%$ of nominal development row–fold support)**.
- Track 2 (`s5_within_family_target`): $0$ overlap, $0$ purge, with **3 single-cluster families (`FAM_08` fold 1, `FAM_19` fold 2, `FAM_10` fold 4)** having $\deg_{G_{\mathrm{FC}}}(g) = 1 < 2$ and therefore $0$ within-family fitting rows.

### 2.2 Effective Cluster Size ($C_{\mathrm{eff}}$)
For cluster sizes $\{m_1, \dots, m_C\}$ with $\sum_{c=1}^C m_c = N$, the Kish-type effective cluster count is
$$C_{\mathrm{eff}} = \frac{\left(\sum_{c=1}^C m_c\right)^2}{\sum_{c=1}^C m_c^2} \in [1, C],$$
quantifying effective independent sequence/item diversity relative to nominal row count $N$.

### 2.3 Controlled Common-Support Audit Intervention Decomposition (`exp1`)
On a **fixed common test set** $I$, compare a model contrast $\Delta = \mathrm{Loss}(M_A; I) - \mathrm{Loss}(M_B; I)$ across three training regimes:
1. `Original` ($\Delta_{\mathrm{orig}}$): unpurged training set $\mathcal{T}_{\mathrm{orig}}$.
2. `Purged` ($\Delta_{\mathrm{purged}}$): leakage-purged training set $\mathcal{T}_{\mathrm{purged}} \subset \mathcal{T}_{\mathrm{orig}}$ removing $m$ overlapping rows.
3. `Matched` ($\bar\Delta_{\mathrm{matched}}$): $S$-seed random removal of $m$ **non-overlapping** rows from $\mathcal{T}_{\mathrm{orig}}$, matching $|\mathcal{T}_{\mathrm{matched}}| = |\mathcal{T}_{\mathrm{purged}}|$ exactly.

**Identity 1 (Exact Two-Component Audit Shift Decomposition).**
$$\mathcal{B}_{\mathrm{purge}} \equiv \Delta_{\mathrm{purged}} - \Delta_{\mathrm{orig}} = \underbrace{(\Delta_{\mathrm{purged}} - \bar\Delta_{\mathrm{matched}})}_{\mathcal{B}_{\mathrm{matched}}} + \underbrace{(\bar\Delta_{\mathrm{matched}} - \Delta_{\mathrm{orig}})}_{\mathcal{B}_{\mathrm{size}}}.$$
- $\mathcal{B}_{\mathrm{size}}$ isolates pure training-set size shrinkage (non-overlapping removal of $m$ rows).
- $\mathcal{B}_{\mathrm{matched}}$ measures the **incremental effect of overlap-targeted removal relative to equal-size non-overlapping removal** (strict Astra Round 2 wording; do not label as "pure anti-leakage effect", as non-overlap cluster structure may co-vary; cite DataSAIL, *Nat. Comm.* 2025).

*Empirical verification (`exp1`, 20 seeds, `B2 − B1` Ridge)*:
- Family-Macro MAE: $-1.8254 \to -1.5540 \pm 0.1638 \to -1.0763$ ($\mathcal{B}_{\mathrm{purge}} = +0.7491$, $\mathcal{B}_{\mathrm{matched}} = +0.4777 \pm 0.1638$, $63.8\%$).
- Row-Weighted MAE: **outright sign reversal** $-0.1362$ (`Original`) / $-0.1065 \pm 0.0657$ (`Matched`) $\to$ **`+0.3994`** (`Purged`); $\mathcal{B}_{\mathrm{matched}} = +0.5060 \pm 0.0657$ ($94.5\%$).
- MedAE: $\mathcal{B}_{\mathrm{purge}} = +0.9994$, $\mathcal{B}_{\mathrm{matched}} = +0.9409 \pm 0.0858$ ($94.1\%$).

---

## 3. Pillar III — Confirmatory Inference, Estimand Algebra & Single-Family Leverage

### 3.1 Conditional Confirmatory Estimand & Simultaneous Decision Rule (Locked SAP `8742d747`)
For primary contrast $j \in \{1, 2\}$ (`M1 − B4` and `M1 − M3`) on Track 1, let $D_{j,r}$ be the paired family-macro MAE difference on seed $r \in \{1,\dots,R\}$ ($R = 9$ independent prime seeds `101..139`), conditional on the frozen benchmark realization $H$.

The confirmatory target estimand is the **conditional expected seed-level contrast**:
$$d_j(H) = \mathbb{E}_U\bigl[D_j \mid H\bigr].$$
With sample mean $\bar D_j = \frac{1}{R}\sum_{r=1}^R D_{j,r}$ and paired-run SD $s_j = \sqrt{\frac{1}{R-1}\sum_{r=1}^R (D_{j,r} - \bar D_j)^2}$, the Bonferroni-adjusted simultaneous 95% confidence interval ($\alpha_{\mathrm{adj}} = 0.05/2 = 0.025$, two-sided quantile $t_{8, 0.9875} = 2.7515236$) is:
$$\mathrm{CI}_{95,\mathrm{sim}}(d_j(H)) = \left[ \bar D_j - t_{8,0.9875}\frac{s_j}{\sqrt{9}},\; \bar D_j + t_{8,0.9875}\frac{s_j}{\sqrt{9}} \right] = [L_j, U_j].$$

**Strict Decision Boundaries ($\delta_0 = 0.50\text{ pp}$)**:
- `MATERIAL_SUPERIORITY`: $U_j < -\delta_0$
- `PRACTICAL_EQUIVALENCE`: $[L_j, U_j] \subset (-\delta_0, +\delta_0)$
- `MATERIAL_INFERIORITY`: $L_j > +\delta_0$
- `INCONCLUSIVE`: otherwise.

*Verified locked Track 1 confirmatory results (dual-codebase exact match)*:
- `M1 − B4`: $\bar D_1 = +1.1357$, $s_1 = 0.5963$, $\mathrm{CI} = [+0.5888, +1.6826]$ ($L_1 - 0.50 = +0.0888 > 0$) $\implies$ **`MATERIAL_INFERIORITY`**.
- `M1 − M3`: $\bar D_2 = +1.0820$, $s_2 = 0.5443$, $\mathrm{CI} = [+0.5828, +1.5811]$ ($L_2 - 0.50 = +0.0828 > 0$) $\implies$ **`MATERIAL_INFERIORITY`**.
- Joint Verdict: **`JOINT` (`MATERIAL_INFERIORITY`)** under the locked conditional estimand.

### 3.2 Exact Covariance Identity Linking Weighting Estimands (Astra Round 1)
Let $n_g > 0$ be the row count of family $g \in \{1,\dots,G\}$, $\bar n = \frac{1}{G}\sum_{g=1}^G n_g = N/G$, and $d_g$ be the family-$g$ paired MAE contrast. Define:
$$\Delta_{\mathrm{macro}} = \frac{1}{G}\sum_{g=1}^{G} d_g, \qquad \Delta_{\mathrm{row}} = \frac{\sum_{g=1}^{G} n_g d_g}{\sum_{g=1}^{G} n_g}.$$

**Lemma 1 (Exact Row-vs-Macro Covariance Identity).**
$$\Delta_{\mathrm{row}} - \Delta_{\mathrm{macro}} = \frac{1}{\bar n}\left(\frac{1}{G}\sum_{g=1}^G n_g d_g - \bar n \Delta_{\mathrm{macro}}\right) = \frac{\operatorname{Cov}_G(n_g, d_g)}{\bar n},$$
where $\operatorname{Cov}_G(n_g, d_g) = \frac{1}{G}\sum_{g=1}^G (n_g - \bar n)(d_g - \Delta_{\mathrm{macro}})$ is the population covariance across the $G$ families.

*Corollary (Sign Reversal Condition)*: $\Delta_{\mathrm{row}}$ and $\Delta_{\mathrm{macro}}$ have **opposite signs** whenever $\operatorname{Cov}_G(n_g, d_g) / \bar n$ opposes and exceeds $|\Delta_{\mathrm{macro}}|$—a direct manifestation of informative cluster/source size (Kahan et al., 2023).

*Empirical verification (`f699189`, verified to `0.0000` error across all 6 contrasts)*:
- Deterministic `B2 − B1` (zero seed noise): $\Delta_{\mathrm{macro}} = -1.6803\text{ pp}$ vs. $\Delta_{\mathrm{row}} = +0.4289\text{ pp}$ ($\operatorname{Cov}_G/\bar n = +2.1092\text{ pp}$).
- Track 1 `M1 − B4` across weighting & loss targets:
  - Equal-Family MAE: `+1.136 pp` (`[+0.589, +1.683]`, confirmatory `MATERIAL_INFERIORITY`)
  - Equal-Row MAE: `+0.155 pp` (`[-0.533, +0.843]`, inconclusive)
  - Equal-Cluster MAE ($1{,}253$ clusters): **`-0.508 pp`** (`[-0.901, -0.115]`, descriptive advantage for `M1`; excludes $0$ but crosses $-0.50\text{ pp}$, so does **not** establish material superiority)
  - Row MedAE (separate loss functional, not a weighting scheme): `-0.207 pp`.

### 3.3 Exact Leave-One-Family-Out (LOFO) Inversion & Weight-Ratio Leverage (Astra Round 2)
Let $\Delta_{-g} = \frac{1}{G-1}\sum_{h \neq g} d_h$ denote the family-macro contrast after deleting family $g$.

**Lemma 2 (Exact LOFO Inversion & Weight Amplification).**
1. The exact within-family contrast $d_g$ is uniquely recovered from $(\Delta_{\mathrm{macro}}, \Delta_{-g})$ via
   $$d_g = G\,\Delta_{\mathrm{macro}} - (G - 1)\,\Delta_{-g}.$$
2. Relative to equal-row weighting ($w_g^{\mathrm{row}} = n_g / N$), equal-family weighting ($w_g^{\mathrm{macro}} = 1/G$) amplifies family $g$'s weight by the factor
   $$\Lambda_g = \frac{w_g^{\mathrm{macro}}}{w_g^{\mathrm{row}}} = \frac{N}{G\,n_g} = \frac{\bar n}{n_g}.$$

*Empirical verification (`FAM_10`, $n_{10} = 1$, $N = 31{,}138$, $G = 45$)*:
- Weight amplification: $\Lambda_{10} = 31{,}138 / 45 = \mathbf{691.96 \approx 692\times}$ its row-proportional weight ($2.22\%$ of macro weight from $0.0032\%$ of rows).
- Exact implied within-family contrasts:
  - `M1 − B4`: $d_{10} = 45(1.1357) - 44(0.357) = \mathbf{+35.40\text{ pp}}$ (deleting `FAM_10` reduces $\Delta$ by **$68.6\%$**, from $+1.136$ to $+0.357$, `INCONCLUSIVE`).
  - `M1 − M3`: $d_{10} = 45(1.0820) - 44(0.501) = \mathbf{+26.65\text{ pp}}$ (deleting `FAM_10` reduces $\Delta$ by **$53.7\%$**, from $+1.082$ to $+0.501$, `INCONCLUSIVE`).
- **Editorial ruling**: Retain `FAM_10` in the locked confirmatory analysis (LOFO tests population stability, not validity of the conditional estimand), disclose its leverage prominently, and publish the **complete 45-family LOFO distribution**.

### 3.4 Analytical Explanation of Family-Bootstrap Divergence (Astra Round 2)
Under the nonparametric family bootstrap (drawing $G = 45$ families with replacement), the multiplicity $K_g$ of any single family $g$ follows
$$K_g \sim \operatorname{Binomial}\!\left(G, \frac{1}{G}\right).$$

**Proposition 3 (Conditional Expectation under Single-Family Multiplicity).**
Conditioning on $K_{10} = k \in \{0, 1, \dots, G\}$, the remaining $G - k$ draws are i.i.d. uniform over $\{1,\dots,G\} \setminus \{10\}$, whose mean is $\Delta_{-10}$. Therefore, the exact conditional expectation of the family-bootstrap contrast $\Delta^*$ is linear in $k$:
$$\mathbb{E}_*\!\left[\Delta^* \mid K_{10} = k\right] = \frac{G - k}{G}\,\Delta_{-10} + \frac{k}{G}\,d_{10} = \Delta_{-10} + \frac{d_{10} - \Delta_{-10}}{G}\,k.$$

*Empirical verification (`M1 − B4`, $G = 45$)*:
- Multiplicity probabilities:
  - $\Pr(K_{10} = 0) = (44/45)^{45} = \mathbf{36.38\%}$ $\implies \mathbb{E}_*[\Delta^* \mid K_{10}=0] = \mathbf{+0.357\text{ pp}}$
  - $\Pr(K_{10} = 1) = (44/45)^{44} = \mathbf{37.20\%}$ $\implies \mathbb{E}_*[\Delta^* \mid K_{10}=1] = \mathbf{+1.136\text{ pp}}$
  - $\Pr(K_{10} \ge 2) = \mathbf{26.42\%}$ $\implies \mathbb{E}_*[\Delta^* \mid K_{10}=2] = \mathbf{+1.915\text{ pp}}$
- Exact slope: $(35.3985 - 0.357)/45 = \mathbf{+0.779\text{ pp}}$ per occurrence, giving $\mathbb{E}_*[\Delta^* \mid K_{10}=k] = 0.357 + 0.779k$.

### 3.5 Non-Additivity of Crossed-Bootstrap CI Widths (Owen 2007 Guardrail)
Confidence-interval widths are **not** an additive variance decomposition (they depend on quantiles and family-by-seed interaction; see Owen, 2007, *The pigeonhole bootstrap*).

- **Rejected claim**: *"Over 95% of crossed-bootstrap width comes from family heterogeneity."*
- **Verified exact width comparison (`M1 − B4`, 20,000 draws)**:
  - Confirmatory $t_8$: `[+0.589, +1.683]` (width `1.094 pp`)
  - Seed-only bootstrap: `[+0.750, +1.481]` (width **`0.731 pp`**)
  - Family-only bootstrap: `[-0.322, +3.147]` (width **`3.469 pp`** — **$4.75\times$** Seed-only and **$93.5\%$** of Crossed width)
  - Crossed (pigeonhole) bootstrap: `[-0.433, +3.277]` (width **`3.710 pp`**)

---

## 4. Pillar IV — External Zero-Shot Transfer & Exact L1 Affine Recalibration (`sap_evaluator`)

When transferring frozen Track 1 weights from Benchmark A to an external unannotated panel (Benchmark B, $N_B = 4{,}098$ rows), raw MAE conflates rank generalization with baseline/scale shift.

1. **Primary scale-free transfer metrics**: Pooled and within-stratum Spearman $\rho$, Kendall $\tau_b$, and top-$k$ precision/recall.
2. **Exact L1 Affine Recalibration** (implemented with rational-verified exact solver in `sap_evaluator`, `6b338ce`):
   $$\min_{a, b \in \mathbb{R}} \frac{1}{N_B} \sum_{i=1}^{N_B} \bigl| y_i - (a \hat y_i + b) \bigr|,$$
   reported strictly **separately** from frozen zero-shot raw MAE and evaluated under out-of-fold / cross-stratum refitting (never in-sample only) alongside strict $k$-gram-disjoint subsets to exclude shared-sequence leakage.

---

## 5. Finalized Statistical Claim Guardrails (Astra Round 1 + Round 2)

1. **Never reopen the locked SAP (`8742d747`)**: Keep the two primary comparators (`M1−B4`, `M1−M3`), $\pm 0.50\text{ pp}$ margin, and Track 1 conditional $t_8$ decision rule intact.
2. **Retain `FAM_10` + publish full 45-family LOFO**: Disclose `FAM_10` ($n=1$, $692\times$ weight, $d_{10} = +35.40 / +26.65\text{ pp}$) prominently without excluding it retrospectively.
3. **No additive variance claims from CI widths**: Report exact width ratios ($4.75\times$ seed-only; $93.5\%$ of crossed) and cite Owen (2007).
4. **Cluster-macro is descriptive, not material superiority**: `[-0.901, -0.115]` excludes $0$ but crosses $-0.50\text{ pp}$; separate MedAE (loss functional) from MAE weighting schemes; cite Kahan et al. (2023).
5. **Track 2 strict population stratification**: Report full 45-family, supported-family (excluding `FAM_08`, `FAM_19`, `FAM_10`), and common-support cross-track panels separately; avoid uppercase `MATERIAL_SUPERIORITY` in manuscript prose for Track 2.
6. **Experiment 1 exact phrasing**: Describe $\mathcal{B}_{\mathrm{matched}}$ as the *incremental effect of overlap-targeted removal relative to equal-size non-overlapping removal* (cite DataSAIL, *Nat. Comm.* 2025).
7. **Roster reconciliation**: Explicitly reconcile the Windows `31,138` vs. Linux `31,139` 1-row embedded-newline discrepancy (physical line vs. analytical row, family/cluster/fold membership) in Supplementary Note S1.
8. **Zero overstatement on 8 prohibited claims**: Follow the exact replacement table in `astra-6.3/POST_UNBLINDING_STATISTICAL_REVIEW_20261224.md` §3 and the approved 150-word Results paragraph in `astra-6.3/astra-postunblinding-review.pdf` (`22ef4f5c`).
