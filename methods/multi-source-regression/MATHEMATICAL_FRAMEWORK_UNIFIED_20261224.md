# Unified Mathematical & Statistical Framework (`MatFaye/lab`)

> **Public Repository**: `https://github.com/MatFaye/lab` (`methods/multi-source-regression/`, Zenodo `doi:10.5281/zenodo.25621489`)  
> **Scope**: Domain-abstracted mathematical and statistical synthesis covering bipartite identifiability, joint covariate absorption, cycle-space design, exact cross-fold purge bounds, confirmatory inference, estimand covariance algebra, LOFO leverage, and external transfer recalibration.

---

## 0. Master Notation Table

| Symbol | Definition |
|---|---|
| $I, J$ | Index sets of distinct sources ($|I|$) and experimental conditions ($|J|$) in a stratum |
| $G_{\mathrm{sc}} = (I \sqcup J, E)$ | Source $\times$ condition bipartite observation graph with $E$ observed cells and $K$ connected components |
| $q = E - |I| - |J| + K$ | Cycle-space dimension (first Betti number / cyclomatic number) of $G_{\mathrm{sc}}$ |
| $D \in \mathbb{R}^{N \times (|I|+|J|)}$ | Unsigned observation-level design matrix for additive source offsets $\alpha \in \mathbb{R}^{|I|}$ and condition effects $\beta \in \mathbb{R}^{|J|}$, with $\theta = (\alpha^\top, \beta^\top)^\top$ |
| $B \in \mathbb{R}^{E \times (|I|+|J|)}$ | Signed cell-incidence matrix (row $b_e^\top = e_i^\top - e_j^\top$ for cell $e=(i,j)$), matching $D\theta$ on cell means via $\phi = (\alpha^\top, -\beta^\top)^\top$ |
| $X \in \mathbb{R}^{N \times p}$ | Covariate/feature design matrix (e.g., sequence descriptors or embeddings) |
| $L = B^\top W B$ | Cell-count weighted graph Laplacian of $G_{\mathrm{sc}}$ ($W = \operatorname{diag}(n_e)$ under homoscedastic error variance $\sigma^2$; $L^+$: Moore–Penrose pseudoinverse) |
| $h_e = w_e b_e^\top L^+ b_e$ | Cell-level hat-matrix leverage of cell/edge $e$ in the weighted additive source-condition regression |
| $G_{\mathrm{FC}}$ | Source-family $\times$ $k$-gram cluster bipartite graph used for anti-leakage CV splitting |
| $P_{\min}$ | Exact graph-theoretic lower bound on cross-fold row purges needed for zero family-and-cluster overlap |
| $G = 45$ | Number of source-families in the locked Benchmark A panel ($N = 31{,}138$ rows on Windows / $31{,}139$ on Linux; $C = 1{,}253$ 15-gram clusters) |
| $n_g, d_g$ | Row count and paired model-contrast MAE difference ($\mathrm{MAE}_{A,g} - \mathrm{MAE}_{B,g}$) for source-family $g \in \{1,\dots,G\}$ |
| $H$ | Fixed audited benchmark realization (frozen rows, families, fold assignments, and purges) |
| $U = (U_1, \dots, U_R)$ | Independent training-seed randomization draws ($R = 9$ prime seeds `101..139`) |
| $\Delta_{\mathrm{macro}}, \Delta_{\mathrm{row}}, \Delta_{\mathrm{cluster}}$ | Family-macro (equal-family), row-weighted (equal-row), and cluster-macro (equal-cluster) paired MAE contrasts |
| $\delta_0 = 0.50\text{ pp}$ | Pre-specified practical equivalence / material-difference margin (percentage points) |

---

## 1. Pillar I — Bipartite Identifiability, Feature Absorption & Cycle-Space Design

### 1.1 Pure Additive Bipartite Identifiability
Consider the additive source $\times$ condition model on $G_{\mathrm{sc}} = (I \sqcup J, E)$:
$$y_{ijk} = \alpha_i + \beta_j + \varepsilon_{ijk}, \qquad (i, j) \in E, \quad \mathbb{E}[\varepsilon_{ijk}] = 0.$$
Let $D = [D_I \; D_J]$ be the indicator design matrix.

**Theorem 1 (Connectedness & Gauge Invariance).**
1. $\dim\ker(D) = K$, spanned by the $K$ component-wise shift vectors $v^{(c)} = (\mathbf{1}_{I_c}^\top, -\mathbf{1}_{J_c}^\top)^\top$ for each connected component $c \in \{1,\dots,K\}$.
2. Every pairwise source contrast $\alpha_i - \alpha_{i'}$ and condition contrast $\beta_j - \beta_{j'}$ is linearly estimable if and only if $K = 1$ (equivalently, $\operatorname{rank}(D) = |I| + |J| - 1$).
3. When $K \ge 2$, any cross-component contrast $\alpha_i - \alpha_{i'}$ with $i \in I_c, i' \in I_{c'}$ ($c \neq c'$) has non-zero projection onto $\ker(D)$ and is mathematically non-identifiable regardless of sample size $N \to \infty$.

### 1.2 Joint Feature-Absorption Condition
When covariates $X \in \mathbb{R}^{N \times p}$ are jointly modeled,
$$y = D\theta + X\gamma + \varepsilon,$$
bipartite connectivity ($K=1$) is **necessary but not sufficient** for estimability of source/condition contrasts.

**Proposition 1 (Joint Identifiability Boundary).** A linear contrast $a^\top \theta$ is unbiasedly estimable under $y = D\theta + X\gamma + \varepsilon$ if and only if
$$(a^\top, \mathbf{0}_p^\top)^\top \perp \ker([D \; X]).$$
In particular, if a source indicator lies in $\operatorname{col}(X)$, source offsets are absorbed into $X\gamma$ and become non-identifiable even when $G_{\mathrm{sc}}$ is connected.

### 1.3 Cycle Space, Effective Resistance & Minimal-Bridge Blindness
Let $B$ be the signed cell-incidence matrix of $G_{\mathrm{sc}}$ (row $b_e^\top = e_i^\top - e_j^\top$ for cell $e=(i,j)$, matching $D\theta$ on cell means via $\phi = (\alpha^\top, -\beta^\top)^\top$), let $L = B^\top W B$ be the cell-count weighted Laplacian ($W = \operatorname{diag}(n_e)$ under homoscedastic error variance $\sigma^2$), and let $q = E - |I| - |J| + K$ be the cycle-space dimension.

**Theorem 2 (Effective-Resistance Variance & Cut-Edge Leverage).**
1. For any connected component ($K = 1$), the Gauss–Markov variance of an estimated contrast $b^\top \hat\phi$ (where $b = e_u - e_v$ for $u, v \in I \sqcup J$) equals $\sigma^2$ times the effective electrical resistance between $u$ and $v$:
   $$\operatorname{Var}(b^\top \hat\phi) = \sigma^2 \, b^\top L^+ b.$$
2. For any cell/edge $e \in E$ with signed incidence vector $b_e$, its cell-level hat-matrix leverage is
   $$h_e = w_e \, b_e^\top L^+ b_e \in (0, 1].$$
3. **Minimal-Bridge Blindness**: Any cut edge (bridge) $e^*$ whose removal increases $K$ by $1$ lies in **no cycle** of $G_{\mathrm{sc}}$, satisfies **$h_{e^*} \equiv 1$**, and therefore yields **identically zero exact WLS residual**. Adding $K - 1$ minimal spanning bridges restores rank ($K \to 1$) while leaving $q$ unchanged ($\Delta q = 0$), rendering the design completely blind to source $\times$ condition interaction misspecification $\eta_{ij} \sim \mathcal{N}(0, \sigma_{\mathrm{int}}^2)$.
4. **Redundant-Cycle Diagnostic Gain**: Reallocating the same experimental budget so that the bridging cells lie in at least one redundant cycle ($\Delta q \ge 1$) forces $h_e < 1$ on those bridging edges and yields a non-zero cycle-space residual projection whenever the interaction vector has a non-zero projection onto that cycle space. (Reduction in maximum effective resistance is an empirical property of the topology rather than a universal monotone guarantee.)

*Empirical verification (`exp2`, 200-rep MC at equal 18-observation budget on `PNPLA3`)*:
- `Span_Hub` ($q = 8, \Delta q = 0$): $h_e = 1.0000$, max $R_{\mathrm{eff}} = 7.187$, residual $= 0.0025\text{ pp}$ (solver ridge tolerance vs. exact WLS $0$), OffMAE $= 1.59 / 3.51 / 6.58\text{ pp}$ at $\sigma_{\mathrm{int}} = 0 / 3 / 6\text{ pp}$.
- `CyclePlus1` ($q = 9, \Delta q = +1$, identical 18-obs budget): $h_e = 0.5540$, max $R_{\mathrm{eff}} = 6.538$ ($-9.0\%$), misspecified OffMAE drops $-13.1\%$ / $-15.2\%$ ($3.05 / 5.58\text{ pp}$), and residual alarms trigger clearly ($2.47 / 4.25\text{ pp}$).
- `CyclePlus2` ($q = 10, \Delta q = +2$): $h_e = 0.3785$, max $R_{\mathrm{eff}} = 6.587$ (non-monotone vs. `CyclePlus1`), mean $R_{\mathrm{eff}} = 3.174$, OffMAE $= 1.42 / 2.88 / 5.12\text{ pp}$.

*References*: Bailey & Cameron (2011); Jochmans & Weidner (*Econometrica*, 2019, `doi:10.3982/ECTA14605`).

---

## 2. Pillar II — Anti-Leakage Graph Partitioning & Controlled Audit Decomposition

### 2.1 Exact Purge Lower Bound on $G_{\mathrm{FC}}$
For a fixed $F$-fold family partition $\pi: \mathcal{F} \to \{1,\dots,F\}$ in Track 1, enforcing zero family overlap **and** zero $k$-gram cluster overlap requires purging at least
$$P_{\min}(\pi) = \sum_{f=1}^{F} \sum_{c \in \mathcal{C}(\mathcal{F}_f)} \bigl| \{ i \notin \mathcal{F}_f : \mathrm{cluster}(i) = c \} \bigr|$$
development row–fold positions, with $\mathrm{RealizedPurge} - P_{\min}(\pi) = 0$ certifying minimal necessary purging ($34{,}406 \equiv 34{,}406$ on the 31,138-row Windows roster; $34{,}371$ on the 31,139-row Linux roster).

### 2.2 Controlled Common-Support Audit Intervention Decomposition (`exp1`)
$$\mathcal{B}_{\mathrm{purge}} \equiv \Delta_{\mathrm{purged}} - \Delta_{\mathrm{orig}} = \underbrace{(\Delta_{\mathrm{purged}} - \bar\Delta_{\mathrm{matched}})}_{\mathcal{B}_{\mathrm{matched}}} + \underbrace{(\bar\Delta_{\mathrm{matched}} - \Delta_{\mathrm{orig}})}_{\mathcal{B}_{\mathrm{size}}}.$$
$\mathcal{B}_{\mathrm{matched}}$ is interpreted strictly as the *incremental effect of overlap-targeted removal relative to equal-size non-overlapping removal* (DataSAIL, *Nat. Comm.* 2025).

---

## 3. Pillar III — Confirmatory Inference, Estimand Algebra & Single-Family Leverage

### 3.1 Conditional Confirmatory Estimand & Simultaneous Decision Rule
For primary contrasts $j \in \{1, 2\}$ (`M1 − B4` and `M1 − M3`) on Track 1 ($R = 9$ paired prime seeds), two-sided 97.5% marginal intervals using $t_{8, 0.9875} = 2.7515236$ provide Bonferroni simultaneous 95% coverage for $d_j(H) = \mathbb{E}_U[D_j \mid H]$ against $\delta_0 = 0.50\text{ pp}$:
- `M1 − B4`: $+1.1357\text{ pp}$, sim. 95% CI $[+0.5888, +1.6826]$ $\implies$ `MATERIAL_INFERIORITY` (conditional on the executed 31,138-row roster).
- `M1 − M3`: $+1.0820\text{ pp}$, sim. 95% CI $[+0.5828, +1.5811]$ $\implies$ `MATERIAL_INFERIORITY`.

### 3.2 Exact Covariance Identity Linking Weighting Estimands
$$\Delta_{\mathrm{row}} - \Delta_{\mathrm{macro}} = \frac{\operatorname{Cov}_G(n_g, d_g)}{\bar n}.$$

### 3.3 Exact Leave-One-Family-Out (LOFO) Inversion & Weight Amplification
$$d_g = G\,\Delta_{\mathrm{macro}} - (G - 1)\,\Delta_{-g}, \qquad \Lambda_g = \frac{w_g^{\mathrm{macro}}}{w_g^{\mathrm{row}}} = \frac{\bar n}{n_g}.$$
For `FAM_10` ($n_{10} = 1$, $\Lambda_{10} = 692\times$): $d_{10} = +35.41\text{ pp}$ (`M1 − B4`) and $+26.64\text{ pp}$ (`M1 − M3`).

### 3.4 Binomial Family-Bootstrap Multiplicity Law & Owen Guardrail
Under $K_{10} \sim \operatorname{Binomial}(45, 1/45)$, $\mathbb{E}_*[\Delta^* \mid K_{10} = k] = \Delta_{-10} + \frac{d_{10} - \Delta_{-10}}{45}\,k = 0.357 + 0.779k$ ($\Pr(K_{10}=0)=36.38\%$, $\Pr(K_{10}=1)=37.20\%$, $\Pr(K_{10}\ge 2)=26.42\%$ with $\mathbb{E}_*[\Delta^* \mid K_{10}=2] = +1.915\text{ pp}$ and $\mathbb{E}_*[\Delta^* \mid K_{10}\ge 2] = +2.208\text{ pp}$). Per Owen (2007), crossed-bootstrap CI width ratios (`M1 − B4`: `0.731` seed-only / `3.469` family-only [$4.74\times$] / `3.709` crossed) are width ratios, not additive variance decompositions.

---

## 4. Pillar IV — External Zero-Shot Transfer & Exact L1 Affine Recalibration (`sap_evaluator`)
Scale-free zero-shot metrics (within-stratum pairwise concordance $A_h$, Kendall's $\tau_b$) are reported strictly separately from 15-mer cluster-blocked 5-fold cross-fitted L1 affine recalibration (`sap_evaluator.transfer.fit_l1_affine`), yielding $G_{\mathrm{cal}} = \mathrm{MAE}_{\mathrm{raw}} - \mathrm{MAE}_{\mathrm{affine}}$ and $G_{\mathrm{pred}} = \mathrm{MAE}_{\mathrm{median}} - \mathrm{MAE}_{\mathrm{affine}}$.
