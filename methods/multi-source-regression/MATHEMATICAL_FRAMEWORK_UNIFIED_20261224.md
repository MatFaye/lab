# Unified Mathematical & Statistical Framework (`MatFaye/lab`)

> **Public Repository**: `https://github.com/MatFaye/lab` (`methods/multi-source-regression/`, Zenodo `doi:10.5281/zenodo.25621489`)  
> **Scope**: Domain-abstracted mathematical and statistical synthesis covering bipartite identifiability, joint covariate absorption, cycle-space design, exact cross-fold purge bounds, confirmatory inference, estimand covariance algebra, LOFO leverage, external transfer recalibration, and (v1.2.0, §5) minimum anchor budgets, the exact weighted cycle-space $F$-test, and leverage-bounded empirical-Bayes weighting.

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

**Joint Feature-Absorption Boundary (named identity; demoted from Proposition 1 in `main.tex`).** A linear contrast $a^\top \theta$ is unbiasedly estimable under $y = D\theta + X\gamma + \varepsilon$ if and only if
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

---

## 5. v1.2.0+ Additions (mirror `manuscript/main.tex` Theorems 3–4, Corollary 1, Proposition 1)
Notation as in §0 and §1.3, with $V = |I| + |J|$ and the global gauge direction $v = (\mathbf{1}_I^\top, -\mathbf{1}_J^\top)^\top \in \ker(D)$. Because $(Bz)_e = z_i - z_j$ vanishes on every cell exactly when $z$ is constant on each component, $\dim\ker(B) = K$ (and $\dim\ker(D) = K$ by Theorem 1). By contrast, $\ker(B^\top)$ is the cycle space, of dimension $q$. Complete proofs: Supplementary Notes S2.8–S2.10.

### 5.1 Minimum Anchor Budget (Pillar I)
**Theorem 3 (Minimum Anchor Budget for Full Identifiability).** Let $G_{\mathrm{sc}}$ have $K \ge 1$ components, each with at least one observed cell, and add $m \ge 0$ anchor cells between existing sources and conditions.
1. The augmented graph has $\dim\ker(B') = K' \ge \max(1, K - m)$ components, so the estimable functionals $\operatorname{row}(D')$ keep codimension $K' - 1 \ge \max(0, K - 1 - m)$ inside the gauge-invariant space $v^\perp$.
2. Every pairwise source and condition contrast is estimable iff $K' = 1$, i.e. iff $\dim\ker(B)$ is reduced from $K$ to $1$. This needs $m \ge K - 1$ anchors, and $K - 1$ suffice whenever they join the $K$ components along a spanning tree.
3. Every anchor of a minimum set is a cut edge of the augmented graph, so the cycle space $\ker(B^\top)$ keeps dimension $q' = q$, each anchor has $h_e = 1$ (Theorem 2), and the anchors add no power against non-additivity (Corollary 1). Each further cell placed inside an already connected component raises $q$ by exactly one.

*Budget on Benchmark A (`stage5_eval/cmsirnadb_13genes_cycle_rank.csv`, all-dosed)*: `PNPLA3`, `APP`, `MAPT`, `CTNNB1`, `MSTN` ($K = 2$) need one anchor each and `AGT`, `ANGPTL3` ($K = 3$) need two, nine in total; `CTNNB1` and `MSTN` keep $q = 0$, so the test of Theorem 4 needs at least one further within-component cell.

### 5.2 Exact Weighted Cycle-Space $F$-Test (Pillar I)
Let $y_{ek} = (B\phi)_e + \eta_e + \varepsilon_{ek}$ with $(B\phi)_e = \alpha_i + \beta_j$ for cell $e = (i,j)$, replicates $k = 1,\dots,n_e$ with arbitrary unbalanced $n_e \ge 1$, a fixed non-additivity vector $\eta \in \mathbb{R}^E$, $\varepsilon_{ek} \overset{\mathrm{iid}}{\sim} \mathcal{N}(0, \sigma^2)$, cell means $\bar y_e$, and $N = \sum_e n_e$. Define
$$Q_W = I_E - W^{1/2} B L^+ B^\top W^{1/2}.$$

**Theorem 4 (Exact Weighted Cycle-Space $F$-Test for Non-Additivity).** For any $K \ge 1$, $Q_W$ is the orthogonal projector onto $W^{-1/2}\ker(B^\top)$ with $\operatorname{rank}(Q_W) = q$, and:
1. $T_W = \|Q_W W^{1/2}\bar y\|_2^2/\sigma^2 \sim \chi^2_q(\lambda_W)$ with $\lambda_W = \|Q_W W^{1/2}\eta\|_2^2/\sigma^2$ (so $\mathbb{E}\,T_W = q + \lambda_W$).
2. If $q \ge 1$ and $N > E$, then with $s_p^2 = (N - E)^{-1}\sum_e\sum_k (y_{ek} - \bar y_e)^2$, the statistic $F_W = \|Q_W W^{1/2}\bar y\|_2^2/(q\,s_p^2) \sim F_{q,\,N-E}(\lambda_W)$ exactly, for arbitrary unbalanced $W$. The numerator is the weighted residual sum of squares of the additive fit, i.e. the classical lack-of-fit statistic.
3. $\lambda_W = 0$ iff $\eta \in \operatorname{col}(B)$, i.e. iff the non-additivity is absorbed by additive main effects.

**Corollary 1 (Cut-Edge Blindness of the Cycle-Space Test).** If $\eta$ is supported on cut edges (edges on no cycle), then $Q_W W^{1/2}\eta = 0$ and $\lambda_W = 0$, so, whenever the test is defined ($q \ge 1$ and $N > E$), the level-$\alpha$ test has power exactly $\alpha$ for every magnitude of $\eta$. Each bridge satisfies $e_{e^*} = \pm Bz \in \operatorname{col}(B)$, so an interaction on a bridge is indistinguishable from a main-effect shift of one side of it.

### 5.3 Leverage-Bounded Empirical-Bayes Weighting (Pillar III)
For $\tau^2 \in [0, \infty]$ let $w_g(\tau) = (n_g^{-1} + \tau^2)^{-1}$, $s_g(\tau) = w_g(\tau)/\sum_h w_h(\tau)$, and $\Lambda_g(\tau) = s_g(\tau)/(n_g/N)$, so that $\Lambda_g(\infty) = \bar n/n_g$ as in §3.3. Let $n_{\mathrm{H}} = G/\sum_h n_h^{-1}$ and $n_{\mathrm{S}} = \sum_h n_h^2/N$ be the harmonic and size-biased mean family sizes ($n_{\mathrm{H}} \le \bar n \le n_{\mathrm{S}}$).

**Proposition 1 (Leverage-Bounded EB Weighting Interpolation; formerly Proposition 3 in the submitted Proposal).** Suppose the $n_g$ are not all equal.
1. *Endpoints.* $s_g$ is continuous on $[0, \infty]$ with $s_g(0) = n_g/N$ (Equal-Row) and $s_g(\infty) = 1/G$ (Equal-Family).
2. *Exact derivative.*
   $$\frac{ds_g}{d\tau^2} = s_g\,w_g\,\bar w\,\bigl(n_g^{-1} - n_*(\tau)^{-1}\bigr), \qquad \bar w = \sum_h s_h w_h, \qquad n_*(\tau) = \frac{\sum_h w_h^2}{\sum_h w_h^2\, n_h^{-1}},$$
   where the threshold $n_*$ decreases strictly and continuously from $n_{\mathrm{S}}$ at $\tau^2 = 0$ to $n_{\mathrm{H}}$ as $\tau^2 \to \infty$.
3. *Exact trichotomy.* If $n_g \le n_{\mathrm{H}}$ (in particular the smallest family), $s_g$ increases strictly from $n_g/N$ to $1/G$. If $n_g \ge n_{\mathrm{S}}$ (in particular the largest family), $s_g$ decreases strictly from $n_g/N$ to $1/G$. In both cases $s_g(\tau) \le \max(n_g/N, 1/G)$. If $n_{\mathrm{H}} < n_g < n_{\mathrm{S}}$, $s_g$ is strictly unimodal and its interior maximum exceeds $\max(n_g/N, 1/G)$, so no universal share bound of that form holds.
4. *Bounded singleton leverage.* For $n_g = 1$, $\Lambda_g(\tau) = N s_g(\tau)$ increases strictly from $1$ to $\bar n$, so $\Lambda_g(\tau) < \bar n$ for every finite $\tau^2$.

Proposition 1 bounds shares and leverage only; it implies nothing about bootstrap interval widths.

*Post hoc curve on Benchmark A (`stage5_eval/v120_out/v120_cpu_diagnostics_and_a2.json`)*: DerSimonian–Laird $\hat\tau^2_{\mathrm{DL}} = 0.051497$ (`M1 − B4`) and $0.093414$ (`M1 − M3`). At $\hat\tau^2_{\mathrm{DL}}$, $\Lambda_{10} = 42.48\times$ (vs. $691.96\times$ at Equal-Family), and 20,000-draw family-bootstrap widths narrow by $52.2\%$ ($3.403 \to 1.627$ pp) and $43.8\%$ ($2.719 \to 1.529$ pp). Both simultaneous $t_8$ intervals then include zero ($[-0.1559, +0.6715]$ and $[-0.1513, +0.6352]$). These reductions are observed results rather than consequences of Proposition 1, and the locked Equal-Family verdict of §3.1 is unchanged.
