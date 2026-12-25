# sirna-audit v0.2.0

Independent, 100% public-benchmark pre-modeling audit CLI for multi-source, multi-dose regression and RNA/siRNA potency benchmarks (consolidated into `MatFaye/math@lab`, fully decoupled from SRP private datasets).

## Capabilities
- **Data Contract & Outlier Gate**: Separates raw data contamination (`S0 -> S2`) from modeling validity gates, reporting robust **MedAE** alongside MAE.
- **Bipartite Source × Dose Identifiability Audit**: Connected-component check on the source-by-dose bipartite graph + minimal wet-lab bridging design diagnostics.
- **Multi-Granularity Leakage Detection**: Exact duplicate check, `--normalize-rna` (`T -> U`) normalization, and 15-mer union-find clustering.
- **Effective Cluster Size ($C_{\mathrm{eff}}$) & Two-Level Inference**: Computes Kish-style effective cluster count and supports cluster × seed two-level uncertainty diagnostics.

## Quick Start
```bash
pip install -e .
pytest -q
sirna-audit --help
```
