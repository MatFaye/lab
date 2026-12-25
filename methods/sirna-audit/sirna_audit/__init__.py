"""sirna_audit: zero-dependency audits for multi-source regression datasets.

Run these checks before modeling to catch disconnected source/condition
designs, cross-source duplicate families, near-duplicate sequences,
positional leakage on circular domains and broken value ranges, and to
compare models with a cluster-and-seed bootstrap.
"""

from __future__ import annotations

from .core import (
    HIGH_RISK_SHARED_ITEM_AND_VALUE,
    audit_bipartite_connectivity,
    audit_circular_roster,
    audit_cross_source_duplicates,
    audit_data_contract,
    cluster_shared_kgrams,
    two_level_bootstrap_ci,
)

__version__ = "0.2.0"

__all__ = [
    "HIGH_RISK_SHARED_ITEM_AND_VALUE",
    "__version__",
    "audit_bipartite_connectivity",
    "audit_circular_roster",
    "audit_cross_source_duplicates",
    "audit_data_contract",
    "cluster_shared_kgrams",
    "two_level_bootstrap_ci",
]
