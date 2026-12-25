"""sap_evaluator: the ASTRA 6.3 pre-unblinding statistical analysis plan, as code.

Implements ``methods/multi-source-regression/PRE_UNBLINDING_SAP_20261224.md``
(commit ``8742d747``) for the 450-run grouped-CV ablation
(2 tracks x 5 folds x 9 seeds x 5 configurations):

* :mod:`~sap_evaluator.ingest` - CSV/Parquet loading and section 11 eligibility.
* :mod:`~sap_evaluator.estimands` - family-macro, family-cluster, equal-cluster
  and row-weighted MAE, MedAE and NA-aware Spearman.
* :mod:`~sap_evaluator.inference` - paired ``t_8`` Bonferroni 97.5% intervals,
  the four-region rule, joint verdict and deletion sensitivity.
* :mod:`~sap_evaluator.bootstrap` - seed-pinned paired group x seed bootstrap.
* :mod:`~sap_evaluator.certificates` - ``G_FC`` census, fold certificates, the
  unavoidable purge bound ``P_min`` and the Track 2 family-support check.
* :mod:`~sap_evaluator.graph` - cycle space ``(E, |I|, |J|, K, q)`` and
  effective resistance of the family x cluster graph.
* :mod:`~sap_evaluator.splits` - ``split_assignments.csv`` loading and validation.
* :mod:`~sap_evaluator.transfer` - Benchmark B zero-shot and supervised
  calibration tables.
* :mod:`~sap_evaluator.pipeline` - :func:`evaluate`, all of the above at once.
* :mod:`~sap_evaluator.serialize` - strict JSON with undefined values as ``"NA"``.
* :mod:`~sap_evaluator.markdown` - publication-ready Markdown tables.
* :mod:`~sap_evaluator.cli` - the ``sap-eval`` command (``python -m sap_evaluator``).
"""

from __future__ import annotations

from .bootstrap import Analysis, BootstrapResult, sensitivity_bootstrap, spawn_generators
from .certificates import FoldSplit, RowAttributes, certify_splits, gfc_components
from .graph import CycleSpace, cycle_space, cycle_space_by_stratum, family_effective_resistance
from .estimands import Weighting, row_weights, track_estimands
from .inference import (
    Region,
    bonferroni_t_critical,
    classify_region,
    confirmatory_report,
    joint_verdict,
    paired_contrast,
    paired_t_interval,
)
from .ingest import (
    EvaluationRoster,
    InputError,
    PredictionTable,
    TrackPanel,
    build_panels,
    read_predictions,
)
from .markdown import render_markdown
from .pipeline import EvaluationReport, evaluate
from .protocol import DEFAULT_PROTOCOL, Protocol
from .serialize import NA, dumps, to_jsonable
from .splits import SplitAssignments, read_splits
from .transfer import (
    ExternalPanel,
    fit_constant,
    fit_l1_affine,
    fit_shift,
    pooled_stratum_concordance,
    stratum_concordance,
    supervised_calibration_table,
    zero_shot_table,
)

__version__ = "0.1.0"

__all__ = [
    "DEFAULT_PROTOCOL",
    "NA",
    "Analysis",
    "BootstrapResult",
    "CycleSpace",
    "EvaluationReport",
    "EvaluationRoster",
    "ExternalPanel",
    "FoldSplit",
    "InputError",
    "PredictionTable",
    "Protocol",
    "Region",
    "RowAttributes",
    "SplitAssignments",
    "TrackPanel",
    "Weighting",
    "__version__",
    "bonferroni_t_critical",
    "build_panels",
    "certify_splits",
    "classify_region",
    "confirmatory_report",
    "cycle_space",
    "cycle_space_by_stratum",
    "dumps",
    "evaluate",
    "family_effective_resistance",
    "fit_constant",
    "fit_l1_affine",
    "fit_shift",
    "gfc_components",
    "joint_verdict",
    "paired_contrast",
    "paired_t_interval",
    "pooled_stratum_concordance",
    "read_predictions",
    "read_splits",
    "render_markdown",
    "row_weights",
    "sensitivity_bootstrap",
    "spawn_generators",
    "stratum_concordance",
    "supervised_calibration_table",
    "to_jsonable",
    "track_estimands",
    "zero_shot_table",
]
