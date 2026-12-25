"""End-to-end evaluation of the 450-run ablation under the locked plan.

:func:`evaluate` runs, in order: eligibility (section 11), point estimands
for both tracks (sections 2 and 9), the Track 1 confirmatory family with its
joint verdict (sections 3-7, 14), descriptive secondary contrasts, and the
six sensitivity bootstraps (section 8). Optional split certificates
(section 15) are attached when supplied. Nothing here reads B labels.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from .bootstrap import BootstrapResult, sensitivity_bootstrap, software_versions
from .certificates import CertificateBundle
from .estimands import TrackEstimands, track_estimands
from .inference import (
    ConfirmatoryReport,
    ContrastAnalysis,
    bonferroni_t_critical,
    confirmatory_report,
    secondary_contrasts,
)
from .ingest import EligibilityReport, EvaluationRoster, PredictionTable, build_panels
from .protocol import DEFAULT_PROTOCOL, SAP_COMMIT, Protocol

__all__ = ["EvaluationReport", "TrackSecondary", "evaluate"]


@dataclass(frozen=True)
class TrackSecondary:
    """Descriptive contrasts of one track (regions are not confirmatory)."""

    track: int
    analyses: tuple[ContrastAnalysis, ...]


@dataclass(frozen=True)
class EvaluationReport:
    """Everything :func:`evaluate` computes, ready for :func:`sap_evaluator.serialize.dumps`."""

    plan: dict[str, Any]
    eligibility: EligibilityReport
    estimands: tuple[TrackEstimands, ...]
    confirmatory: ConfirmatoryReport | None
    secondary: tuple[TrackSecondary, ...]
    bootstrap: tuple[BootstrapResult, ...]
    certificates: CertificateBundle | None


def _plan_metadata(protocol: Protocol, n_draws: int | None) -> dict[str, Any]:
    return {
        "sap_document": "methods/multi-source-regression/PRE_UNBLINDING_SAP_20261224.md",
        "sap_commit": SAP_COMMIT,
        "protocol": protocol,
        "marginal_level": protocol.marginal_level,
        "t_quantile_level": protocol.t_quantile_level,
        "t_critical": bonferroni_t_critical(len(protocol.seeds), protocol),
        "bootstrap_draws": protocol.bootstrap_draws if n_draws is None else n_draws,
        "software": software_versions(),
        "sign_convention": "focal - comparator; negative favors M1_Graph_Full",
        "units": "absolute error in percentage points on the 0-100 scale",
    }


def evaluate(
    table: PredictionTable,
    protocol: Protocol = DEFAULT_PROTOCOL,
    rosters: Mapping[int, EvaluationRoster] | None = None,
    certificates: CertificateBundle | None = None,
    n_bootstrap: int | None = None,
    run_bootstrap: bool = True,
    strict: bool = False,
) -> EvaluationReport:
    """Evaluate long-format predictions under the locked plan.

    Args:
        table: Standardized out-of-fold predictions.
        protocol: Locked design; leave at the default for the real analysis.
        rosters: Optional locked evaluation roster per track (recommended:
            without it a row omitted by every model cannot be detected).
        certificates: Optional output of
            :func:`sap_evaluator.certificates.certify_splits` to attach.
        n_bootstrap: Override the 20,000 draws (for tests or quick looks only).
        run_bootstrap: Skip the bootstrap entirely when false.
        strict: Reject repeated, missing or unexpected prediction keys with
            :class:`~sap_evaluator.ingest.InputError` before scoring, instead
            of excluding the affected cells (see :func:`build_panels`).
    """
    panels, eligibility = build_panels(table, protocol, rosters, strict=strict)
    estimands = tuple(track_estimands(panels[t], protocol) for t in sorted(panels))
    primary = panels.get(protocol.primary_track)
    confirmatory = confirmatory_report(primary, protocol) if primary is not None else None
    secondary = tuple(
        TrackSecondary(track=t, analyses=secondary_contrasts(panels[t], protocol))
        for t in sorted(panels)
    )
    boot = sensitivity_bootstrap(panels, protocol, n_bootstrap) if run_bootstrap else ()
    return EvaluationReport(
        plan=_plan_metadata(protocol, n_bootstrap if run_bootstrap else 0),
        eligibility=eligibility,
        estimands=estimands,
        confirmatory=confirmatory,
        secondary=secondary,
        bootstrap=boot,
        certificates=certificates,
    )
