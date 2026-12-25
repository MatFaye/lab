"""Publication-ready Markdown tables for an :class:`~sap_evaluator.pipeline.EvaluationReport`.

:func:`render_markdown` turns the report into GitHub-flavoured Markdown:
eligibility, per-track MAE tables (Track 1 family-macro, Track 2 equal-family
equal-cluster), the confirmatory ``t_8`` Bonferroni table with its four-region
verdicts and joint statement, secondary contrasts, the 20,000-draw paired
bootstrap intervals, leave-one-family-out and leave-one-seed-out deletion
tables, and the ``G_FC`` census with per-fold certificates, the unavoidable
purge bound and the Track 2 family-support check. Undefined values print as
``NA``; numbers are rounded for display only (the JSON keeps full precision).
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

from .bootstrap import BootstrapResult
from .certificates import CertificateBundle
from .estimands import TrackEstimands, Weighting
from .inference import ContrastAnalysis, DeletionRow, PairedContrast
from .pipeline import EvaluationReport
from .serialize import NA

__all__ = ["render_markdown"]

_TRACK_TITLE = {
    1: "Track 1 - leave-source-family-out",
    2: "Track 2 - clusters within families",
}
_PRIMARY_LABEL = {
    Weighting.FAMILY_MACRO: "Family-macro MAE",
    Weighting.FAMILY_CLUSTER: "Equal-family equal-cluster MAE",
    Weighting.CLUSTER_MACRO: "Cluster-macro MAE",
    Weighting.ROW: "Row MAE",
}


def _num(value: Any, digits: int = 3) -> str:
    if value is None or isinstance(value, str):
        return NA if value is None else value
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, int):
        return f"{value:,}"
    number = float(value)
    if not math.isfinite(number):
        return NA
    return f"{number:.{digits}f}"


def _signed(value: float | None, digits: int = 3) -> str:
    if value is None or not math.isfinite(value):
        return NA
    return f"{value:+.{digits}f}"


def _ci(lower: float | None, upper: float | None, digits: int = 3, signed: bool = True) -> str:
    if lower is None or upper is None:
        return NA
    fmt = _signed if signed else _num
    return f"[{fmt(lower, digits)}, {fmt(upper, digits)}]"


def _cell(text: Any) -> str:
    return str(text).replace("|", "\\|").replace("\n", " ")


def _table(header: Sequence[str], rows: Iterable[Sequence[Any]], align: str = "") -> list[str]:
    """A GFM table; ``align`` gives one of ``l``/``r`` per column (default: left, then right)."""
    spec = align or "l" + "r" * (len(header) - 1)
    rule = ["---" if a == "l" else "---:" for a in spec]
    out = ["| " + " | ".join(map(_cell, header)) + " |", "| " + " | ".join(rule) + " |"]
    body = [("| " + " | ".join(_cell(c) for c in row) + " |") for row in rows]
    if not body:
        body = ["| " + " | ".join(["(none)", *[""] * (len(header) - 1)]) + " |"]
    return out + body + [""]


def _region(value: Any) -> str:
    if value is None:
        return "not evaluable"
    return str(getattr(value, "value", value))


# --------------------------------------------------------------------------- #
# Sections
# --------------------------------------------------------------------------- #
def _header(report: EvaluationReport, inputs: Mapping[str, Any] | None) -> list[str]:
    plan = report.plan
    protocol = plan["protocol"]
    lines = [
        "# Pre-unblinding SAP evaluation",
        "",
        f"- Plan: `{plan['sap_document']}` at commit `{plan['sap_commit']}`",
        f"- Units: {plan['units']}; sign convention: {plan['sign_convention']}",
        (
            f"- Decision margin: +/-{protocol.delta:.2f} pp; Bonferroni family of "
            f"{protocol.n_confirmatory}; marginal level {plan['marginal_level']:.4f}; "
            f"t_(8, {plan['t_quantile_level']:.4f}) = {plan['t_critical']:.6f}"
        ),
        f"- Bootstrap draws per analysis: {plan['bootstrap_draws']:,}",
    ]
    if inputs:
        for key in ("predictions", "splits"):
            info = inputs.get(key)
            if isinstance(info, Mapping):
                lines.append(
                    f"- {key}: `{info.get('name')}` (sha256 `{str(info.get('sha256'))[:16]}...`, "
                    f"{_num(info.get('n_records'))} records)"
                )
    lines.append("")
    return lines


def _eligibility(report: EvaluationReport, max_cells: int = 25) -> list[str]:
    e = report.eligibility
    lines = [
        "## Eligibility (section 11)",
        "",
        f"Planned cells {e.n_planned:,}; present {e.n_planned_present:,}; eligible "
        f"{e.n_eligible:,}; ineligible {e.n_ineligible:,}; missing {e.n_missing:,}; "
        f"unplanned present {e.n_unplanned_present:,}.",
        "",
    ]
    lines += _table(
        ["Track", "Roster source", "Rows", "Families", "Clusters", "Matches locked counts",
         "Fold conflicts"],
        [
            (r.track, r.source, _num(r.n_rows), _num(r.n_families), _num(r.n_clusters),
             _num(r.matches_expected), _num(r.n_rows_with_fold_conflict))
            for r in e.rosters
        ],
        align="llrrrrr",
    )
    if e.problem_cells:
        shown = e.problem_cells[:max_cells]
        lines += [f"Ineligible or missing cells ({len(e.problem_cells)}; first {len(shown)}):", ""]
        lines += _table(
            ["Track", "Fold", "Seed", "Model", "Status", "Reasons"],
            [
                (c.track, c.fold, c.seed, c.model, c.status, ", ".join(c.reasons))
                for c in shown
            ],
            align="rrrlll",
        )
    return lines


def _estimands(track: TrackEstimands) -> list[str]:
    primary = _PRIMARY_LABEL[track.primary_weighting]
    lines = [
        f"## {_TRACK_TITLE.get(track.track, f'Track {track.track}')}: MAE",
        "",
        f"{track.n_rows:,} rows, {track.n_families:,} families, {track.n_clusters:,} clusters. "
        f"Primary estimand: **{primary}** (mean over complete runs).",
        "",
    ]
    rows = []
    for m in track.models:
        sp = m.spearman
        rows.append(
            (
                m.model,
                m.n_runs,
                _num(m.primary_mae),
                _num(m.mae.get(Weighting.ROW)),
                _num(m.medae),
                _num(None if sp is None else sp.within_fold_mean),
                _num(None if sp is None else sp.pooled_mean),
                "" if m.complete else "incomplete: seeds " + ", ".join(map(str, m.missing_seeds)),
            )
        )
    lines += _table(
        ["Model", "Runs", primary, "Row MAE", "MedAE", "Spearman (within-fold)",
         "Spearman (pooled)", "Note"],
        rows,
        align="lrrrrrrl",
    )
    if track.unavailable_models:
        lines += ["Unavailable: " + ", ".join(track.unavailable_models) + ".", ""]
    lines += [
        "Spearman is `NA` for a constant predictor (for example B0_ConstMedian) or outcome.",
        "",
    ]
    return lines


def _contrast_row(c: PairedContrast, weighting: bool = False) -> tuple[Any, ...]:
    iv = c.interval
    label = f"{c.label} ({_PRIMARY_LABEL[c.weighting]})" if weighting else c.label
    return (
        label,
        iv.n_runs,
        _signed(iv.mean_difference),
        _num(iv.sd),
        _num(iv.t_critical, 4),
        _ci(iv.lower, iv.upper),
        _region(iv.region) if iv.evaluable else f"not evaluable ({iv.reason})",
    )


_CONTRAST_HEADER = ["Contrast", "n", "Mean diff", "SD", "t crit", "97.5% CI", "Region"]


def _confirmatory(report: EvaluationReport) -> list[str]:
    conf = report.confirmatory
    lines = ["## Confirmatory family: paired t_8, Bonferroni 97.5% (sections 3-7, 14)", ""]
    if conf is None:
        return [*lines, "Track 1 has no usable panel; no confirmatory result.", ""]
    lines += [
        f"Track {conf.track}, {_PRIMARY_LABEL[conf.weighting]}; margin +/-{conf.delta:.2f} pp; "
        f"simultaneous level {conf.simultaneous_level:.3f}.",
        "",
    ]
    lines += _table(_CONTRAST_HEADER, [_contrast_row(a.contrast) for a in conf.analyses],
                    align="lrrrrll")
    joint = conf.joint
    lines += [f"**Joint verdict: {joint.status}** - {joint.statement}", ""]
    lines += [
        "Regions use strict inequalities: an interval touching +/-0.50 is INCONCLUSIVE.",
        "",
    ]
    by_weighting = [
        _contrast_row(c, weighting=True)
        for a in conf.analyses
        for c in a.by_weighting
        if c.weighting != conf.weighting
    ]
    if by_weighting:
        lines += ["Alternative weightings (sensitivity, not confirmatory):", ""]
        lines += _table(_CONTRAST_HEADER, by_weighting, align="lrrrrll")
    return lines


def _secondary(report: EvaluationReport) -> list[str]:
    lines = ["## Secondary contrasts (descriptive)", ""]
    rows = []
    for sec in report.secondary:
        for a in sec.analyses:
            rows.append((f"Track {sec.track}", *_contrast_row(a.contrast)))
    lines += _table(["Track", *_CONTRAST_HEADER], rows, align="llrrrrll")
    lines += [
        "Track 2 regions are descriptive; only the Track 1 family is confirmatory.",
        "",
    ]
    return lines


def _deletion_rows(rows: Sequence[DeletionRow]) -> list[tuple[Any, ...]]:
    return [
        (
            r.deleted,
            r.n_runs,
            _num(r.n_rows),
            r.n_families,
            _signed(r.mean_difference),
            _ci(r.lower, r.upper),
            _region(r.region) if r.evaluable else f"not evaluable ({r.reason})",
        )
        for r in rows
    ]


_DELETION_HEADER = ["Deleted", "Runs", "Rows", "Families", "Mean diff", "97.5% CI", "Region"]


def _deletions(report: EvaluationReport) -> list[str]:
    lines = ["## Deletion sensitivity: leave-one-family-out and leave-one-seed-out", ""]
    analyses: list[tuple[int, ContrastAnalysis]] = []
    if report.confirmatory is not None:
        analyses += [(report.confirmatory.track, a) for a in report.confirmatory.analyses]
    for sec in report.secondary:
        if report.confirmatory is not None and sec.track == report.confirmatory.track:
            continue
        analyses += [(sec.track, a) for a in sec.analyses]
    if not analyses:
        return [*lines, "No contrasts available.", ""]
    for track, a in analyses:
        title = f"### Track {track}: {a.contrast.label}"
        if not a.contrast.evaluable:
            lines += [title, "", "Main contrast not evaluable; deletions not computed.", ""]
            continue
        lines += [title, "", "Leave one family out:", ""]
        lines += _table(_DELETION_HEADER, _deletion_rows(a.leave_one_family_out), align="lrrrrll")
        lines += ["Leave one seed out:", ""]
        lines += _table(_DELETION_HEADER, _deletion_rows(a.leave_one_seed_out), align="lrrrrll")
        if a.delete_largest_cluster is not None:
            lines += ["Largest cluster deleted:", ""]
            lines += _table(
                _DELETION_HEADER, _deletion_rows([a.delete_largest_cluster]), align="lrrrrll"
            )
    return lines


def _bootstrap(results: Sequence[BootstrapResult]) -> list[str]:
    lines = ["## Paired group x seed bootstrap (section 8)", ""]
    if not results:
        return [*lines, "Bootstrap not run.", ""]
    first = results[0]
    lo, hi = first.percentiles
    lines += [
        f"{first.n_draws:,} draws per analysis; entropy {first.entropy}; "
        f"percentile interval [{lo:g}, {hi:g}] (type 7); suppressed when fewer than 95% of "
        "draws are valid.",
        "",
    ]
    rows = []
    for r in results:
        unit = {
            "group_only": f"{r.group_axis} only",
            "seed_only": "seed only",
            "crossed": f"{r.group_axis} x seed",
        }.get(r.analysis.value, r.analysis.value)
        for s in r.statistics:
            contrast = s.kind == "contrast"
            rows.append(
                (
                    f"Track {r.track}",
                    unit,
                    s.name,
                    "paired difference" if contrast else "model MAE",
                    _signed(s.estimate) if contrast else _num(s.estimate),
                    "suppressed" if s.suppressed else _ci(s.lower, s.upper, signed=contrast),
                    f"{s.valid_fraction:.4f}",
                )
            )
    lines += _table(
        ["Track", "Resampled", "Statistic", "Kind", "Estimate", "95% CI", "Valid fraction"],
        rows,
        align="llllrlr",
    )
    return lines


def _certificates(bundle: CertificateBundle | None) -> list[str]:
    lines = ["## G_FC census and per-fold certificates (section 15)", ""]
    if bundle is None:
        return [*lines, "No split assignments supplied; certificates not computed.", ""]
    census = bundle.census
    lines += [
        f"K_max = {census.k_max:,} edge-containing components "
        f"({'supports' if census.supports_required_folds else 'does NOT support'} "
        f"{census.n_folds_required} folds); largest component {census.largest_component_rows:,} "
        f"rows ({_num(census.largest_component_row_share)} of rows).",
        "",
        "Cycle space of the family x cluster graph (one edge per row; q = E - |I| - |J| + K):",
        "",
    ]
    lines += _table(
        ["Stratum", "E", "|I| families", "|J| clusters", "K", "q", "Distinct edges", "q (simple)"],
        [
            (c.stratum, _num(c.n_edges), _num(c.n_left), _num(c.n_right), _num(c.n_components),
             _num(c.q), _num(c.n_distinct_edges), _num(c.q_simple))
            for c in bundle.cycle_spaces
        ],
    )
    lines += _table(
        ["Track", "Roster", "Rows", "Missing", "Repeated", "Outside", "Exact partition",
         "G_FC components split across test folds"],
        [
            (p.track, p.roster_source, _num(p.n_roster_rows), p.n_missing, p.n_repeated,
             p.n_outside_roster, _num(p.partition_exact),
             next((d.n_components_split_across_test_folds for d in bundle.component_diagnostics
                   if d.track == p.track), NA))
            for p in bundle.partitions
        ],
        align="llrrrrrr",
    )
    lines += [
        "Track 1 keeps every component in one test fold; Track 2 splits families across "
        "folds by design (clusters, not families, are exclusive).",
        "",
    ]
    lines += ["Unavoidable purge P_min = sum_c n_c (r_c - 1) against realized purges:", ""]
    lines += _table(
        ["Track", "P_min", "Clusters in >1 test fold", "Max folds per cluster",
         "Sum of fold bounds", "Realized purge", "Excess", "Identity holds", "Meets bound"],
        [
            (b.track, _num(b.p_min), _num(b.n_clusters_tested_in_several_folds),
             b.max_folds_per_cluster, _num(b.sum_p_min_by_fold), _num(b.n_purged_total),
             _num(b.n_purge_excess_total), _num(b.bound_identity_holds),
             _num(b.meets_lower_bound))
            for b in bundle.purge_bounds
        ],
    )
    for fs in bundle.family_support:
        lines += [
            f"Track {fs.track} family support: {fs.n_families} families; degree < 2: "
            f"{', '.join(fs.low_degree_families) or 'none'}; tested with degree < 2: "
            f"{', '.join(fs.low_degree_test_families) or 'none'}; zero fitting rows: "
            + (", ".join(f"{f} (fold {k})" for k, f in fs.zero_fit_families) or "none")
            + f". **{'PASS' if fs.passes else 'FAIL'}**",
            "",
        ]
    rows = []
    for c in bundle.certificates:
        rows.append(
            (
                c.track, c.fold, _num(c.n_train_before), _num(c.n_train), _num(c.n_validation),
                _num(c.n_test), _num(c.n_purged), _num(c.p_min_fold), _num(c.n_purge_excess),
                c.n_shared_row_ids, c.n_shared_families, _num(c.n_shared_exact_items),
                c.n_shared_global_clusters, _num(c.n_shared_raw_15grams),
                c.n_test_families_absent_from_fit, c.status,
            )
        )
    lines += _table(
        ["Track", "Fold", "Train before", "Train", "Val", "Test", "Purged", "P_min fold",
         "Excess", "Shared rows", "Shared fam.", "Shared items", "Shared clusters",
         "Shared 15-grams", "Test fam. absent from fit", "Status"],
        rows,
        align="rr" + "r" * 13 + "l",
    )
    not_pass = [c for c in bundle.certificates if c.status != "PASS"]
    for c in not_pass:
        lines.append(f"- Track {c.track} fold {c.fold}: {c.status} - {c.reason}")
    if not_pass:
        lines.append("")
    lines += [
        f"All certificates pass: **{'yes' if bundle.all_pass else 'no'}**. On Track 1 every "
        "test family is absent from fit by design; on Track 2 the count must be 0. Shared "
        "items and 15-grams are `NA` (status UNVERIFIED) unless `item_id` and `sequence` "
        "columns are supplied.",
        "",
    ]
    return lines


def render_markdown(report: EvaluationReport, inputs: Mapping[str, Any] | None = None) -> str:
    """Render every summary table of ``report`` as one Markdown document."""
    lines = _header(report, inputs)
    lines += _eligibility(report)
    for track in report.estimands:
        lines += _estimands(track)
    lines += _confirmatory(report)
    lines += _secondary(report)
    lines += _bootstrap(report.bootstrap)
    lines += _deletions(report)
    lines += _certificates(report.certificates)
    return "\n".join(lines).rstrip() + "\n"
