"""Conditional paired inference and the four-region decision rule (sections 3-7, 14).

For a contrast ``focal - comparator`` (negative favors the focal model M1) the
per-run differences ``D_s = L_focal,s - L_comparator,s`` on identical rows and
weights give

``[l, u] = mean(D) +/- t_{n-1, 1 - alpha/(2k)} * sd(D) / sqrt(n)``

with ``alpha = 0.05`` and ``k = 2`` confirmatory contrasts, i.e. Bonferroni
marginal 97.5% intervals with at least 95% simultaneous coverage. For the nine
locked seeds the critical value is ``t_{8, 0.9875} = 2.7515236...``.

Each valid interval is classified with strict inequalities on unrounded
values against ``delta = 0.50`` pp:

==========================  ==========================
``u < -delta``              ``MATERIAL_SUPERIORITY``
``l > -delta and u < delta``  ``PRACTICAL_EQUIVALENCE``
``l > delta``               ``MATERIAL_INFERIORITY``
otherwise (incl. contact)   ``INCONCLUSIVE``
==========================  ==========================

A contrast is *non-evaluable* (region ``None``, never a tie) when a run is
missing or ineligible, the seeds do not pair, fewer than two runs exist, a
loss is non-finite or the empirical SD is zero.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum

import numpy as np

from .estimands import FamilyEffect, Weighting, family_effects, primary_weighting, run_losses
from .ingest import TrackPanel
from .protocol import DEFAULT_PROTOCOL, Protocol
from .stats import FloatArray, IntArray, student_t_ppf

__all__ = [
    "ConfirmatoryReport",
    "ContrastAnalysis",
    "DeletionRow",
    "IntervalStats",
    "JointVerdict",
    "PairedContrast",
    "Region",
    "analyze_contrast",
    "bonferroni_t_critical",
    "classify_region",
    "confirmatory_report",
    "joint_verdict",
    "paired_contrast",
    "paired_t_interval",
    "secondary_contrasts",
]


class Region(str, Enum):
    """The four pre-registered decision regions of section 14."""

    MATERIAL_SUPERIORITY = "MATERIAL_SUPERIORITY"
    PRACTICAL_EQUIVALENCE = "PRACTICAL_EQUIVALENCE"
    MATERIAL_INFERIORITY = "MATERIAL_INFERIORITY"
    INCONCLUSIVE = "INCONCLUSIVE"


def classify_region(lower: float, upper: float, delta: float = 0.50) -> Region:
    """Classify a valid interval ``[lower, upper]`` with strict inequalities."""
    if not (math.isfinite(lower) and math.isfinite(upper)):
        raise ValueError(f"interval bounds must be finite, got [{lower}, {upper}]")
    if lower > upper:
        raise ValueError(f"lower bound {lower} exceeds upper bound {upper}")
    if not delta > 0.0:
        raise ValueError(f"delta must be > 0, got {delta}")
    if upper < -delta:
        return Region.MATERIAL_SUPERIORITY
    if lower > -delta and upper < delta:
        return Region.PRACTICAL_EQUIVALENCE
    if lower > delta:
        return Region.MATERIAL_INFERIORITY
    return Region.INCONCLUSIVE


def bonferroni_t_critical(n_runs: int, protocol: Protocol = DEFAULT_PROTOCOL) -> float:
    """``t_{n-1, 1 - alpha/(2k)}``; 2.7515236... for nine runs and the locked alpha and k."""
    if n_runs < 2:
        raise ValueError(f"need at least two runs, got {n_runs}")
    return student_t_ppf(protocol.t_quantile_level, n_runs - 1)


@dataclass(frozen=True)
class IntervalStats:
    """Mean, SD, standard error and Bonferroni interval of paired differences."""

    n_runs: int
    mean_difference: float | None
    sd: float | None
    se: float | None
    df: int | None
    t_critical: float | None
    lower: float | None
    upper: float | None
    evaluable: bool
    region: Region | None
    reason: str | None


def paired_t_interval(
    differences: FloatArray,
    protocol: Protocol = DEFAULT_PROTOCOL,
    expected_n: int | None = None,
) -> IntervalStats:
    """Interval and region for paired differences (see the module docstring)."""
    d = np.asarray(differences, dtype=np.float64)
    n = int(d.size)
    if n == 0:
        return IntervalStats(0, None, None, None, None, None, None, None, False, None, "no runs")
    if not np.isfinite(d).all():
        return IntervalStats(
            n, None, None, None, None, None, None, None, False, None, "non-finite run loss"
        )
    mean = math.fsum(d.tolist()) / n
    if n < 2:
        return IntervalStats(
            n, mean, None, None, None, None, None, None, False, None, "fewer than two paired runs"
        )
    sd = math.sqrt(math.fsum(((d - mean) ** 2).tolist()) / (n - 1))
    se = sd / math.sqrt(n)
    if expected_n is not None and n != expected_n:
        return IntervalStats(
            n,
            mean,
            sd,
            se,
            None,
            None,
            None,
            None,
            False,
            None,
            f"incomplete pairing: {n} of {expected_n} runs",
        )
    if sd == 0.0:
        return IntervalStats(
            n,
            mean,
            sd,
            se,
            n - 1,
            None,
            None,
            None,
            False,
            None,
            "degenerate standard error (empirical SD is zero)",
        )
    t_crit = bonferroni_t_critical(n, protocol)
    lower, upper = mean - t_crit * se, mean + t_crit * se
    return IntervalStats(
        n_runs=n,
        mean_difference=mean,
        sd=sd,
        se=se,
        df=n - 1,
        t_critical=t_crit,
        lower=lower,
        upper=upper,
        evaluable=True,
        region=classify_region(lower, upper, protocol.delta),
        reason=None,
    )


@dataclass(frozen=True)
class PairedContrast:
    """One paired contrast ``focal - comparator`` on one track and weighting."""

    track: int
    focal: str
    comparator: str
    role: str
    weighting: Weighting
    delta: float
    level: float
    seeds: tuple[int, ...]
    focal_losses: tuple[float, ...]
    comparator_losses: tuple[float, ...]
    differences: tuple[float, ...]
    focal_mean_loss: float | None
    comparator_mean_loss: float | None
    interval: IntervalStats
    excludes_zero: bool | None

    @property
    def label(self) -> str:
        return f"{self.focal} - {self.comparator}"

    @property
    def evaluable(self) -> bool:
        return self.interval.evaluable

    @property
    def region(self) -> Region | None:
        return self.interval.region


def _pair_runs(
    panel: TrackPanel, focal: str, comparator: str
) -> tuple[tuple[int, ...], IntArray, IntArray, str | None]:
    """Matched run indices of the two models, and a blocking reason if any."""
    empty = np.zeros(0, dtype=np.int64)
    missing = [m for m in (focal, comparator) if m not in panel.runs]
    if missing:
        return (), empty, empty, f"no complete run for {', '.join(missing)}"
    rf, rc = panel.runs[focal], panel.runs[comparator]
    reasons = [
        f"{r.model} lacks seeds {list(r.missing_seeds)}"
        for r in (rf, rc)
        if r.missing_seeds and not r.deterministic
    ]
    if rf.deterministic and rc.deterministic:
        return rf.seeds, np.zeros(1, np.int64), np.zeros(1, np.int64), "both models deterministic"
    if rc.deterministic:
        seeds = rf.seeds
        fi = np.arange(len(seeds), dtype=np.int64)
        ci = np.zeros(len(seeds), dtype=np.int64)
    elif rf.deterministic:
        seeds = rc.seeds
        fi = np.zeros(len(seeds), dtype=np.int64)
        ci = np.arange(len(seeds), dtype=np.int64)
    else:
        common = [s for s in rf.seeds if s in set(rc.seeds)]
        seeds = tuple(common)
        fi = np.asarray([rf.seeds.index(s) for s in common], dtype=np.int64)
        ci = np.asarray([rc.seeds.index(s) for s in common], dtype=np.int64)
    return seeds, fi, ci, "; ".join(reasons) if reasons else None


def paired_contrast(
    panel: TrackPanel,
    focal: str,
    comparator: str,
    weighting: Weighting | None = None,
    protocol: Protocol = DEFAULT_PROTOCOL,
    role: str = "confirmatory",
) -> PairedContrast:
    """Paired contrast with its Bonferroni interval and decision region.

    Runs are paired by seed. A deterministic side (``B0``) is held fixed
    across the other side's runs. Any missing scheduled run blocks the
    interval (descriptive mean and SD on the available pairs are still given).
    """
    weighting = weighting or primary_weighting(panel.track)
    seeds, fi, ci, blocker = _pair_runs(panel, focal, comparator)
    if fi.size == 0:
        interval = IntervalStats(0, None, None, None, None, None, None, None, False, None, blocker)
        return PairedContrast(
            track=panel.track,
            focal=focal,
            comparator=comparator,
            role=role,
            weighting=weighting,
            delta=protocol.delta,
            level=protocol.marginal_level,
            seeds=(),
            focal_losses=(),
            comparator_losses=(),
            differences=(),
            focal_mean_loss=None,
            comparator_mean_loss=None,
            interval=interval,
            excludes_zero=None,
        )
    lf = run_losses(panel, focal, weighting)[fi]
    lc = run_losses(panel, comparator, weighting)[ci]
    diff = lf - lc
    both_stochastic = not (
        panel.runs[focal].deterministic or panel.runs[comparator].deterministic
    )
    expected = len(protocol.seeds) if both_stochastic else None
    interval = paired_t_interval(diff, protocol, expected_n=expected)
    if blocker is not None:
        interval = IntervalStats(
            n_runs=interval.n_runs,
            mean_difference=interval.mean_difference,
            sd=interval.sd,
            se=interval.se,
            df=None,
            t_critical=None,
            lower=None,
            upper=None,
            evaluable=False,
            region=None,
            reason=blocker if interval.reason is None else f"{blocker}; {interval.reason}",
        )
    excludes_zero = (
        None
        if interval.lower is None or interval.upper is None
        else bool(interval.lower > 0.0 or interval.upper < 0.0)
    )
    return PairedContrast(
        track=panel.track,
        focal=focal,
        comparator=comparator,
        role=role,
        weighting=weighting,
        delta=protocol.delta,
        level=protocol.marginal_level,
        seeds=seeds,
        focal_losses=tuple(float(v) for v in lf),
        comparator_losses=tuple(float(v) for v in lc),
        differences=tuple(float(v) for v in diff),
        focal_mean_loss=float(np.mean(lf)),
        comparator_mean_loss=float(np.mean(lc)),
        interval=interval,
        excludes_zero=excludes_zero,
    )


@dataclass(frozen=True)
class DeletionRow:
    """Descriptive re-analysis after deleting one family, one seed or the largest cluster."""

    kind: str
    deleted: str
    n_runs: int
    n_rows: int
    n_families: int
    mean_difference: float | None
    sd: float | None
    t_critical: float | None
    lower: float | None
    upper: float | None
    region: Region | None
    evaluable: bool
    reason: str | None


def _deletion_row(
    kind: str, deleted: str, panel: TrackPanel, diff: FloatArray, protocol: Protocol
) -> DeletionRow:
    stats = paired_t_interval(diff, protocol)
    return DeletionRow(
        kind=kind,
        deleted=deleted,
        n_runs=stats.n_runs,
        n_rows=panel.n_rows,
        n_families=int(np.unique(panel.family).size),
        mean_difference=stats.mean_difference,
        sd=stats.sd,
        t_critical=stats.t_critical,
        lower=stats.lower,
        upper=stats.upper,
        region=stats.region,
        evaluable=stats.evaluable,
        reason=stats.reason,
    )


def _diff_on(
    panel: TrackPanel, focal: str, comparator: str, weighting: Weighting
) -> FloatArray:
    seeds, fi, ci, _ = _pair_runs(panel, focal, comparator)
    del seeds
    return np.asarray(
        run_losses(panel, focal, weighting)[fi] - run_losses(panel, comparator, weighting)[ci],
        dtype=np.float64,
    )


def leave_one_seed_out(contrast: PairedContrast, panel: TrackPanel, protocol: Protocol) -> tuple[DeletionRow, ...]:
    """Drop each seed in turn; intervals use ``t_{n-2}`` on the ``n - 1`` remaining runs."""
    diff = np.asarray(contrast.differences, dtype=np.float64)
    rows = []
    for i, seed in enumerate(contrast.seeds):
        keep = np.ones(diff.size, dtype=np.bool_)
        keep[i] = False
        rows.append(_deletion_row("seed", str(seed), panel, diff[keep], protocol))
    return tuple(rows)


def leave_one_family_out(
    contrast: PairedContrast, panel: TrackPanel, protocol: Protocol
) -> tuple[DeletionRow, ...]:
    """Drop each family in turn and recompute weights, losses and the interval."""
    rows = []
    for code in np.unique(panel.family).tolist():
        sub = panel.restrict(panel.family != code)
        if sub.n_rows == 0:
            continue
        diff = _diff_on(sub, contrast.focal, contrast.comparator, contrast.weighting)
        rows.append(_deletion_row("family", panel.families[code], sub, diff, protocol))
    return tuple(rows)


def delete_largest_cluster(
    contrast: PairedContrast, panel: TrackPanel, protocol: Protocol
) -> DeletionRow | None:
    """Drop the cluster with the most rows (lowest canonical ID on ties)."""
    if panel.n_rows == 0:
        return None
    counts = np.bincount(panel.cluster, minlength=len(panel.clusters))
    code = int(np.argmax(counts))
    sub = panel.restrict(panel.cluster != code)
    if sub.n_rows == 0:
        return None
    diff = _diff_on(sub, contrast.focal, contrast.comparator, contrast.weighting)
    return _deletion_row("largest_cluster", panel.clusters[code], sub, diff, protocol)


@dataclass(frozen=True)
class ContrastAnalysis:
    """A contrast with its weighting sensitivities, deletion tables and family effects."""

    contrast: PairedContrast
    by_weighting: tuple[PairedContrast, ...]
    leave_one_seed_out: tuple[DeletionRow, ...]
    leave_one_family_out: tuple[DeletionRow, ...]
    delete_largest_cluster: DeletionRow | None
    family_effects: tuple[FamilyEffect, ...]


def analyze_contrast(
    panel: TrackPanel,
    focal: str,
    comparator: str,
    protocol: Protocol = DEFAULT_PROTOCOL,
    role: str = "confirmatory",
) -> ContrastAnalysis:
    """Primary contrast plus every prespecified sensitivity of section 8."""
    main = paired_contrast(panel, focal, comparator, None, protocol, role)
    others = tuple(
        paired_contrast(panel, focal, comparator, w, protocol, "sensitivity")
        for w in Weighting
        if w is not main.weighting
    )
    seeds, fi, ci, _ = _pair_runs(panel, focal, comparator)
    del seeds
    # Deletion tables are only produced around an evaluable contrast, so a
    # blocked comparison never acquires region labels through its sensitivities.
    paired_ok = main.evaluable
    return ContrastAnalysis(
        contrast=main,
        by_weighting=others,
        leave_one_seed_out=leave_one_seed_out(main, panel, protocol) if paired_ok else (),
        leave_one_family_out=leave_one_family_out(main, panel, protocol) if paired_ok else (),
        delete_largest_cluster=delete_largest_cluster(main, panel, protocol) if paired_ok else None,
        family_effects=family_effects(panel, focal, comparator, (fi, ci)) if fi.size else (),
    )


@dataclass(frozen=True)
class JointVerdict:
    """Joint statement over the confirmatory family (section 14).

    ``status`` is ``"JOINT"`` when every contrast is evaluable and all share
    one substantive region (not ``INCONCLUSIVE``), ``"SEPARATE"`` when all are
    evaluable but they differ or are inconclusive, and ``"BLOCKED"`` when any
    contrast is non-evaluable.
    """

    status: str
    region: Region | None
    regions: dict[str, Region | None]
    statement: str


def joint_verdict(contrasts: tuple[PairedContrast, ...]) -> JointVerdict:
    """Combine the confirmatory decisions without choosing a favorable narrative."""
    regions = {c.label: c.region for c in contrasts}
    blocked = [c.label for c in contrasts if not c.evaluable]
    if blocked:
        return JointVerdict(
            status="BLOCKED",
            region=None,
            regions=regions,
            statement=(
                "Joint confirmatory verdict blocked: non-evaluable contrast(s) "
                + ", ".join(blocked)
                + ". Report each available decision separately."
            ),
        )
    distinct = {c.region for c in contrasts}
    if len(distinct) == 1:
        (only,) = distinct
        if only is not None and only is not Region.INCONCLUSIVE:
            return JointVerdict(
                status="JOINT",
                region=only,
                regions=regions,
                statement=f"Both contrasts establish {only.value} for M1.",
            )
    detail = "; ".join(f"{label}: {r.value if r else 'NA'}" for label, r in regions.items())
    kind = "inconclusive" if distinct == {Region.INCONCLUSIVE} else "mixed or inconclusive"
    return JointVerdict(
        status="SEPARATE",
        region=None,
        regions=regions,
        statement=f"No joint claim; evidence is {kind}. Decisions reported separately: {detail}.",
    )


@dataclass(frozen=True)
class ConfirmatoryReport:
    """Track 1 confirmatory family with its joint verdict."""

    track: int
    weighting: Weighting
    delta: float
    marginal_level: float
    simultaneous_level: float
    t_critical_nominal: float
    analyses: tuple[ContrastAnalysis, ...]
    joint: JointVerdict


def confirmatory_report(
    panel: TrackPanel, protocol: Protocol = DEFAULT_PROTOCOL
) -> ConfirmatoryReport:
    """Analyze the locked confirmatory contrasts on the primary track panel."""
    analyses = tuple(
        analyze_contrast(panel, f, c, protocol, "confirmatory")
        for f, c in protocol.confirmatory_contrasts
    )
    return ConfirmatoryReport(
        track=panel.track,
        weighting=primary_weighting(panel.track),
        delta=protocol.delta,
        marginal_level=protocol.marginal_level,
        simultaneous_level=1.0 - protocol.family_alpha,
        t_critical_nominal=bonferroni_t_critical(len(protocol.seeds), protocol),
        analyses=analyses,
        joint=joint_verdict(tuple(a.contrast for a in analyses)),
    )


def secondary_contrasts(
    panel: TrackPanel, protocol: Protocol = DEFAULT_PROTOCOL
) -> tuple[ContrastAnalysis, ...]:
    """Descriptive contrasts: on the primary track the section 9 secondaries; on
    other tracks the confirmatory pairs too. Regions here are descriptive only."""
    pairs = list(protocol.secondary_contrasts)
    if panel.track != protocol.primary_track:
        pairs = list(protocol.confirmatory_contrasts) + pairs
    return tuple(analyze_contrast(panel, f, c, protocol, "secondary") for f, c in pairs)
