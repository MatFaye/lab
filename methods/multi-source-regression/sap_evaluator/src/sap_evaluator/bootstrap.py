"""Fixed-prediction paired group x seed bootstrap (section 8).

Random streams: ``numpy.random.SeedSequence(20261224).spawn(6)``, one
``PCG64`` generator per child, assigned in track-major order (Track 1 then
Track 2; each group-only, seed-only, crossed). A missing track still reserves
its three streams, so results for one track never depend on the other.

Within each replicate the group axis is drawn before the seed axis, each as
uniform integer indices with replacement (``Generator.integers(0, n, size=n)``),
omitting the axis held fixed. Track 1 resamples whole source families, Track 2
whole global 15-gram clusters; one multiplicity ``W_g`` applies to every row
of group ``g`` in every fold and for every model, and one seed-count vector
``V_s`` applies to all stochastic models (a deterministic model such as B0 is
held fixed along the run axis). With normalized base weights ``w_i``::

    L*_m = (1/S) sum_s V_s * sum_i w_i W_g(i) |e_m,i,s| / sum_i w_i W_g(i)
    D*_j = L*_focal - L*_comparator

which equals the plan's paired formula because the statistic is linear in the
row losses. Rows are pre-aggregated once into ``(group x seed)`` sums, so each
chunk of replicates costs two small matrix products. Percentiles use linear
interpolation (type 7). Non-finite draws are counted, never redrawn or imputed,
and an interval with fewer than ``ceil(0.95 B)`` valid draws is suppressed.
These are descriptive sensitivity intervals; they never replace section 6.
"""

from __future__ import annotations

import math
import platform
from dataclasses import dataclass
from enum import Enum

import numpy as np

from .estimands import Weighting, primary_weighting, row_weights
from .ingest import TrackPanel
from .protocol import DEFAULT_PROTOCOL, Protocol
from .stats import FloatArray

__all__ = [
    "ANALYSIS_ORDER",
    "GROUP_AXIS",
    "Analysis",
    "BootstrapResult",
    "BootstrapStatistic",
    "paired_bootstrap",
    "sensitivity_bootstrap",
    "software_versions",
    "spawn_generators",
    "stream_index",
]


class Analysis(str, Enum):
    """Which axes a bootstrap resamples."""

    GROUP_ONLY = "group_only"
    SEED_ONLY = "seed_only"
    CROSSED = "crossed"


ANALYSIS_ORDER: tuple[Analysis, ...] = (Analysis.GROUP_ONLY, Analysis.SEED_ONLY, Analysis.CROSSED)
#: Resampling unit per track.
GROUP_AXIS: dict[int, str] = {1: "family", 2: "cluster"}


def spawn_generators(protocol: Protocol = DEFAULT_PROTOCOL) -> list[np.random.Generator]:
    """The plan's child generators, in track-major stream order."""
    n_streams = max(protocol.bootstrap_n_streams, len(ANALYSIS_ORDER) * len(protocol.tracks))
    children = np.random.SeedSequence(protocol.bootstrap_entropy).spawn(n_streams)
    return [np.random.Generator(np.random.PCG64(child)) for child in children]


def stream_index(track: int, analysis: Analysis, protocol: Protocol = DEFAULT_PROTOCOL) -> int:
    """Index of the child stream for ``(track, analysis)``."""
    return protocol.tracks.index(track) * len(ANALYSIS_ORDER) + ANALYSIS_ORDER.index(analysis)


def software_versions() -> dict[str, str]:
    """Versions to record with every bootstrap (section 8)."""
    return {"python": platform.python_version(), "numpy": np.__version__}


@dataclass(frozen=True)
class BootstrapStatistic:
    """Percentile interval of one model loss or one paired contrast."""

    name: str
    kind: str
    estimate: float | None
    lower: float | None
    upper: float | None
    n_valid: int
    valid_fraction: float
    suppressed: bool
    reason: str | None


@dataclass(frozen=True)
class BootstrapResult:
    """All statistics of one ``(track, analysis)`` bootstrap."""

    track: int
    analysis: Analysis
    group_axis: str
    weighting: Weighting
    n_draws: int
    n_groups: int
    n_seeds: int
    stream_index: int
    entropy: int
    percentiles: tuple[float, float]
    statistics: tuple[BootstrapStatistic, ...]


def _interval(
    values: FloatArray, estimate: float | None, name: str, kind: str, protocol: Protocol, n_draws: int
) -> BootstrapStatistic:
    finite = values[np.isfinite(values)]
    n_valid = int(finite.size)
    fraction = n_valid / n_draws if n_draws else 0.0
    min_valid = math.ceil(protocol.bootstrap_min_valid_fraction * n_draws - 1e-9)
    if n_valid < max(min_valid, 1):
        return BootstrapStatistic(
            name=name,
            kind=kind,
            estimate=estimate,
            lower=None,
            upper=None,
            n_valid=n_valid,
            valid_fraction=fraction,
            suppressed=True,
            reason=f"only {n_valid} of {n_draws} draws valid (need {min_valid})",
        )
    lo_q, hi_q = (p / 100.0 for p in protocol.bootstrap_percentiles)
    lower, upper = np.quantile(finite, [lo_q, hi_q], method="linear")
    return BootstrapStatistic(
        name=name,
        kind=kind,
        estimate=estimate,
        lower=float(lower),
        upper=float(upper),
        n_valid=n_valid,
        valid_fraction=fraction,
        suppressed=False,
        reason=None,
    )


def _na_statistic(name: str, kind: str, reason: str) -> BootstrapStatistic:
    return BootstrapStatistic(name, kind, None, None, None, 0, 0.0, True, reason)


def paired_bootstrap(
    panel: TrackPanel,
    analysis: Analysis,
    rng: np.random.Generator,
    *,
    group_axis: str,
    weighting: Weighting,
    models: tuple[str, ...],
    contrasts: tuple[tuple[str, str], ...],
    n_draws: int,
    protocol: Protocol = DEFAULT_PROTOCOL,
    stream: int = -1,
    chunk: int = 1000,
) -> BootstrapResult:
    """Run one bootstrap analysis on ``panel`` with generator ``rng``.

    Stochastic models enter only with every scheduled seed present (in
    protocol order) so the run axis pairs across models; others get ``NA``.
    """
    if n_draws < 1:
        raise ValueError(f"n_draws must be >= 1, got {n_draws}")
    if group_axis not in ("family", "cluster"):
        raise ValueError(f"group_axis must be 'family' or 'cluster', got {group_axis!r}")
    if panel.n_rows == 0:
        raise ValueError(f"track {panel.track} panel has no rows")
    group_codes = panel.family if group_axis == "family" else panel.cluster
    _, g_of_row = np.unique(group_codes, return_inverse=True)
    g_of_row = g_of_row.reshape(-1)
    n_groups = int(np.max(g_of_row)) + 1
    w = row_weights(panel.family, panel.cluster, weighting)
    omega = np.bincount(g_of_row, weights=w, minlength=n_groups)
    seeds = protocol.seeds
    n_seeds = len(seeds)

    # Pre-aggregate weighted absolute errors to (group x seed) sums.
    sums: dict[str, FloatArray] = {}
    unusable: dict[str, str] = {}
    for model in dict.fromkeys([*models, *(m for pair in contrasts for m in pair)]):
        runs = panel.runs.get(model)
        if runs is None:
            unusable[model] = f"no complete run for {model}"
            continue
        errors = panel.abs_errors(model)
        if runs.deterministic:
            col = np.bincount(g_of_row, weights=w * errors[0], minlength=n_groups)
            sums[model] = np.repeat(col[:, None], n_seeds, axis=1)
        elif runs.seeds == tuple(seeds):
            sums[model] = np.stack(
                [np.bincount(g_of_row, weights=w * errors[r], minlength=n_groups) for r in range(n_seeds)],
                axis=1,
            )
        else:
            unusable[model] = f"{model} lacks scheduled seeds {list(runs.missing_seeds)}"

    replicates: dict[str, FloatArray] = {m: np.empty(n_draws) for m in sums}
    draw_groups = analysis is not Analysis.SEED_ONLY
    draw_seeds = analysis is not Analysis.GROUP_ONLY
    for start in range(0, n_draws, chunk):
        nb = min(chunk, n_draws - start)
        mult_g = np.ones((nb, n_groups)) if not draw_groups else np.empty((nb, n_groups))
        mult_s = np.ones((nb, n_seeds)) if not draw_seeds else np.empty((nb, n_seeds))
        for b in range(nb):
            if draw_groups:
                mult_g[b] = np.bincount(rng.integers(0, n_groups, size=n_groups), minlength=n_groups)
            if draw_seeds:
                mult_s[b] = np.bincount(rng.integers(0, n_seeds, size=n_seeds), minlength=n_seeds)
        with np.errstate(divide="ignore", invalid="ignore"):
            denom = mult_g @ omega
            for model, table in sums.items():
                per_seed = (mult_g @ table) / denom[:, None]
                replicates[model][start : start + nb] = (per_seed * mult_s).sum(axis=1) / n_seeds

    stats: list[BootstrapStatistic] = []
    point = {m: float(table.sum(axis=0).mean() / omega.sum()) for m, table in sums.items()}
    for model in models:
        if model in sums:
            stats.append(_interval(replicates[model], point[model], model, "model_loss", protocol, n_draws))
        else:
            stats.append(_na_statistic(model, "model_loss", unusable.get(model, "unavailable")))
    for focal, comparator in contrasts:
        name = f"{focal} - {comparator}"
        if focal in sums and comparator in sums:
            values = replicates[focal] - replicates[comparator]
            est = point[focal] - point[comparator]
            stats.append(_interval(values, est, name, "contrast", protocol, n_draws))
        else:
            why = "; ".join(unusable[m] for m in (focal, comparator) if m in unusable)
            stats.append(_na_statistic(name, "contrast", why or "unavailable"))
    return BootstrapResult(
        track=panel.track,
        analysis=analysis,
        group_axis=group_axis,
        weighting=weighting,
        n_draws=n_draws,
        n_groups=n_groups,
        n_seeds=n_seeds,
        stream_index=stream,
        entropy=protocol.bootstrap_entropy,
        percentiles=protocol.bootstrap_percentiles,
        statistics=tuple(stats),
    )


def sensitivity_bootstrap(
    panels: dict[int, TrackPanel],
    protocol: Protocol = DEFAULT_PROTOCOL,
    n_draws: int | None = None,
    models: tuple[str, ...] | None = None,
    contrasts: tuple[tuple[str, str], ...] | None = None,
) -> tuple[BootstrapResult, ...]:
    """All six analyses (2 tracks x group-only/seed-only/crossed) in stream order."""
    n = protocol.bootstrap_draws if n_draws is None else n_draws
    pairs = contrasts or (*protocol.confirmatory_contrasts, *protocol.secondary_contrasts)
    generators = spawn_generators(protocol)
    results: list[BootstrapResult] = []
    for track in protocol.tracks:
        panel = panels.get(track)
        if panel is None or panel.n_rows == 0:
            continue
        names = models or tuple(
            [*protocol.roster, *sorted(m for m in panel.runs if m not in protocol.roster)]
        )
        for analysis in ANALYSIS_ORDER:
            idx = stream_index(track, analysis, protocol)
            results.append(
                paired_bootstrap(
                    panel,
                    analysis,
                    generators[idx],
                    group_axis=GROUP_AXIS.get(track, "family"),
                    weighting=primary_weighting(track),
                    models=names,
                    contrasts=pairs,
                    n_draws=n,
                    protocol=protocol,
                    stream=idx,
                )
            )
    return tuple(results)
