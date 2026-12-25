"""Point estimands per model and track (sections 2, 8 and 9).

Every loss is a *single-run* loss on the pooled out-of-fold rows of one seed,
then averaged over runs; predictions are never averaged across runs (that
would be an ensemble estimand). Weightings:

``family_macro``
    Track 1 primary: equal weight per family, equal weight per row within it,
    ``w_i = 1 / (G n_g)``.
``family_cluster``
    Track 2 primary: equal weight per represented family, then per distinct
    held-out cluster within the family, then per row within the
    family-cluster cell, ``w_i = 1 / (F C_f n_fc)``.
``cluster_macro``
    Equal-cluster sensitivity, ``w_i = 1 / (C n_c)``.
``row``
    Row-weighted sensitivity, ``w_i = 1 / n``.

MedAE is the median absolute error over pooled rows per run (midpoint for
even counts). Spearman uses midranks on pooled rows and within each fold;
undefined coefficients, such as those of a fold-constant predictor like
``B0_ConstMedian``, are ``None`` and serialize as ``"NA"``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum

import numpy as np

from .ingest import TrackPanel
from .protocol import DEFAULT_PROTOCOL, Protocol
from .stats import FloatArray, IntArray, is_constant, spearman

__all__ = [
    "PRIMARY_WEIGHTING",
    "ConcentrationRow",
    "FamilyEffect",
    "FamilyRosterRow",
    "ModelEstimands",
    "RunLoss",
    "SpearmanRun",
    "SpearmanSummary",
    "TrackEstimands",
    "Weighting",
    "concentration",
    "family_effects",
    "model_estimands",
    "row_weights",
    "run_losses",
    "spearman_summary",
    "track_estimands",
]


class Weighting(str, Enum):
    """Row weighting schemes (see module docstring)."""

    FAMILY_MACRO = "family_macro"
    FAMILY_CLUSTER = "family_cluster"
    CLUSTER_MACRO = "cluster_macro"
    ROW = "row"


#: Primary weighting of each track.
PRIMARY_WEIGHTING: dict[int, Weighting] = {1: Weighting.FAMILY_MACRO, 2: Weighting.FAMILY_CLUSTER}


def primary_weighting(track: int) -> Weighting:
    """Primary weighting for ``track`` (family-macro unless Track 2)."""
    return PRIMARY_WEIGHTING.get(track, Weighting.FAMILY_MACRO)


def row_weights(family: IntArray, cluster: IntArray, weighting: Weighting) -> FloatArray:
    """Normalized base row weights ``w_i`` (they sum to one)."""
    n = int(family.size)
    if n == 0:
        raise ValueError("cannot weight an empty row set")
    if cluster.size != n:
        raise ValueError("family and cluster must have the same length")
    if weighting is Weighting.ROW:
        w = np.full(n, 1.0 / n)
    elif weighting is Weighting.FAMILY_MACRO:
        _, inv, cnt = np.unique(family, return_inverse=True, return_counts=True)
        w = 1.0 / (cnt.size * cnt[inv.reshape(-1)])
    elif weighting is Weighting.CLUSTER_MACRO:
        _, inv, cnt = np.unique(cluster, return_inverse=True, return_counts=True)
        w = 1.0 / (cnt.size * cnt[inv.reshape(-1)])
    elif weighting is Weighting.FAMILY_CLUSTER:
        fam_u, fam_inv = np.unique(family, return_inverse=True)
        fam_inv = fam_inv.reshape(-1)
        width = int(np.max(cluster)) + 1
        cell = fam_inv.astype(np.int64) * width + cluster
        cell_u, cell_inv, cell_cnt = np.unique(cell, return_inverse=True, return_counts=True)
        cell_fam = cell_u // width
        clusters_per_family = np.bincount(cell_fam, minlength=fam_u.size)
        w = 1.0 / (fam_u.size * clusters_per_family[fam_inv] * cell_cnt[cell_inv.reshape(-1)])
    else:  # pragma: no cover - exhaustive enum
        raise ValueError(f"unknown weighting {weighting!r}")
    arr: FloatArray = np.asarray(w, dtype=np.float64)
    total = math.fsum(float(v) for v in arr)
    normalized: FloatArray = arr / total
    return normalized


def run_losses(panel: TrackPanel, model: str, weighting: Weighting) -> FloatArray:
    """Weighted MAE of each complete run of ``model``: shape ``(n_runs,)``."""
    w = row_weights(panel.family, panel.cluster, weighting)
    losses: FloatArray = np.asarray(panel.abs_errors(model) @ w, dtype=np.float64)
    return losses


@dataclass(frozen=True)
class ConcentrationRow:
    """Largest group share and ``C_eff = 1 / sum_c w_c^2`` for one weighting and grouping."""

    weighting: Weighting
    grouping: str
    n_groups: int
    largest_group: str
    largest_share: float
    c_eff: float


def concentration(
    weights: FloatArray, groups: IntArray, labels: tuple[str, ...], weighting: Weighting, grouping: str
) -> ConcentrationRow:
    """Concentration diagnostic of section 8 for normalized ``weights`` grouped by ``groups``."""
    present, inv = np.unique(groups, return_inverse=True)
    share = np.bincount(inv.reshape(-1), weights=weights, minlength=present.size)
    top = int(np.argmax(share))
    return ConcentrationRow(
        weighting=weighting,
        grouping=grouping,
        n_groups=int(present.size),
        largest_group=labels[int(present[top])],
        largest_share=float(share[top]),
        c_eff=float(1.0 / np.sum(share**2)),
    )


@dataclass(frozen=True)
class SpearmanRun:
    """Midrank Spearman of one run: pooled and per fold (protocol fold order)."""

    seed: int
    pooled: float | None
    within_fold: tuple[float | None, ...]
    within_fold_mean: float | None
    n_folds_defined: int
    constant_prediction_folds: tuple[int, ...]
    constant_outcome_folds: tuple[int, ...]
    pooled_prediction_constant: bool


@dataclass(frozen=True)
class SpearmanSummary:
    """Spearman across runs. Means are over runs where the quantity is defined."""

    runs: tuple[SpearmanRun, ...]
    pooled_mean: float | None
    n_runs_pooled_defined: int
    within_fold_mean: float | None
    n_runs_within_fold_defined: int
    n_constant_prediction_cases: int


def _mean_or_none(values: list[float]) -> float | None:
    return math.fsum(values) / len(values) if values else None


def spearman_summary(
    panel: TrackPanel, model: str, protocol: Protocol = DEFAULT_PROTOCOL
) -> SpearmanSummary:
    """Pooled and within-fold midrank Spearman for every complete run of ``model``."""
    runs = panel.runs[model]
    folds = [f for f in protocol.folds if np.any(panel.fold == f)]
    fold_rows = {f: np.flatnonzero(panel.fold == f) for f in folds}
    out: list[SpearmanRun] = []
    for r, seed in enumerate(runs.seeds):
        pred = runs.predictions[r]
        within: list[float | None] = []
        const_pred: list[int] = []
        const_out: list[int] = []
        for f in folds:
            rows = fold_rows[f]
            if is_constant(pred[rows]):
                const_pred.append(f)
            if is_constant(panel.y_true[rows]):
                const_out.append(f)
            within.append(spearman(pred[rows], panel.y_true[rows]))
        defined = [v for v in within if v is not None]
        out.append(
            SpearmanRun(
                seed=seed,
                pooled=spearman(pred, panel.y_true),
                within_fold=tuple(within),
                within_fold_mean=_mean_or_none(defined),
                n_folds_defined=len(defined),
                constant_prediction_folds=tuple(const_pred),
                constant_outcome_folds=tuple(const_out),
                pooled_prediction_constant=is_constant(pred),
            )
        )
    pooled = [r.pooled for r in out if r.pooled is not None]
    within_means = [r.within_fold_mean for r in out if r.within_fold_mean is not None]
    return SpearmanSummary(
        runs=tuple(out),
        pooled_mean=_mean_or_none(pooled),
        n_runs_pooled_defined=len(pooled),
        within_fold_mean=_mean_or_none(within_means),
        n_runs_within_fold_defined=len(within_means),
        n_constant_prediction_cases=sum(len(r.constant_prediction_folds) for r in out),
    )


@dataclass(frozen=True)
class RunLoss:
    """Losses of one run under every weighting, plus MedAE."""

    seed: int
    mae: dict[Weighting, float]
    medae: float


@dataclass(frozen=True)
class ModelEstimands:
    """Run-averaged estimands of one model on one track."""

    track: int
    model: str
    deterministic: bool
    n_runs: int
    complete: bool
    missing_seeds: tuple[int, ...]
    primary_weighting: Weighting
    primary_mae: float | None
    mae: dict[Weighting, float | None]
    medae: float | None
    per_run: tuple[RunLoss, ...]
    spearman: SpearmanSummary | None


def model_estimands(
    panel: TrackPanel, model: str, protocol: Protocol = DEFAULT_PROTOCOL
) -> ModelEstimands:
    """All point estimands of ``model`` on ``panel``; ``None`` fields when it has no run."""
    primary = primary_weighting(panel.track)
    runs = panel.runs.get(model)
    if runs is None:
        missing = () if model in protocol.deterministic_models else tuple(protocol.seeds)
        return ModelEstimands(
            track=panel.track,
            model=model,
            deterministic=model in protocol.deterministic_models,
            n_runs=0,
            complete=False,
            missing_seeds=missing,
            primary_weighting=primary,
            primary_mae=None,
            mae={w: None for w in Weighting},
            medae=None,
            per_run=(),
            spearman=None,
        )
    errors = panel.abs_errors(model)
    by_weighting = {
        w: np.asarray(errors @ row_weights(panel.family, panel.cluster, w)) for w in Weighting
    }
    medae = np.median(errors, axis=1)
    per_run = tuple(
        RunLoss(
            seed=seed,
            mae={w: float(by_weighting[w][r]) for w in Weighting},
            medae=float(medae[r]),
        )
        for r, seed in enumerate(runs.seeds)
    )
    mae = {w: float(np.mean(by_weighting[w])) for w in Weighting}
    return ModelEstimands(
        track=panel.track,
        model=model,
        deterministic=runs.deterministic,
        n_runs=runs.n_runs,
        complete=runs.complete,
        missing_seeds=runs.missing_seeds,
        primary_weighting=primary,
        primary_mae=mae[primary],
        mae={w: mae[w] for w in Weighting},
        medae=float(np.mean(medae)),
        per_run=per_run,
        spearman=spearman_summary(panel, model, protocol),
    )


@dataclass(frozen=True)
class FamilyRosterRow:
    """One family of the eligible roster: rows, distinct clusters and folds."""

    family_id: str
    n_rows: int
    n_clusters: int
    n_folds: int


@dataclass(frozen=True)
class TrackEstimands:
    """Point estimands of every model on one track, with weighting diagnostics."""

    track: int
    primary_weighting: Weighting
    n_rows: int
    n_families: int
    n_clusters: int
    models: tuple[ModelEstimands, ...]
    unavailable_models: tuple[str, ...]
    concentration: tuple[ConcentrationRow, ...]
    families: tuple[FamilyRosterRow, ...]


def track_estimands(panel: TrackPanel, protocol: Protocol = DEFAULT_PROTOCOL) -> TrackEstimands:
    """Estimands for the roster models (in roster order), then any other models present."""
    names = list(protocol.roster) + sorted(m for m in panel.runs if m not in protocol.roster)
    models = tuple(model_estimands(panel, m, protocol) for m in names)
    conc: list[ConcentrationRow] = []
    if panel.n_rows:
        for w in Weighting:
            weights = row_weights(panel.family, panel.cluster, w)
            conc.append(concentration(weights, panel.family, panel.families, w, "family"))
            conc.append(concentration(weights, panel.cluster, panel.clusters, w, "cluster"))
    fam_rows: list[FamilyRosterRow] = []
    for code in np.unique(panel.family).tolist():
        rows = panel.family == code
        fam_rows.append(
            FamilyRosterRow(
                family_id=panel.families[code],
                n_rows=int(np.count_nonzero(rows)),
                n_clusters=int(np.unique(panel.cluster[rows]).size),
                n_folds=int(np.unique(panel.fold[rows]).size),
            )
        )
    return TrackEstimands(
        track=panel.track,
        primary_weighting=primary_weighting(panel.track),
        n_rows=panel.n_rows,
        n_families=int(np.unique(panel.family).size),
        n_clusters=int(np.unique(panel.cluster).size),
        models=models,
        unavailable_models=tuple(m.model for m in models if m.n_runs == 0),
        concentration=tuple(conc),
        families=tuple(fam_rows),
    )


@dataclass(frozen=True)
class FamilyEffect:
    """Run-averaged ``focal - comparator`` MAE within one family (rows equally weighted)."""

    family_id: str
    n_rows: int
    focal_mae: float
    comparator_mae: float
    difference: float


def family_effects(
    panel: TrackPanel, focal: str, comparator: str, seed_index: tuple[IntArray, IntArray]
) -> tuple[FamilyEffect, ...]:
    """Per-family effects on the paired runs selected by ``seed_index`` (focal, comparator)."""
    ef = panel.abs_errors(focal)[seed_index[0]]
    ec = panel.abs_errors(comparator)[seed_index[1]]
    out: list[FamilyEffect] = []
    for code in np.unique(panel.family).tolist():
        rows = panel.family == code
        f = float(ef[:, rows].mean())
        c = float(ec[:, rows].mean())
        out.append(
            FamilyEffect(
                family_id=panel.families[code],
                n_rows=int(np.count_nonzero(rows)),
                focal_mae=f,
                comparator_mae=c,
                difference=f - c,
            )
        )
    return tuple(out)
