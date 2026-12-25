"""Synthetic 2-track x 5-fold x 9-seed designs with controllable per-run losses.

Each prediction is ``y + sign_i * e_{model, seed}`` with ``sign_i = +/-1``, so
the absolute error of every row of a run equals ``e_{model, seed}``. Every
weighting then gives run loss ``e_{model, seed}`` and paired differences are
known exactly, which lets tests place intervals in any decision region.
"""

from __future__ import annotations

import statistics
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from sap_evaluator.ingest import ModelRuns, PredictionTable, TrackPanel
from sap_evaluator.protocol import (
    B0_CONST_MEDIAN,
    B3_MLP_SUMMARY,
    B4_POS1D_SEQANN,
    DEFAULT_PROTOCOL,
    M1_GRAPH_FULL,
    M2_GRAPH_NOANN,
    M3_GRAPH_NOCROSSEDGE,
)

SEEDS = DEFAULT_PROTOCOL.seeds
FOLDS = DEFAULT_PROTOCOL.folds


@dataclass(frozen=True)
class Design:
    """Rows of a synthetic benchmark with Track 1 and Track 2 fold assignments."""

    row_ids: tuple[str, ...]
    family: tuple[str, ...]
    cluster: tuple[str, ...]
    y: tuple[float, ...]
    fold1: tuple[int, ...]
    fold2: tuple[int, ...]
    sign: tuple[float, ...]

    def folds(self, track: int) -> tuple[int, ...]:
        return self.fold1 if track == 1 else self.fold2


def make_design(
    n_families: int = 10, clusters_per_family: int = 3, rows_per_cluster: int = 2, seed: int = 0
) -> Design:
    """Families ``F00..``; Track 1 fold = family % 5; Track 2 fold = (family + cluster) % 5."""
    rng = np.random.default_rng(seed)
    rows: list[str] = []
    fam: list[str] = []
    clu: list[str] = []
    ys: list[float] = []
    f1: list[int] = []
    f2: list[int] = []
    signs: list[float] = []
    idx = 0
    for f in range(n_families):
        for c in range(clusters_per_family):
            for _ in range(rows_per_cluster):
                rows.append(f"R{idx:04d}")
                fam.append(f"F{f:02d}")
                clu.append(f"C{f:02d}_{c}")
                ys.append(round(float(rng.uniform(5.0, 95.0)), 3))
                f1.append(f % 5)
                f2.append((f + c) % 5)
                signs.append(1.0 if rng.random() < 0.5 else -1.0)
                idx += 1
    return Design(tuple(rows), tuple(fam), tuple(clu), tuple(ys), tuple(f1), tuple(f2), tuple(signs))


def default_errors(focal_shift: Sequence[float] | None = None) -> dict[str, list[float]]:
    """Per-seed absolute errors for the roster; M1 = B4 + ``focal_shift`` (default 0)."""
    wiggle = [0.00, 0.03, -0.02, 0.05, -0.04, 0.01, -0.01, 0.02, -0.03]
    b4 = [2.0 + w for w in wiggle]
    shift = list(focal_shift) if focal_shift is not None else [0.0] * len(SEEDS)
    return {
        B3_MLP_SUMMARY: [3.0 + w for w in wiggle],
        B4_POS1D_SEQANN: b4,
        M2_GRAPH_NOANN: [2.4 - w for w in wiggle],
        M3_GRAPH_NOCROSSEDGE: [2.1 + 0.5 * w for w in wiggle],
        M1_GRAPH_FULL: [b + d for b, d in zip(b4, shift, strict=True)],
    }


def columns_for(
    design: Design,
    errors: Mapping[str, Sequence[float]],
    tracks: Sequence[int] = (1, 2),
    include_b0: bool = True,
) -> dict[str, list[Any]]:
    """Long-format columns for every (track, model, seed, row)."""
    cols: dict[str, list[Any]] = {
        c: []
        for c in (
            "track",
            "fold",
            "seed",
            "model",
            "row_id",
            "family_id",
            "cluster_id",
            "y_true",
            "y_pred",
        )
    }

    def add(track: int, fold: int, seed: int, model: str, i: int, pred: float) -> None:
        cols["track"].append(track)
        cols["fold"].append(fold)
        cols["seed"].append(seed)
        cols["model"].append(model)
        cols["row_id"].append(design.row_ids[i])
        cols["family_id"].append(design.family[i])
        cols["cluster_id"].append(design.cluster[i])
        cols["y_true"].append(design.y[i])
        cols["y_pred"].append(pred)

    n = len(design.row_ids)
    for track in tracks:
        folds = design.folds(track)
        for model, errs in errors.items():
            for s_i, seed in enumerate(SEEDS):
                for i in range(n):
                    add(track, folds[i], seed, model, i, design.y[i] + design.sign[i] * errs[s_i])
        if include_b0:
            for k in FOLDS:
                train = [design.y[i] for i in range(n) if folds[i] != k]
                med = statistics.median(train)
                for i in range(n):
                    if folds[i] == k:
                        add(track, k, 0, B0_CONST_MEDIAN, i, med)
    return cols


def make_table(
    errors: Mapping[str, Sequence[float]] | None = None,
    design: Design | None = None,
    tracks: Sequence[int] = (1, 2),
    include_b0: bool = True,
) -> PredictionTable:
    d = design or make_design()
    return PredictionTable.from_columns(columns_for(d, errors or default_errors(), tracks, include_b0))


def panel_from_errors(
    family: Sequence[str],
    cluster: Sequence[str],
    abs_errors: Mapping[str, Sequence[Sequence[float]]],
    folds: Sequence[int] | None = None,
    track: int = 1,
    seeds: Sequence[int] | None = None,
) -> TrackPanel:
    """A panel whose model ``m`` has run losses given row-wise by ``abs_errors[m]`` (y = 0)."""
    n = len(family)
    families = tuple(sorted(set(family)))
    clusters = tuple(sorted(set(cluster)))
    runs: dict[str, ModelRuns] = {}
    for model, matrix in abs_errors.items():
        mat = np.asarray(matrix, dtype=np.float64)
        run_seeds = tuple(seeds) if seeds is not None else tuple(SEEDS[: mat.shape[0]])
        runs[model] = ModelRuns(
            model=model,
            deterministic=False,
            seeds=run_seeds,
            predictions=mat,
            missing_seeds=(),
        )
    return TrackPanel(
        track=track,
        row_ids=tuple(f"R{i:04d}" for i in range(n)),
        fold=np.asarray(folds if folds is not None else [i % 5 for i in range(n)], dtype=np.int64),
        family=np.asarray([families.index(f) for f in family], dtype=np.int64),
        families=families,
        cluster=np.asarray([clusters.index(c) for c in cluster], dtype=np.int64),
        clusters=clusters,
        y_true=np.zeros(n),
        runs=runs,
    )
