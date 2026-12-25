"""Loading, eligibility checks and panel assembly."""

from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from synthetic import SEEDS, columns_for, default_errors, make_design, make_table

from sap_evaluator.ingest import (
    PREDICTION_COLUMNS,
    EvaluationRoster,
    InputError,
    PredictionTable,
    build_panels,
    read_predictions,
)
from sap_evaluator.protocol import B0_CONST_MEDIAN, B4_POS1D_SEQANN, M1_GRAPH_FULL, ROSTER


def _table_from(cols: dict[str, list[Any]]) -> PredictionTable:
    return PredictionTable.from_columns(cols)


def _drop(cols: dict[str, list[Any]], keep: list[bool]) -> dict[str, list[Any]]:
    return {k: [v for v, ok in zip(vals, keep, strict=True) if ok] for k, vals in cols.items()}


def test_complete_design_is_fully_eligible() -> None:
    panels, report = build_panels(make_table())
    assert report.n_planned == 450
    assert report.n_planned_present == 450
    assert report.n_eligible == 450
    assert report.n_ineligible == report.n_missing == 0
    assert report.n_unplanned_present == 10  # B0: 5 folds x 2 tracks
    assert report.problem_cells == ()
    assert set(panels) == {1, 2}
    for track, panel in panels.items():
        assert panel.n_rows == 60
        for model in ROSTER:
            runs = panel.runs[model]
            assert runs.complete and runs.seeds == SEEDS
            assert runs.predictions.shape == (9, 60)
        b0 = panel.runs[B0_CONST_MEDIAN]
        assert b0.deterministic and b0.n_runs == 1 and b0.complete
        assert panel.track == track


def test_duplicate_prediction_makes_cell_ineligible_and_run_incomplete() -> None:
    cols = columns_for(make_design(), default_errors())
    # Duplicate the first M1 Track 1 record of seed 101.
    i = next(
        j
        for j in range(len(cols["track"]))
        if cols["track"][j] == 1 and cols["model"][j] == M1_GRAPH_FULL and cols["seed"][j] == 101
    )
    for k in cols:
        cols[k].append(cols[k][i])
    panels, report = build_panels(_table_from(cols))
    bad = [c for c in report.problem_cells if c.status == "ineligible"]
    assert len(bad) == 1
    assert bad[0].reasons == ("duplicate_predictions",) and bad[0].n_duplicated_rows == 1
    assert report.n_ineligible == 1 and report.n_eligible == 449
    runs = panels[1].runs[M1_GRAPH_FULL]
    assert 101 in runs.missing_seeds and not runs.complete and runs.n_runs == 8


def test_missing_rows_non_finite_and_missing_cells_are_reported() -> None:
    cols = columns_for(make_design(), default_errors())
    n = len(cols["track"])
    keep = [True] * n
    first_b4 = next(
        j
        for j in range(n)
        if cols["track"][j] == 1 and cols["model"][j] == B4_POS1D_SEQANN and cols["seed"][j] == 103
    )
    keep[first_b4] = False  # missing row
    nan_idx = next(
        j
        for j in range(n)
        if cols["track"][j] == 2 and cols["model"][j] == M1_GRAPH_FULL and cols["seed"][j] == 139
    )
    cols["y_pred"][nan_idx] = math.nan  # non-finite prediction
    for j in range(n):  # drop a whole cell
        if cols["track"][j] == 1 and cols["model"][j] == B4_POS1D_SEQANN and cols["seed"][j] == 107:
            if cols["fold"][j] == 2:
                keep[j] = False
    _, report = build_panels(_table_from(_drop(cols, keep)))
    reasons = {(c.track, c.model, c.seed, c.fold): c.reasons for c in report.problem_cells}
    fold_missing = cols["fold"][first_b4]
    assert reasons[(1, B4_POS1D_SEQANN, 103, fold_missing)] == ("missing_rows",)
    assert reasons[(1, B4_POS1D_SEQANN, 107, 2)] == ("missing_cell",)
    nan_fold = cols["fold"][nan_idx]
    assert reasons[(2, M1_GRAPH_FULL, 139, nan_fold)] == ("non_finite_predictions",)
    assert report.n_missing == 1 and report.n_ineligible == 2


def test_fold_membership_mismatch_against_roster() -> None:
    design = make_design()
    cols = columns_for(design, default_errors(), tracks=(1,))
    roster = EvaluationRoster(
        track=1,
        row_ids=design.row_ids,
        folds=tuple((f + 1) % 5 if i == 0 else f for i, f in enumerate(design.fold1)),
        family_ids=design.family,
        cluster_ids=design.cluster,
    )
    panels, report = build_panels(_table_from(cols), rosters={1: roster})
    # Row 0 is now certified in another fold: every cell of both folds fails.
    reasons = {c.reasons for c in report.problem_cells if c.track == 1}
    assert ("fold_membership_mismatch",) in reasons  # fold 0 cells hold an extra row
    assert ("missing_rows",) in reasons  # fold 1 cells lack it
    assert not panels[1].runs  # no model keeps a complete run


def test_rows_missing_from_every_model_are_caught_by_roster() -> None:
    design = make_design()
    cols = columns_for(design, default_errors(), tracks=(1,))
    keep = [r != "R0000" for r in cols["row_id"]]
    roster = EvaluationRoster(1, design.row_ids, design.fold1, design.family, design.cluster)
    _, with_roster = build_panels(_table_from(_drop(cols, keep)), rosters={1: roster})
    _, without_roster = build_panels(_table_from(_drop(cols, keep)))
    assert with_roster.n_ineligible == 45  # every cell of R0000's fold, 5 models x 9 seeds
    assert without_roster.n_ineligible == 0  # undetectable without a locked roster


def test_conflicting_row_attributes_raise() -> None:
    cols = columns_for(make_design(), default_errors(), tracks=(1,), include_b0=False)
    cols["y_true"][0] = cols["y_true"][0] + 1.0
    with pytest.raises(InputError, match="conflicting y_true"):
        build_panels(_table_from(cols))
    cols = columns_for(make_design(), default_errors(), tracks=(1,), include_b0=False)
    cols["family_id"][0] = "F99"
    with pytest.raises(InputError, match="conflicting family_id"):
        build_panels(_table_from(cols))


def test_roster_reconciliation_flags_count_mismatch() -> None:
    _, report = build_panels(make_table())
    track1 = next(r for r in report.rosters if r.track == 1)
    assert track1.matches_expected is False  # synthetic counts are not 31,139/45/1,253
    assert (track1.n_rows, track1.n_families, track1.n_clusters) == (60, 10, 30)


def test_csv_and_parquet_roundtrip(tmp_path: Path) -> None:
    cols = columns_for(make_design(n_families=5), default_errors(), tracks=(1,))
    csv_path = tmp_path / "oof.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(PREDICTION_COLUMNS)
        writer.writerows(zip(*(cols[c] for c in PREDICTION_COLUMNS), strict=True))
    from_csv = read_predictions(csv_path)
    direct = PredictionTable.from_columns(cols)
    assert from_csv.n_records == direct.n_records
    assert from_csv.row_id.levels == direct.row_id.levels
    np.testing.assert_array_equal(from_csv.row_id.codes, direct.row_id.codes)
    np.testing.assert_allclose(from_csv.y_pred, direct.y_pred)

    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    pq_path = tmp_path / "oof.parquet"
    pq.write_table(pa.table({c: cols[c] for c in PREDICTION_COLUMNS}), str(pq_path))
    from_pq = read_predictions(pq_path)
    np.testing.assert_array_equal(from_pq.model.codes, direct.model.codes)
    np.testing.assert_array_equal(from_pq.seed, direct.seed)
    np.testing.assert_allclose(from_pq.y_true, direct.y_true)


def test_csv_errors(tmp_path: Path) -> None:
    missing_col = tmp_path / "bad.csv"
    missing_col.write_text("track,fold\n1,0\n", encoding="utf-8")
    with pytest.raises(InputError, match="missing column"):
        read_predictions(missing_col)
    with pytest.raises(InputError, match="no such file"):
        read_predictions(tmp_path / "nope.csv")
    bad_int = tmp_path / "bad_int.csv"
    bad_int.write_text(
        ",".join(PREDICTION_COLUMNS) + "\n1,zero,101,M,R,F,C,1,1\n", encoding="utf-8"
    )
    with pytest.raises(InputError, match="fold must be an integer"):
        read_predictions(bad_int)
    na_pred = tmp_path / "na.csv"
    na_pred.write_text(",".join(PREDICTION_COLUMNS) + "\n1,0,101,M,R,F,C,1,NA\n", encoding="utf-8")
    assert math.isnan(float(read_predictions(na_pred).y_pred[0]))


def test_deterministic_model_with_identical_repeated_runs_collapses() -> None:
    design = make_design(n_families=5)
    cols = columns_for(design, default_errors(), tracks=(1,))
    n = len(cols["track"])
    for j in range(n):
        if cols["model"][j] == B0_CONST_MEDIAN:
            for k in cols:
                cols[k].append(cols[k][j] if k != "seed" else 1)
    panels, _ = build_panels(_table_from(cols))
    assert panels[1].runs[B0_CONST_MEDIAN].n_runs == 1
    cols["y_pred"][-1] += 1.0
    with pytest.raises(InputError, match="differing runs"):
        build_panels(_table_from(cols))
