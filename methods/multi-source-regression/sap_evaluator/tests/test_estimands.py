"""Weightings, run-averaged losses, MedAE, Spearman NA handling and diagnostics."""

from __future__ import annotations

import json

import numpy as np
from numpy.typing import NDArray
import pytest
from synthetic import SEEDS, default_errors, make_table, panel_from_errors

from sap_evaluator.estimands import (
    Weighting,
    model_estimands,
    row_weights,
    run_losses,
    track_estimands,
)
from sap_evaluator.ingest import build_panels
from sap_evaluator.protocol import B0_CONST_MEDIAN, M1_GRAPH_FULL
from sap_evaluator.serialize import dumps


def _codes(labels: list[str]) -> NDArray[np.int64]:
    levels = sorted(set(labels))
    return np.asarray([levels.index(x) for x in labels], dtype=np.int64)


def test_family_macro_weights_give_each_family_equal_mass() -> None:
    fam = _codes(["A", "A", "A", "B"])
    clu = _codes(["c1", "c1", "c2", "c3"])
    w = row_weights(fam, clu, Weighting.FAMILY_MACRO)
    np.testing.assert_allclose(w, [1 / 6, 1 / 6, 1 / 6, 1 / 2])
    np.testing.assert_allclose(row_weights(fam, clu, Weighting.ROW), [0.25] * 4)
    np.testing.assert_allclose(row_weights(fam, clu, Weighting.CLUSTER_MACRO), [1 / 6, 1 / 6, 1 / 3, 1 / 3])


def test_family_cluster_weights_nest_family_cluster_row() -> None:
    # Family A: cluster c1 (2 rows), c2 (1 row); family B: cluster c3 (1 row).
    fam = _codes(["A", "A", "A", "B"])
    clu = _codes(["c1", "c1", "c2", "c3"])
    w = row_weights(fam, clu, Weighting.FAMILY_CLUSTER)
    np.testing.assert_allclose(w, [1 / 8, 1 / 8, 1 / 4, 1 / 2])
    assert w.sum() == pytest.approx(1.0, abs=1e-15)


def test_global_cluster_shared_by_two_families_is_split_into_cells() -> None:
    fam = _codes(["A", "A", "B", "B"])
    clu = _codes(["g", "h", "g", "g"])
    w = row_weights(fam, clu, Weighting.FAMILY_CLUSTER)
    # A: cells (A,g), (A,h) each 1/4; B: one cell (B,g) with two rows of 1/4.
    np.testing.assert_allclose(w, [0.25, 0.25, 0.25, 0.25])
    with pytest.raises(ValueError):
        row_weights(np.zeros(0, np.int64), np.zeros(0, np.int64), Weighting.ROW)


def test_run_losses_average_single_run_losses_not_ensembles() -> None:
    # Two runs whose errors cancel in an ensemble but not per run.
    panel = panel_from_errors(
        ["A", "B"], ["a", "b"], {"m": [[1.0, 3.0], [3.0, 1.0]]}
    )
    np.testing.assert_allclose(run_losses(panel, "m", Weighting.FAMILY_MACRO), [2.0, 2.0])
    est = model_estimands(panel, "m")
    assert est.primary_mae == pytest.approx(2.0)
    assert est.medae == pytest.approx(2.0)


def test_track_estimands_on_synthetic_design() -> None:
    panels, _ = build_panels(make_table())
    errors = default_errors()
    for track, panel in panels.items():
        est = track_estimands(panel)
        assert est.primary_weighting is (Weighting.FAMILY_MACRO if track == 1 else Weighting.FAMILY_CLUSTER)
        by_model = {m.model: m for m in est.models}
        m1 = by_model[M1_GRAPH_FULL]
        assert m1.n_runs == 9 and m1.complete
        expected = float(np.mean(errors[M1_GRAPH_FULL]))
        for w in Weighting:
            assert m1.mae[w] == pytest.approx(expected, abs=1e-12)
        assert m1.medae == pytest.approx(expected, abs=1e-12)
        assert [r.seed for r in m1.per_run] == list(SEEDS)
        assert est.n_families == 10 and est.n_clusters == 30
        fam_conc = next(
            c for c in est.concentration if c.weighting is Weighting.FAMILY_MACRO and c.grouping == "family"
        )
        assert fam_conc.c_eff == pytest.approx(10.0)
        assert fam_conc.largest_share == pytest.approx(0.1)


def test_b0_within_fold_spearman_is_na_not_zero() -> None:
    panels, _ = build_panels(make_table())
    est = model_estimands(panels[1], B0_CONST_MEDIAN)
    sp = est.spearman
    assert sp is not None
    (run,) = sp.runs
    assert run.within_fold == (None,) * 5
    assert run.n_folds_defined == 0 and run.within_fold_mean is None
    assert run.constant_prediction_folds == (0, 1, 2, 3, 4)
    assert sp.within_fold_mean is None and sp.n_runs_within_fold_defined == 0
    assert sp.n_constant_prediction_cases == 5
    payload = json.loads(dumps(sp))
    assert payload["within_fold_mean"] == "NA"
    assert payload["runs"][0]["within_fold"] == ["NA"] * 5
    assert 0.0 not in payload["runs"][0]["within_fold"]
    # The pooled coefficient is defined through between-fold differences.
    assert run.pooled is not None


def test_stochastic_model_spearman_is_defined() -> None:
    panels, _ = build_panels(make_table())
    sp = model_estimands(panels[1], M1_GRAPH_FULL).spearman
    assert sp is not None
    assert sp.n_runs_within_fold_defined == 9
    assert all(r.n_folds_defined == 5 for r in sp.runs)
    assert sp.within_fold_mean is not None and sp.within_fold_mean > 0.9


def test_missing_model_yields_na_estimands() -> None:
    panels, _ = build_panels(make_table(errors={M1_GRAPH_FULL: default_errors()[M1_GRAPH_FULL]}))
    est = track_estimands(panels[1])
    assert "B4_Pos1D_SeqAnn" in est.unavailable_models
    b4 = next(m for m in est.models if m.model == "B4_Pos1D_SeqAnn")
    assert b4.primary_mae is None and b4.n_runs == 0 and b4.spearman is None
    assert json.loads(dumps(b4))["primary_mae"] == "NA"
