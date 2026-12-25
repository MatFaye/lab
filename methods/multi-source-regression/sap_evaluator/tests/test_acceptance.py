"""Exact numerical acceptance fixtures for the follow-up pass.

Each test pins a hand-computed value: weighting sign reversal, rejection of
bad keys before scoring, permutation invariance, boundary contact, zero SD,
NA Spearman, stratum concordance, L1 calibration tie-breaks, the cycle space
and effective resistance of ``G_FC``, the unavoidable purge bound and the
Track 2 family-support check.
"""

from __future__ import annotations

import json
import math
from typing import Any

import numpy as np
import pytest
from synthetic import columns_for, default_errors, make_design, make_table, panel_from_errors

import sap_evaluator.pipeline as pipeline_module
from sap_evaluator.certificates import FoldSplit, RowAttributes, certify_splits
from sap_evaluator.estimands import Weighting, track_estimands
from sap_evaluator.graph import cycle_space, cycle_space_by_stratum, family_effective_resistance
from sap_evaluator.inference import Region, classify_region, paired_contrast, paired_t_interval
from sap_evaluator.ingest import InputError, PredictionTable, build_panels
from sap_evaluator.pipeline import evaluate
from sap_evaluator.protocol import B0_CONST_MEDIAN, B4_POS1D_SEQANN, M1_GRAPH_FULL
from sap_evaluator.serialize import NA, dumps, to_jsonable
from sap_evaluator.transfer import (
    fit_constant,
    fit_l1_affine,
    fit_shift,
    pooled_stratum_concordance,
    stratum_concordance,
    zero_shot_fit,
)


# --------------------------------------------------------------------------- #
# (1) Sign reversal between row and family-macro weighting
# --------------------------------------------------------------------------- #
def test_sign_reversal_row_vs_family_macro() -> None:
    # Family A: reference 2,2,2 vs candidate 3,3,3; family B: reference 2 vs candidate 0.
    family = ["A", "A", "A", "B"]
    cluster = ["a1", "a2", "a3", "b1"]
    reference = [[2.0, 2.0, 2.0, 2.0]] * 9
    candidate = [[3.0, 3.0, 3.0, 0.0]] * 9
    panel = panel_from_errors(
        family, cluster, {M1_GRAPH_FULL: candidate, B4_POS1D_SEQANN: reference}
    )
    row = paired_contrast(panel, M1_GRAPH_FULL, B4_POS1D_SEQANN, weighting=Weighting.ROW)
    macro = paired_contrast(panel, M1_GRAPH_FULL, B4_POS1D_SEQANN, weighting=Weighting.FAMILY_MACRO)
    assert row.interval.mean_difference == 0.25  # 9/4 - 2
    assert macro.interval.mean_difference == -0.50  # (3 + 0)/2 - 2
    est = {m.model: m for m in track_estimands(panel).models if m.n_runs}
    assert est[M1_GRAPH_FULL].mae[Weighting.ROW] == 2.25
    assert est[M1_GRAPH_FULL].mae[Weighting.FAMILY_MACRO] == 1.5
    assert est[B4_POS1D_SEQANN].primary_mae == 2.0


# --------------------------------------------------------------------------- #
# (2) Keys, permutation invariance, boundaries, zero SD, NA Spearman
# --------------------------------------------------------------------------- #
def _records(cols: dict[str, list[Any]]) -> list[dict[str, Any]]:
    keys = list(cols)
    return [dict(zip(keys, values, strict=True)) for values in zip(*cols.values(), strict=True)]


def _table_from_records(records: list[dict[str, Any]]) -> PredictionTable:
    return PredictionTable.from_columns({k: [r[k] for r in records] for k in records[0]})


def test_duplicate_key_rejected_before_scoring(monkeypatch: pytest.MonkeyPatch) -> None:
    records = _records(columns_for(make_design(), default_errors()))
    target = next(i for i, r in enumerate(records) if r["model"] == M1_GRAPH_FULL)
    duplicated = _table_from_records([*records, dict(records[target])])

    def must_not_score(*_: Any, **__: Any) -> Any:
        raise AssertionError("scoring started despite a duplicate key")

    monkeypatch.setattr(pipeline_module, "track_estimands", must_not_score)
    with pytest.raises(InputError, match="1 cell"):
        evaluate(duplicated, run_bootstrap=False, strict=True)
    with pytest.raises(InputError, match="1 duplicated, 0 missing"):
        build_panels(duplicated, strict=True)


def test_missing_key_rejected_and_lenient_mode_blocks_the_contrast() -> None:
    records = _records(columns_for(make_design(), default_errors()))
    drop = next(
        i for i, r in enumerate(records) if r["model"] == M1_GRAPH_FULL and r["track"] == 1
    )
    table = _table_from_records(records[:drop] + records[drop + 1 :])
    with pytest.raises(InputError, match="0 duplicated, 1 missing"):
        build_panels(table, strict=True)
    # Lenient: the section 11 rule excludes the cell, so M1 loses that run.
    report = evaluate(table, run_bootstrap=False)
    assert report.eligibility.n_ineligible == 1
    assert report.eligibility.problem_cells[0].reasons == ("missing_rows",)
    assert report.confirmatory is not None
    assert not report.confirmatory.analyses[0].contrast.evaluable
    assert report.confirmatory.joint.status == "BLOCKED"


def test_report_is_invariant_to_record_order() -> None:
    records = _records(columns_for(make_design(), default_errors([-0.3] * 9)))
    order = np.random.default_rng(7).permutation(len(records))
    shuffled = _table_from_records([records[i] for i in order.tolist()])
    original = _table_from_records(records)
    a = dumps(evaluate(original, n_bootstrap=300))
    b = dumps(evaluate(shuffled, n_bootstrap=300))
    assert a == b


@pytest.mark.parametrize(
    ("lower", "upper"),
    [(-0.9, -0.5), (-0.5, -0.1), (-0.5, 0.5), (0.1, 0.5), (0.5, 0.9), (-0.5, -0.5)],
)
def test_exact_margin_contact_is_inconclusive(lower: float, upper: float) -> None:
    assert classify_region(lower, upper, 0.5) is Region.INCONCLUSIVE


def test_strict_interior_regions() -> None:
    assert classify_region(-0.9, -0.5000001, 0.5) is Region.MATERIAL_SUPERIORITY
    assert classify_region(-0.4999999, 0.4999999, 0.5) is Region.PRACTICAL_EQUIVALENCE
    assert classify_region(0.5000001, 0.9, 0.5) is Region.MATERIAL_INFERIORITY


def test_zero_sd_is_not_evaluable() -> None:
    iv = paired_t_interval(np.full(9, -0.7))
    assert iv.mean_difference == pytest.approx(-0.7)
    assert iv.sd == 0.0
    assert not iv.evaluable
    assert iv.region is None
    assert iv.lower is None and iv.upper is None
    assert "SD is zero" in str(iv.reason)


def test_constant_b0_within_fold_spearman_serializes_as_na() -> None:
    report = evaluate(make_table(), run_bootstrap=False)
    payload = json.loads(dumps(report))
    for track in payload["estimands"]:
        (b0,) = [m for m in track["models"] if m["model"] == B0_CONST_MEDIAN]
        sp = b0["spearman"]
        assert sp["within_fold_mean"] == NA
        assert all(v == NA for run in sp["runs"] for v in run["within_fold"])
        assert sp["n_constant_prediction_cases"] == 5


# --------------------------------------------------------------------------- #
# (3) Stratum concordance A_h
# --------------------------------------------------------------------------- #
AH_Y = [0, 0, 1, 2, 0, 1, 1, 1]
AH_P = [1, 3, 2, 3, 2, 2, 0, 1]
AH_STRATA = ["S1"] * 4 + ["S2"] * 2 + ["S3"] * 2


def test_stratum_concordance_fixture() -> None:
    rows, mean, n_eligible = stratum_concordance(AH_Y, AH_P, AH_STRATA)
    s1, s2, s3 = rows
    assert (s1.concordant, s1.discordant, s1.prediction_ties) == (3, 1, 1)
    assert s1.concordance == 0.70
    assert s2.concordance == 0.50
    assert s3.concordance is None and s3.n_unequal_outcome_pairs == 0
    assert (mean, n_eligible) == (0.60, 2)
    pooled = pooled_stratum_concordance(rows)
    assert pooled == 2 / 3
    assert pooled != mean
    fit = zero_shot_fit(
        "M1", (0, 101), np.asarray(AH_Y, dtype=float), np.asarray(AH_P, dtype=float), AH_STRATA
    )
    assert fit.concordance == 0.60
    assert fit.concordance_pooled_pairs == 2 / 3
    assert to_jsonable(fit)["strata"][2]["concordance"] == NA


def test_constant_predictor_concordance_is_one_half() -> None:
    _, mean, _ = stratum_concordance([0, 1, 2, 3], [5.0] * 4, ["h"] * 4)
    assert mean == 0.5


# --------------------------------------------------------------------------- #
# (4) L1 shift-only, constant and affine calibration
# --------------------------------------------------------------------------- #
def test_shift_and_constant_use_the_midpoint_median() -> None:
    assert fit_shift([0.0, 10.0], [0.0, 0.0]) == 5.0
    assert fit_shift([1.0, 11.0], [1.0, 1.0]) == 5.0
    assert fit_constant([0.0, 10.0]) == 5.0
    assert fit_constant([3.0, 1.0, 2.0]) == 2.0
    with pytest.raises(ValueError):
        fit_shift([1.0], [math.nan])


def test_affine_with_constant_predictions_uses_midpoint_intercept() -> None:
    fit = fit_l1_affine([0.0, 10.0], [0.0, 0.0])
    assert (fit.slope, fit.intercept, fit.objective) == (0.0, 5.0, 10.0)


def test_affine_lexicographic_fixture() -> None:
    p = [0.0, 1.0, 2.0, 3.0]
    y = [2.0, 2.0, 4.0, 8.0]
    fit = fit_l1_affine(y, p)
    assert (fit.slope, fit.intercept, fit.objective) == (1.0, 2.0, 4.0)

    def best_loss(b: float) -> float:
        r = np.asarray(y) - b * np.asarray(p)
        a = float(np.median(r))
        return float(np.abs(r - a).sum())

    # Flat optimum on b in [1, 3]; the smallest optimal slope is chosen.
    assert [best_loss(b) for b in (1.0, 2.0, 3.0)] == [4.0, 4.0, 4.0]
    assert best_loss(0.999) > 4.0 and best_loss(3.001) > 4.0


# --------------------------------------------------------------------------- #
# (5) Cycle space and effective resistance
# --------------------------------------------------------------------------- #
def test_cycle_space_counts() -> None:
    k22 = cycle_space(["F1", "F1", "F2", "F2"], ["C1", "C2", "C1", "C2"])
    assert (k22.n_edges, k22.n_left, k22.n_right, k22.n_components, k22.q) == (4, 2, 2, 1, 1)
    assert k22.q_simple == 1 and not k22.is_forest
    repeated = cycle_space(["F1", "F1", "F2"], ["C1", "C1", "C1"])
    assert (repeated.n_edges, repeated.q, repeated.n_distinct_edges, repeated.q_simple) == (
        3,
        1,
        2,
        0,
    )
    forest = cycle_space(["F1", "F2"], ["C1", "C2"])
    assert (forest.n_components, forest.q) == (2, 0)
    # A family and a cluster with the same label stay distinct vertices.
    same_label = cycle_space(["X"], ["X"])
    assert (same_label.n_left, same_label.n_right, same_label.q) == (1, 1, 0)
    by = cycle_space_by_stratum(["F1", "F1", "F2", "F2"], ["C1", "C2", "C1", "C2"], [1, 1, 2, 2])
    assert [(c.stratum, c.n_edges, c.q) for c in by] == [("1", 2, 0), ("2", 2, 0)]


def test_family_effective_resistance() -> None:
    # F1 - C1 - F2: series of two unit conductances.
    assert family_effective_resistance(["F1", "F2"], ["C1", "C1"]).get("F1", "F2") == (
        pytest.approx(2.0)
    )
    # Two rows on F1 - C1 conduct 2: 1/2 + 1.
    assert family_effective_resistance(["F1", "F1", "F2"], ["C1", "C1", "C1"]).get(
        "F1", "F2"
    ) == pytest.approx(1.5)
    # Two disjoint length-2 paths in parallel: 2 || 2 = 1.
    res = family_effective_resistance(
        ["F1", "F1", "F2", "F2", "F3"], ["C1", "C2", "C1", "C2", "C9"]
    )
    assert res.get("F1", "F2") == pytest.approx(1.0)
    assert res.get("F1", "F3") is None
    assert res.get("F2", "F2") == 0.0


# --------------------------------------------------------------------------- #
# Unavoidable purge P_min and Track 2 family support
# --------------------------------------------------------------------------- #
def _attrs(rows: dict[str, tuple[str, str]]) -> RowAttributes:
    ids = tuple(sorted(rows))
    return RowAttributes(
        row_ids=ids,
        family_ids=tuple(rows[r][0] for r in ids),
        cluster_ids=tuple(rows[r][1] for r in ids),
    )


# Cluster X has 2 rows in family A (fold 0) and 1 in family B (fold 1): n_X = 3, r_X = 2.
PURGE_ROWS = {
    "a1": ("A", "X"),
    "a2": ("A", "X"),
    "a3": ("A", "Y"),
    "b1": ("B", "X"),
    "b2": ("B", "Z"),
    "c1": ("C", "W"),
}


def _track1_splits(purge: bool) -> list[FoldSplit]:
    fold_rows = {0: ("a1", "a2", "a3"), 1: ("b1", "b2"), 2: ("c1",)}
    forced = {0: {"b1"}, 1: {"a1", "a2"}, 2: set()}
    out = []
    for k, test in fold_rows.items():
        rest = set(PURGE_ROWS) - set(test)
        purged = {r: "shared_cluster" for r in forced[k]} if purge else {}
        out.append(
            FoldSplit(
                track=1,
                fold=k,
                train=frozenset(rest - set(purged)),
                validation=frozenset(),
                test=test,
                purged=purged,
            )
        )
    return out


def test_unavoidable_purge_bound_matches_formula() -> None:
    bundle = certify_splits(_attrs(PURGE_ROWS), _track1_splits(purge=True))
    (bound,) = bundle.purge_bounds
    assert bound.p_min == 3  # n_X (r_X - 1) = 3 * 1
    assert bound.p_min_by_fold == {0: 1, 1: 2, 2: 0}
    assert bound.sum_p_min_by_fold == 3 and bound.bound_identity_holds
    assert bound.n_purged_total == 3 and bound.n_purge_excess_total == 0
    assert bound.meets_lower_bound
    assert (bound.n_clusters_tested_in_several_folds, bound.max_folds_per_cluster) == (1, 2)
    assert [c.p_min_fold for c in bundle.certificates] == [1, 2, 0]
    assert all(c.n_purge_excess == 0 for c in bundle.certificates)
    assert {c.status for c in bundle.certificates} == {"UNVERIFIED"}  # no items/sequences


def test_missing_purge_falls_below_the_bound_and_fails() -> None:
    bundle = certify_splits(_attrs(PURGE_ROWS), _track1_splits(purge=False))
    (bound,) = bundle.purge_bounds
    assert bound.p_min == 3 and bound.n_purged_total == 0
    assert bound.n_purge_excess_total == -3 and not bound.meets_lower_bound
    statuses = {c.fold: c.status for c in bundle.certificates}
    assert statuses[0] == statuses[1] == "FAIL"
    assert bundle.certificates[0].fit_scope_checks["global_clusters_disjoint"] is False


def test_track2_family_with_one_cluster_is_flagged() -> None:
    rows = {
        "a1": ("A", "A1"),
        "a2": ("A", "A2"),
        "b1": ("B", "B1"),
        "b2": ("B", "B1"),  # family B touches only one cluster: degree 1
    }
    splits = [
        FoldSplit(2, 0, frozenset({"a2"}), frozenset(), ("a1", "b1", "b2")),
        FoldSplit(2, 1, frozenset({"a1", "b1", "b2"}), frozenset(), ("a2",)),
    ]
    bundle = certify_splits(_attrs(rows), splits)
    (support,) = bundle.family_support
    assert support.low_degree_families == ("B",)
    assert support.low_degree_test_families == ("B",)
    assert support.zero_fit_families == ((0, "B"),)
    assert not support.passes
    first = bundle.certificates[0]
    assert first.fit_scope_checks["test_families_degree_ge_2"] is False
    assert first.fit_scope_checks["test_families_supported_by_fit"] is False
    assert first.n_test_families_degree_lt_2 == 1
    assert first.status == "FAIL"
    assert bundle.certificates[1].fit_scope_checks["test_families_degree_ge_2"] is True


def test_certificate_bundle_reports_cycle_space_per_track() -> None:
    bundle = certify_splits(_attrs(PURGE_ROWS), _track1_splits(purge=True))
    strata = {c.stratum: c for c in bundle.cycle_spaces}
    assert set(strata) == {"all_rows", "track1_roster"}
    allc = strata["all_rows"]
    # Edges 6; families A, B, C; clusters X, Y, Z, W; components {A,B,X,Y,Z} and {C,W}.
    assert (allc.n_edges, allc.n_left, allc.n_right, allc.n_components, allc.q) == (6, 3, 4, 2, 1)
    assert bundle.census.cycle_space == allc
    assert [c.q for c in bundle.census.components] == [1, 0]
