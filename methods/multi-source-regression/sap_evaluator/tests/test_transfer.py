"""Benchmark B zero-shot concordance and supervised affine recalibration."""

from __future__ import annotations

import itertools
import json
from typing import Any

import numpy as np
from numpy.typing import NDArray
import pytest

from sap_evaluator.serialize import dumps
from sap_evaluator.stats import median_midpoint
from sap_evaluator.transfer import (
    ExternalPanel,
    assign_calibration_folds,
    calibration_groups,
    fit_l1_affine,
    ndcg_at_k,
    recall_at_k,
    strict_transfer_subset,
    stratum_concordance,
    supervised_calibration_table,
    zero_shot_table,
)


# --------------------------------------------------------------------------- #
# Concordance
# --------------------------------------------------------------------------- #
def test_constant_score_gets_exactly_one_half_on_every_eligible_stratum() -> None:
    y = [1.0, 2.0, 3.0, 10.0, 20.0, 5.0, 5.0]
    strata = ["s1", "s1", "s1", "s2", "s2", "s3", "s3"]
    rows, mean, n_eligible = stratum_concordance(y, [42.0] * 7, strata)
    by = {r.stratum: r for r in rows}
    assert by["s1"].concordance == 0.5 and by["s2"].concordance == 0.5
    assert by["s3"].concordance is None  # no unequal-outcome pair: ineligible, not 0.5
    assert mean == 0.5 and n_eligible == 2
    assert by["s1"].n_unequal_outcome_pairs == 3 and by["s1"].prediction_ties == 3


def test_concordance_perfect_and_reversed_and_within_strata_only() -> None:
    # Strata are ranked internally; between-stratum pairs are ignored.
    y = [1.0, 2.0, 3.0, 100.0, 200.0]
    p = [10.0, 20.0, 30.0, 0.0, 1.0]
    strata = ["a", "a", "a", "b", "b"]
    _, mean, _ = stratum_concordance(y, p, strata)
    assert mean == 1.0
    _, mean_rev, _ = stratum_concordance(y, [-v for v in p], strata)
    assert mean_rev == 0.0


def test_concordance_matches_definition_by_brute_force() -> None:
    rng = np.random.default_rng(9)
    y = rng.integers(0, 4, 25).astype(float)
    p = rng.integers(0, 4, 25).astype(float)
    c = d = t = 0
    for i, j in itertools.combinations(range(25), 2):
        if y[i] == y[j]:
            continue
        sy, sp = np.sign(y[j] - y[i]), np.sign(p[j] - p[i])
        if sp == 0:
            t += 1
        elif sy == sp:
            c += 1
        else:
            d += 1
    (row,), mean, _ = stratum_concordance(y, p, ["h"] * 25)
    assert (row.concordant, row.discordant, row.prediction_ties) == (c, d, t)
    assert mean == pytest.approx((c + 0.5 * t) / (c + d + t))


# --------------------------------------------------------------------------- #
# Retrieval (exploratory)
# --------------------------------------------------------------------------- #
def test_recall_and_ndcg() -> None:
    y = [10.0, 0.0, 5.0, 1.0]
    assert recall_at_k(y, [4.0, 1.0, 3.0, 2.0], 2) == 1.0
    assert recall_at_k(y, [1.0, 4.0, 2.0, 3.0], 2) == 0.0
    assert recall_at_k(y, [7.0] * 4, 2) == pytest.approx(0.5)  # tie-aware expectation
    assert ndcg_at_k(y, [4.0, 1.0, 3.0, 2.0], 2) == pytest.approx(1.0)
    ideal = 10.0 + 5.0 / np.log2(3.0)
    assert ndcg_at_k(y, [7.0] * 4, 2) == pytest.approx((16.0 / 4) * (1.0 + 1.0 / np.log2(3.0)) / ideal)
    assert ndcg_at_k([0.0, 0.0], [1.0, 2.0], 1) is None
    with pytest.raises(ValueError):
        recall_at_k(y, y, 0)
    with pytest.raises(ValueError):
        ndcg_at_k([-1.0, 2.0], [1.0, 2.0], 1)


# --------------------------------------------------------------------------- #
# Zero-shot table
# --------------------------------------------------------------------------- #
def _external(n_rows: int = 30, keys: bool = True) -> ExternalPanel:
    rng = np.random.default_rng(2)
    y = rng.uniform(0, 100, n_rows).round(2)
    cols: dict[str, list[Any]] = {
        c: []
        for c in ("model", "fold", "seed", "row_id", "stratum", "y_true", "y_pred", "family_id", "item_id", "cluster_id")
    }
    def linear(v: float, s: float) -> float:
        return 0.5 * v + 10.0 + s

    def constant(v: float, s: float) -> float:
        return 30.0

    for model, fn in (("M1_Graph_Full", linear), ("B4_Pos1D_SeqAnn", constant)):
        for fold in range(2):
            for seed in (101, 103):
                for i in range(n_rows):
                    cols["model"].append(model)
                    cols["fold"].append(fold)
                    cols["seed"].append(seed)
                    cols["row_id"].append(f"b{i:03d}")
                    cols["stratum"].append(f"h{i % 3}")
                    cols["y_true"].append(float(y[i]))
                    cols["y_pred"].append(float(fn(float(y[i]), 0.01 * fold)))
                    cols["family_id"].append(f"fam{i % 6}")
                    cols["item_id"].append(f"it{i}")
                    cols["cluster_id"].append(f"cl{i % 6}")
    if not keys:
        for c in ("family_id", "item_id", "cluster_id"):
            del cols[c]
    return ExternalPanel.from_columns(cols)


def test_zero_shot_table_averages_fits_and_handles_constant_scores() -> None:
    panel = _external()
    table = zero_shot_table(panel, ks=(3,))
    assert table.table == "zero_shot_transfer" and table.retrieval_exploratory
    by = {r.model: r for r in table.models}
    m1, b4 = by["M1_Graph_Full"], by["B4_Pos1D_SeqAnn"]
    assert m1.n_fits == b4.n_fits == 4
    assert m1.concordance == pytest.approx(1.0) and m1.kendall_tau_b == pytest.approx(1.0)
    assert b4.concordance == 0.5
    assert b4.kendall_tau_b is None and b4.spearman is None and b4.n_fits_tau_defined == 0
    assert m1.recall_at_k[3] == pytest.approx(1.0)
    payload = json.loads(dumps(table))
    b4_json = next(r for r in payload["models"] if r["model"] == "B4_Pos1D_SeqAnn")
    assert b4_json["kendall_tau_b"] == "NA" and b4_json["spearman"] == "NA"
    assert table.n_eligible_strata == 3 and sum(s.n_rows for s in table.strata) == 30


def test_external_panel_rejects_incomplete_fit() -> None:
    cols: dict[str, list[Any]] = {
        "model": ["m", "m", "m"],
        "fold": [0, 0, 1],
        "seed": [1, 1, 1],
        "row_id": ["a", "b", "a"],
        "stratum": ["h", "h", "h"],
        "y_true": [1.0, 2.0, 1.0],
        "y_pred": [1.0, 2.0, 1.0],
    }
    with pytest.raises(ValueError, match="exactly once"):
        ExternalPanel.from_columns(cols)


# --------------------------------------------------------------------------- #
# Affine recalibration
# --------------------------------------------------------------------------- #
def _brute_affine(y: NDArray[np.float64], p: NDArray[np.float64]) -> tuple[float, float]:
    """Smallest optimal slope over candidate breakpoints (and 0), with its objective."""
    slopes = {0.0}
    for i, j in itertools.combinations(range(y.size), 2):
        if p[i] != p[j]:
            s = (y[i] - y[j]) / (p[i] - p[j])
            if s >= 0:
                slopes.add(float(s))

    def obj(b: float) -> float:
        r = y - b * p
        return float(np.abs(r - np.median(r)).sum())

    values = {b: obj(b) for b in slopes}
    best = min(values.values())
    smallest = min(b for b, v in values.items() if v <= best + 1e-9)
    return smallest, best


@pytest.mark.parametrize("seed", range(12))
def test_l1_affine_matches_brute_force(seed: int) -> None:
    rng = np.random.default_rng(seed)
    n = int(rng.integers(2, 14))
    p = rng.integers(0, 6, n).astype(float)
    y = (rng.uniform(-1, 3) * p + rng.normal(0, 2, n)).round(1)
    fit = fit_l1_affine(y, p)
    b_ref, obj_ref = _brute_affine(y, p)
    assert fit.slope >= 0.0
    assert fit.objective == pytest.approx(obj_ref, abs=1e-8)
    assert fit.slope == pytest.approx(b_ref, abs=1e-8)
    assert fit.intercept == pytest.approx(median_midpoint(y - fit.slope * p), abs=1e-12)


def test_l1_affine_recovers_exact_line_and_enforces_nonnegative_slope() -> None:
    p = np.arange(10.0)
    fit = fit_l1_affine(3.0 + 2.0 * p, p)
    assert fit.slope == pytest.approx(2.0, abs=1e-12) and fit.intercept == pytest.approx(3.0, abs=1e-12)
    decreasing = fit_l1_affine(50.0 - 4.0 * p, p)
    assert decreasing.slope == 0.0
    assert decreasing.intercept == median_midpoint(50.0 - 4.0 * p)
    constant = fit_l1_affine(np.array([1.0, 5.0, 9.0, 11.0]), np.full(4, 7.0))
    assert constant.slope == 0.0 and constant.intercept == 7.0
    with pytest.raises(ValueError):
        fit_l1_affine([], [])


def test_calibration_groups_and_greedy_folds() -> None:
    rows = ["r1", "r2", "r3", "r4", "r5", "r6"]
    fam = ["A", "A", "B", "C", "D", "E"]
    item = ["i1", "i2", "i3", "i3", "i5", "i6"]
    clu = ["c1", "c2", "c3", "c4", "c5", "c5"]
    groups = calibration_groups(rows, fam, item, clu)
    assert groups == ("r1", "r1", "r3", "r3", "r5", "r5")
    folds, n_used = assign_calibration_folds(groups, 5)
    assert n_used == 3
    # Sizes tie at 2: canonical order r1, r3, r5 -> folds 0, 1, 2.
    assert folds == (0, 0, 1, 1, 2, 2)
    folds2, _ = assign_calibration_folds(["g1", "g1", "g1", "g2", "g3", "g4"], 2)
    assert folds2 == (0, 0, 0, 1, 1, 1)


def test_supervised_calibration_table_reports_gains() -> None:
    panel = _external()
    table = supervised_calibration_table(panel)
    assert table.table == "supervised_target_calibration" and table.status == "OK"
    assert table.n_groups == 6 and table.n_folds == 5
    by = {r.model: r for r in table.models}
    m1 = by["M1_Graph_Full"]
    # p = 0.5 y + 10 + s: the affine fit inverts it almost exactly on held-out rows.
    assert m1.mae_affine < 1e-6
    assert m1.g_calibration == pytest.approx(m1.mae_identity - m1.mae_affine)
    assert m1.g_predictive == pytest.approx(m1.mae_median - m1.mae_affine)
    assert m1.g_calibration > 10 and m1.g_predictive > 10
    assert m1.mean_affine_slope == pytest.approx(2.0, abs=1e-6)
    b4 = by["B4_Pos1D_SeqAnn"]
    # A constant score: slope 0 and the affine fit equals the median comparator.
    assert all(f.affine_slope == 0.0 for f in b4.folds)
    assert b4.g_predictive == pytest.approx(0.0, abs=1e-12)
    assert len(m1.folds) == 4 * 5


def test_calibration_omitted_without_group_keys() -> None:
    table = supervised_calibration_table(_external(keys=False))
    assert table.status == "OMITTED" and table.models == ()
    assert table.reason is not None and "cannot be verified" in table.reason


def test_strict_transfer_subset() -> None:
    sub = strict_transfer_subset(
        row_ids=["b1", "b2", "b3", "b4", "b5"],
        family_ids=["Fa", "Fx", "Fy", None, "Fz"],
        item_ids=["i1", "iA", "i3", "i4", "i5"],
        sequences=["Q" * 20, "R" * 20, "A" * 16, "S" * 20, "T" * 20],
        a_families={"Fa"},
        a_items={"iA"},
        a_sequences={"A" * 30},
    )
    assert sub.retained_row_ids == ("b5",)
    assert sub.n_shared_family == 1 and sub.n_shared_exact_item == 1 and sub.n_shared_15gram == 1
    assert sub.n_unknown_provenance == 1 and sub.claim_supported
