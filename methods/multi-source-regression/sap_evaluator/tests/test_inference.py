"""Paired t intervals, the four-region rule, joint verdicts and deletion tables."""

from __future__ import annotations

import json
import statistics
from typing import Any

import numpy as np
import pytest
from synthetic import SEEDS, columns_for, default_errors, make_design, make_table, panel_from_errors

from sap_evaluator.estimands import Weighting
from sap_evaluator.inference import (
    Region,
    analyze_contrast,
    bonferroni_t_critical,
    classify_region,
    confirmatory_report,
    joint_verdict,
    paired_contrast,
    paired_t_interval,
)
from sap_evaluator.ingest import PredictionTable, TrackPanel, build_panels
from sap_evaluator.protocol import (
    B0_CONST_MEDIAN,
    B4_POS1D_SEQANN,
    M1_GRAPH_FULL,
    M3_GRAPH_NOCROSSEDGE,
    T_CRIT_REFERENCE,
)
from sap_evaluator.serialize import dumps
from sap_evaluator.stats import student_t_ppf

SUPERIORITY = [-1.0, -1.1, -0.9, -1.05, -0.95, -1.0, -1.02, -0.98, -1.0]
EQUIVALENCE = [0.0, 0.05, -0.05, 0.02, -0.02, 0.01, -0.01, 0.03, -0.03]
INFERIORITY = [1.0, 1.1, 0.9, 1.05, 0.95, 1.0, 1.02, 0.98, 1.0]
INCONCLUSIVE = [-0.2, -0.8, -0.3, -0.7, -0.4, -0.6, -0.25, -0.75, -0.5]


def _track1(shift: list[float], m3_like_b4: bool = False) -> TrackPanel:
    errors = default_errors(shift)
    if m3_like_b4:
        errors[M3_GRAPH_NOCROSSEDGE] = list(errors[B4_POS1D_SEQANN])
    panels, _ = build_panels(make_table(errors, tracks=(1,)))
    return panels[1]


# --------------------------------------------------------------------------- #
# Decision regions
# --------------------------------------------------------------------------- #
def test_classify_region_strict_inequalities_and_boundary_contact() -> None:
    assert classify_region(-1.2, -0.51) is Region.MATERIAL_SUPERIORITY
    assert classify_region(-0.49, 0.49) is Region.PRACTICAL_EQUIVALENCE
    assert classify_region(0.51, 1.3) is Region.MATERIAL_INFERIORITY
    # Contact with either boundary is inconclusive.
    assert classify_region(-1.0, -0.5) is Region.INCONCLUSIVE
    assert classify_region(-0.5, 0.2) is Region.INCONCLUSIVE
    assert classify_region(-0.2, 0.5) is Region.INCONCLUSIVE
    assert classify_region(0.5, 0.9) is Region.INCONCLUSIVE
    assert classify_region(-0.9, 0.1) is Region.INCONCLUSIVE
    assert classify_region(-0.3, 0.8) is Region.INCONCLUSIVE
    # Statistically below zero can still be practical equivalence.
    assert classify_region(-0.45, -0.05) is Region.PRACTICAL_EQUIVALENCE
    with pytest.raises(ValueError):
        classify_region(0.2, -0.2)
    with pytest.raises(ValueError):
        classify_region(float("nan"), 0.1)


def test_bonferroni_critical_value() -> None:
    assert bonferroni_t_critical(9) == pytest.approx(T_CRIT_REFERENCE, abs=5e-9)
    assert bonferroni_t_critical(8) == pytest.approx(student_t_ppf(0.9875, 7), abs=0)
    with pytest.raises(ValueError):
        bonferroni_t_critical(1)


@pytest.mark.parametrize(
    ("shift", "region"),
    [
        (SUPERIORITY, Region.MATERIAL_SUPERIORITY),
        (EQUIVALENCE, Region.PRACTICAL_EQUIVALENCE),
        (INFERIORITY, Region.MATERIAL_INFERIORITY),
        (INCONCLUSIVE, Region.INCONCLUSIVE),
    ],
)
def test_all_four_regions_from_synthetic_runs(shift: list[float], region: Region) -> None:
    panel = _track1(shift)
    c = paired_contrast(panel, M1_GRAPH_FULL, B4_POS1D_SEQANN)
    assert c.evaluable and c.region is region
    assert c.weighting is Weighting.FAMILY_MACRO
    assert c.seeds == SEEDS
    np.testing.assert_allclose(c.differences, shift, atol=1e-12)
    mean = statistics.fmean(shift)
    sd = statistics.stdev(shift)
    t = student_t_ppf(0.9875, 8)
    iv = c.interval
    assert iv.mean_difference == pytest.approx(mean, abs=1e-12)
    assert iv.sd == pytest.approx(sd, abs=1e-12)
    assert iv.df == 8 and iv.t_critical == pytest.approx(t, abs=0)
    assert iv.lower == pytest.approx(mean - t * sd / 3.0, abs=1e-12)
    assert iv.upper == pytest.approx(mean + t * sd / 3.0, abs=1e-12)
    assert c.level == 0.975


def test_sign_convention_negative_favors_m1() -> None:
    c = paired_contrast(_track1(SUPERIORITY), M1_GRAPH_FULL, B4_POS1D_SEQANN)
    assert c.focal_mean_loss is not None and c.comparator_mean_loss is not None
    assert c.focal_mean_loss < c.comparator_mean_loss
    assert c.interval.mean_difference is not None and c.interval.mean_difference < 0
    assert c.excludes_zero is True


def test_zero_sd_is_non_evaluable_never_equivalence() -> None:
    stats = paired_t_interval(np.full(9, 0.0))
    assert not stats.evaluable and stats.region is None
    assert stats.reason is not None and "degenerate" in stats.reason
    n = 6
    fam = ["A", "A", "B", "B", "C", "C"]
    clu = ["a", "b", "c", "d", "e", "f"]
    panel = panel_from_errors(
        fam,
        clu,
        {"focal": [[1.0] * n] * 9, "comparator": [[1.0] * n] * 9},
    )
    c = paired_contrast(panel, "focal", "comparator")
    assert c.interval.sd == 0.0
    assert not c.evaluable and c.region is None
    assert json.loads(dumps(c))["interval"]["region"] == "NA"


def test_incomplete_runs_block_contrast_and_joint_verdict() -> None:
    design = make_design()
    cols = columns_for(design, default_errors(SUPERIORITY), tracks=(1,))
    keep = [
        not (m == M1_GRAPH_FULL and s == 101 and f == 0)
        for m, s, f in zip(cols["model"], cols["seed"], cols["fold"], strict=True)
    ]
    cols = {k: [v for v, ok in zip(vals, keep, strict=True) if ok] for k, vals in cols.items()}
    panels, _ = build_panels(PredictionTable.from_columns(cols))
    report = confirmatory_report(panels[1])
    for analysis in report.analyses:
        c = analysis.contrast
        assert not c.evaluable and c.region is None
        assert c.interval.reason is not None and "lacks seeds [101]" in c.interval.reason
        # Descriptive values on the available pairs are still reported.
        assert c.interval.n_runs == 8 and c.interval.mean_difference is not None
        assert analysis.leave_one_seed_out == () and analysis.leave_one_family_out == ()
    assert report.joint.status == "BLOCKED" and report.joint.region is None


def test_joint_claim_requires_same_substantive_region() -> None:
    both = confirmatory_report(_track1(SUPERIORITY, m3_like_b4=True))
    assert both.joint.status == "JOINT"
    assert both.joint.region is Region.MATERIAL_SUPERIORITY
    inconclusive = confirmatory_report(_track1(INCONCLUSIVE, m3_like_b4=True))
    assert inconclusive.joint.status == "SEPARATE" and inconclusive.joint.region is None
    assert "inconclusive" in inconclusive.joint.statement


def test_joint_verdict_mixed_regions() -> None:
    sup = paired_contrast(_track1(SUPERIORITY), M1_GRAPH_FULL, B4_POS1D_SEQANN)
    eq = paired_contrast(_track1(EQUIVALENCE), M1_GRAPH_FULL, B4_POS1D_SEQANN)
    verdict = joint_verdict((sup, eq))
    assert verdict.status == "SEPARATE"
    assert "mixed" in verdict.statement


def test_confirmatory_report_structure_and_deletion_tables() -> None:
    report = confirmatory_report(_track1(SUPERIORITY))
    assert report.track == 1 and report.delta == 0.5
    assert report.marginal_level == 0.975 and report.simultaneous_level == pytest.approx(0.95)
    assert [(a.contrast.focal, a.contrast.comparator) for a in report.analyses] == [
        (M1_GRAPH_FULL, B4_POS1D_SEQANN),
        (M1_GRAPH_FULL, M3_GRAPH_NOCROSSEDGE),
    ]
    a = report.analyses[0]
    assert len(a.leave_one_seed_out) == 9
    t7 = student_t_ppf(0.9875, 7)
    for row, seed in zip(a.leave_one_seed_out, SEEDS, strict=True):
        assert row.kind == "seed" and row.deleted == str(seed)
        assert row.n_runs == 8 and row.t_critical == pytest.approx(t7, abs=0)
        kept = [d for d, s in zip(SUPERIORITY, SEEDS, strict=True) if s != seed]
        assert row.mean_difference == pytest.approx(statistics.fmean(kept), abs=1e-12)
    assert len(a.leave_one_family_out) == 10
    assert all(r.kind == "family" and r.n_families == 9 and r.n_rows == 54 for r in a.leave_one_family_out)
    assert all(r.region is Region.MATERIAL_SUPERIORITY for r in a.leave_one_family_out)
    assert a.delete_largest_cluster is not None and a.delete_largest_cluster.n_rows == 58
    assert len(a.family_effects) == 10
    for eff in a.family_effects:
        assert eff.difference == pytest.approx(statistics.fmean(SUPERIORITY), abs=1e-12)
    assert {c.weighting for c in a.by_weighting} == {
        Weighting.FAMILY_CLUSTER,
        Weighting.CLUSTER_MACRO,
        Weighting.ROW,
    }
    assert all(c.role == "sensitivity" for c in a.by_weighting)


def test_deterministic_comparator_is_held_fixed() -> None:
    panel = _track1(SUPERIORITY)
    c = paired_contrast(panel, M1_GRAPH_FULL, B0_CONST_MEDIAN, role="secondary")
    assert c.seeds == SEEDS and len(c.comparator_losses) == 9
    assert len(set(c.comparator_losses)) == 1
    both = paired_contrast(panel, B0_CONST_MEDIAN, B0_CONST_MEDIAN, role="secondary")
    assert not both.evaluable


def test_analyze_contrast_unknown_model() -> None:
    analysis = analyze_contrast(_track1(EQUIVALENCE), M1_GRAPH_FULL, "Nope")
    assert not analysis.contrast.evaluable
    reason: Any = analysis.contrast.interval.reason
    assert "no complete run for Nope" in reason
