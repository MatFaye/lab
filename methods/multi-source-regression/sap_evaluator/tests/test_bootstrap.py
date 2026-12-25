"""Seed-pinned paired group x seed bootstrap."""

from __future__ import annotations

import math

import numpy as np
import numpy.typing as npt
import pytest
from synthetic import SEEDS, default_errors, make_table, panel_from_errors

from sap_evaluator.bootstrap import (
    ANALYSIS_ORDER,
    Analysis,
    _interval,
    paired_bootstrap,
    sensitivity_bootstrap,
    spawn_generators,
    stream_index,
)
from sap_evaluator.estimands import Weighting, row_weights
from sap_evaluator.ingest import TrackPanel, build_panels
from sap_evaluator.protocol import (
    B0_CONST_MEDIAN,
    B4_POS1D_SEQANN,
    DEFAULT_PROTOCOL,
    M1_GRAPH_FULL,
    Protocol,
)


def _noisy_panel(seed: int = 0, n_rows: int = 40) -> TrackPanel:
    """Panel with row-varying errors so resampling actually moves the statistic."""
    rng = np.random.default_rng(seed)
    fam = [f"F{i % 7}" for i in range(n_rows)]
    clu = [f"C{i % 13}" for i in range(n_rows)]
    base = rng.uniform(0.5, 3.0, size=(9, n_rows))
    focal = base + rng.normal(-0.3, 0.4, size=(9, n_rows)).clip(-0.4, None)
    return panel_from_errors(fam, clu, {"focal": focal.tolist(), "comp": base.tolist()})


def _reference(
    panel: TrackPanel, analysis: Analysis, rng: np.random.Generator, n_draws: int, axis: str
) -> list[float]:
    """Row-level transcription of the section 8 formula, one replicate at a time."""
    codes = panel.family if axis == "family" else panel.cluster
    groups: list[int] = sorted({int(c) for c in codes.tolist()})
    g_index = np.asarray([groups.index(int(c)) for c in codes.tolist()], dtype=np.int64)
    w = row_weights(panel.family, panel.cluster, Weighting.FAMILY_MACRO)
    a = panel.abs_errors("focal") - panel.abs_errors("comp")
    out: list[float] = []
    for _ in range(n_draws):
        mult: npt.NDArray[np.float64] = np.ones(len(groups))
        v: npt.NDArray[np.float64] = np.ones(9)
        if analysis is not Analysis.SEED_ONLY:
            draw = rng.integers(0, len(groups), size=len(groups))
            mult = np.bincount(draw, minlength=len(groups)).astype(np.float64)
        if analysis is not Analysis.GROUP_ONLY:
            v = np.bincount(rng.integers(0, 9, size=9), minlength=9).astype(np.float64)
        wi: npt.NDArray[np.float64] = w * mult[g_index]
        total = 0.0
        for s in range(9):
            total += v[s] * float(np.sum(wi * a[s]) / np.sum(wi))
        out.append(total / 9)
    return out


@pytest.mark.parametrize("analysis", list(Analysis))
@pytest.mark.parametrize("axis", ["family", "cluster"])
def test_vectorized_bootstrap_matches_row_level_formula(analysis: Analysis, axis: str) -> None:
    panel = _noisy_panel()
    n = 300
    protocol = Protocol(bootstrap_min_valid_fraction=0.0)
    res = paired_bootstrap(
        panel,
        analysis,
        np.random.Generator(np.random.PCG64(123)),
        group_axis=axis,
        weighting=Weighting.FAMILY_MACRO,
        models=("focal", "comp"),
        contrasts=(("focal", "comp"),),
        n_draws=n,
        protocol=protocol,
        chunk=64,
    )
    ref = _reference(panel, analysis, np.random.Generator(np.random.PCG64(123)), n, axis)
    lo, hi = np.quantile(ref, [0.025, 0.975], method="linear")
    contrast = res.statistics[-1]
    assert contrast.kind == "contrast" and contrast.name == "focal - comp"
    assert contrast.lower == pytest.approx(float(lo), abs=1e-12)
    assert contrast.upper == pytest.approx(float(hi), abs=1e-12)
    assert contrast.n_valid == n and not contrast.suppressed


def test_streams_follow_seed_sequence_spawn_in_track_major_order() -> None:
    gens = spawn_generators()
    assert len(gens) == 6
    children = np.random.SeedSequence(20261224).spawn(6)
    for gen, child in zip(gens, children, strict=True):
        expected = np.random.Generator(np.random.PCG64(child)).integers(0, 1000, size=5)
        np.testing.assert_array_equal(gen.integers(0, 1000, size=5), expected)
    order = [(t, a) for t in (1, 2) for a in ANALYSIS_ORDER]
    assert [stream_index(t, a) for t, a in order] == list(range(6))
    assert ANALYSIS_ORDER == (Analysis.GROUP_ONLY, Analysis.SEED_ONLY, Analysis.CROSSED)


def test_sensitivity_bootstrap_is_reproducible_and_complete() -> None:
    panels, _ = build_panels(make_table(default_errors([-0.8] * 9)))
    first = sensitivity_bootstrap(panels, n_draws=400)
    second = sensitivity_bootstrap(panels, n_draws=400)
    assert len(first) == 6
    assert [(r.track, r.analysis, r.stream_index) for r in first] == [
        (t, a, stream_index(t, a)) for t in (1, 2) for a in ANALYSIS_ORDER
    ]
    for r1, r2 in zip(first, second, strict=True):
        assert r1 == r2
    t1, t2 = first[0], first[3]
    assert t1.group_axis == "family" and t1.weighting is Weighting.FAMILY_MACRO and t1.n_groups == 10
    assert t2.group_axis == "cluster" and t2.weighting is Weighting.FAMILY_CLUSTER and t2.n_groups == 30
    names = [s.name for s in t1.statistics]
    assert f"{M1_GRAPH_FULL} - {B4_POS1D_SEQANN}" in names and B0_CONST_MEDIAN in names


def test_track2_results_do_not_depend_on_track1_presence() -> None:
    panels, _ = build_panels(make_table())
    full = sensitivity_bootstrap(panels, n_draws=200)
    only2 = sensitivity_bootstrap({2: panels[2]}, n_draws=200)
    assert [r for r in full if r.track == 2] == list(only2)


def test_constant_differences_give_degenerate_interval_at_estimate() -> None:
    panels, _ = build_panels(make_table(default_errors([-0.7] * 9), tracks=(1,)))
    (res,) = [r for r in sensitivity_bootstrap(panels, n_draws=300) if r.analysis is Analysis.CROSSED]
    stat = next(s for s in res.statistics if s.name == f"{M1_GRAPH_FULL} - {B4_POS1D_SEQANN}")
    assert stat.estimate == pytest.approx(-0.7, abs=1e-9)
    assert stat.lower == pytest.approx(-0.7, abs=1e-9)
    assert stat.upper == pytest.approx(-0.7, abs=1e-9)


def test_deterministic_model_is_fixed_along_run_axis() -> None:
    panels, _ = build_panels(make_table(tracks=(1,)))
    res = paired_bootstrap(
        panels[1],
        Analysis.SEED_ONLY,
        np.random.Generator(np.random.PCG64(1)),
        group_axis="family",
        weighting=Weighting.FAMILY_MACRO,
        models=(B0_CONST_MEDIAN,),
        contrasts=(),
        n_draws=200,
    )
    (b0,) = res.statistics
    assert b0.lower == pytest.approx(b0.upper, abs=1e-12)
    assert b0.lower == pytest.approx(b0.estimate, abs=1e-12)


def test_incomplete_model_gets_na_statistic() -> None:
    panel = _noisy_panel()
    res = paired_bootstrap(
        panel,
        Analysis.CROSSED,
        np.random.Generator(np.random.PCG64(1)),
        group_axis="family",
        weighting=Weighting.FAMILY_MACRO,
        models=("focal", "missing"),
        contrasts=(("focal", "missing"),),
        n_draws=50,
    )
    by_name = {s.name: s for s in res.statistics}
    assert by_name["missing"].suppressed and by_name["missing"].lower is None
    assert by_name["focal - missing"].suppressed
    assert "no complete run for missing" in (by_name["focal - missing"].reason or "")


def test_invalid_draws_are_counted_and_interval_suppressed() -> None:
    values = np.linspace(-1.0, 1.0, 20_000)
    ok = _interval(values, 0.0, "x", "contrast", DEFAULT_PROTOCOL, 20_000)
    assert not ok.suppressed and ok.n_valid == 20_000
    assert ok.lower == pytest.approx(float(np.quantile(values, 0.025)))
    values[:1_001] = math.nan
    bad = _interval(values, 0.0, "x", "contrast", DEFAULT_PROTOCOL, 20_000)
    assert bad.suppressed and bad.lower is None and bad.n_valid == 18_999
    assert bad.valid_fraction == pytest.approx(0.94995)
    values[1_000] = 0.5
    edge = _interval(values, 0.0, "x", "contrast", DEFAULT_PROTOCOL, 20_000)
    assert not edge.suppressed and edge.n_valid == 19_000


def test_default_draw_count_and_seed_order() -> None:
    assert DEFAULT_PROTOCOL.bootstrap_draws == 20_000
    assert DEFAULT_PROTOCOL.seeds == SEEDS


def test_bad_arguments() -> None:
    panel = _noisy_panel()
    with pytest.raises(ValueError):
        paired_bootstrap(
            panel,
            Analysis.CROSSED,
            np.random.Generator(np.random.PCG64(1)),
            group_axis="row",
            weighting=Weighting.ROW,
            models=(),
            contrasts=(),
            n_draws=10,
        )
    with pytest.raises(ValueError):
        paired_bootstrap(
            panel,
            Analysis.CROSSED,
            np.random.Generator(np.random.PCG64(1)),
            group_axis="family",
            weighting=Weighting.ROW,
            models=(),
            contrasts=(),
            n_draws=0,
        )
