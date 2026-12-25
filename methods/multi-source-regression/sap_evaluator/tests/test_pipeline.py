"""End-to-end evaluation and NA-aware serialization."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from enum import Enum

import numpy as np
import pytest
from synthetic import default_errors, make_design, make_table

import sap_evaluator
from sap_evaluator.certificates import FoldSplit, RowAttributes, certify_splits
from sap_evaluator.inference import Region
from sap_evaluator.pipeline import evaluate
from sap_evaluator.protocol import B0_CONST_MEDIAN, M1_GRAPH_FULL, SAP_COMMIT
from sap_evaluator.serialize import NA, dumps, is_na, to_jsonable


class _Color(Enum):
    RED = "red"


@dataclass(frozen=True)
class _Box:
    value: float | None
    items: tuple[int, ...]


def test_to_jsonable_maps_undefined_values_to_na() -> None:
    assert to_jsonable(None) == NA
    assert to_jsonable(math.nan) == NA
    assert to_jsonable(np.float64("inf")) == NA
    assert to_jsonable(np.float32(1.5)) == 1.5
    assert to_jsonable(np.int64(3)) == 3
    assert to_jsonable(np.bool_(True)) is True
    assert to_jsonable(_Color.RED) == "red"
    assert to_jsonable(_Box(None, (1, 2))) == {"value": NA, "items": [1, 2]}
    assert to_jsonable({1: frozenset({"b", "a"})}) == {"1": ["a", "b"]}
    assert to_jsonable(np.array([1.0, np.nan])) == [1.0, NA]
    with pytest.raises(TypeError):
        to_jsonable(object())
    assert is_na(None) and is_na("NA") and is_na(math.nan) and not is_na(0.0)
    assert "NaN" not in dumps({"x": math.nan})


def _certificates() -> sap_evaluator.certificates.CertificateBundle:
    d = make_design()
    attrs = RowAttributes(d.row_ids, d.family, d.cluster)
    splits = []
    for track in (1, 2):
        folds = d.folds(track)
        for k in range(5):
            test = tuple(r for r, f in zip(d.row_ids, folds, strict=True) if f == k)
            train = frozenset(r for r, f in zip(d.row_ids, folds, strict=True) if f != k)
            splits.append(FoldSplit(track, k, train, frozenset(), test))
    return certify_splits(attrs, splits)


def test_evaluate_end_to_end_report() -> None:
    shift = [-0.9, -1.0, -1.1, -0.95, -1.05, -1.0, -0.98, -1.02, -1.0]
    table = make_table(default_errors(shift))
    report = evaluate(table, certificates=_certificates(), n_bootstrap=250)
    assert report.plan["sap_commit"] == SAP_COMMIT
    assert report.plan["t_critical"] == pytest.approx(2.75152360, abs=5e-9)
    assert report.eligibility.n_eligible == 450
    assert [e.track for e in report.estimands] == [1, 2]
    conf = report.confirmatory
    assert conf is not None
    assert conf.analyses[0].contrast.region is Region.MATERIAL_SUPERIORITY
    assert len(report.bootstrap) == 6
    assert [s.track for s in report.secondary] == [1, 2]
    track2_labels = [a.contrast.label for a in report.secondary[1].analyses]
    assert f"{M1_GRAPH_FULL} - B4_Pos1D_SeqAnn" in track2_labels
    assert all(a.contrast.role == "secondary" for s in report.secondary for a in s.analyses)

    payload = json.loads(dumps(report))
    assert payload["confirmatory"]["joint"]["status"] in {"JOINT", "SEPARATE"}
    b0 = next(m for m in payload["estimands"][0]["models"] if m["model"] == B0_CONST_MEDIAN)
    assert b0["spearman"]["runs"][0]["within_fold"] == ["NA"] * 5
    certs = payload["certificates"]["certificates"]
    assert len(certs) == 10
    # No exact items or sequences were supplied, so no certificate can pass.
    assert {c["status"] for c in certs} == {"UNVERIFIED"}
    assert payload["plan"]["protocol"]["seeds"] == [101, 103, 107, 109, 113, 127, 131, 137, 139]


def test_evaluate_without_bootstrap_and_missing_track() -> None:
    report = evaluate(make_table(tracks=(1,)), run_bootstrap=False)
    assert report.bootstrap == ()
    assert report.eligibility.n_missing == 225
    assert report.plan["bootstrap_draws"] == 0


def test_public_api_exports() -> None:
    for name in sap_evaluator.__all__:
        assert hasattr(sap_evaluator, name), name
    assert sap_evaluator.__version__ == "0.1.0"
