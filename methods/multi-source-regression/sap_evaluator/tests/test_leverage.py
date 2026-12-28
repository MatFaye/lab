"""Pre-lock sensitivity uses a fixed partition, with no predictions or outcomes."""

from __future__ import annotations

import gzip
import json
from pathlib import Path

import pytest

from sap_evaluator.cli import main
from sap_evaluator.leverage import leverage_report


def test_endpoints_and_intermediate_share() -> None:
    sizes = {"single": 1, "many": 3}
    assert leverage_report(sizes, 0).max_leverage == 1
    assert leverage_report(sizes).max_leverage == 2
    # tau^2 = 1 gives raw weights 1/2 and 3/4, hence shares 2/5 and 3/5.
    report = leverage_report(sizes, 1)
    assert report.families["single"].weight_share == pytest.approx(0.4)
    assert report.max_leverage == pytest.approx(1.6)
    assert sum(v.weight_share for v in report.families.values()) == pytest.approx(1)


def test_sizes_only_cli(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    path = tmp_path / "sizes.csv"
    path.write_text("family_id,n_g\na,1\nb,3\n", encoding="utf-8")
    assert main(["leverage", "--sizes", str(path), "--tau2", "0"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["tau2"] == 0
    assert result["max_leverage"] == 1


HEADER = "track,row_id,family_id,outer_role\n"


def test_aggregate_outer_folds(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    path = tmp_path / "roster.csv.gz"
    with gzip.open(path, "wt", encoding="utf-8") as handle:
        handle.write(
            HEADER
            + "s5_leave_family,r1,A,test\ns5_leave_family,r1,A,dev_train_val\n"
            + "s5_leave_family,r2,B,test\ns5_leave_family,r3,B,test\n"
            + "s5_within_family_target,r1,A,test\n"
        )
    assert main(["leverage", "--roster", str(path)]) == 0
    result = json.loads(capsys.readouterr().out)
    assert (result["n_rows"], result["n_families"], result["tau2"]) == (3, 2, "inf")
    assert result["families"]["A"]["leverage"] == 1.5


@pytest.mark.parametrize(
    "records",
    [
        "r1,A,test\ns5_leave_family,r1,A,test",
        "r1,B,dev_train_val",
        "r1,A,test\ns5_leave_family,r1,B,test",
    ],
)
def test_invalid_test_roster(tmp_path: Path, records: str) -> None:
    path = tmp_path / "roster.csv"
    path.write_text(HEADER + "s5_leave_family," + records + "\n", encoding="utf-8")
    assert main(["leverage", "--roster", str(path)]) == 2


@pytest.mark.parametrize(
    "records,tau2", [("a,1\na,2", "0"), ("a,0", "0"), ("a,1", "-1"), ("a,1", "nan")]
)
def test_invalid_design(tmp_path: Path, records: str, tau2: str) -> None:
    path = tmp_path / "sizes.csv"
    path.write_text("family_id,n_g\n" + records + "\n", encoding="utf-8")
    assert main(["leverage", "--sizes", str(path), "--tau2", tau2]) == 2
