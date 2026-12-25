"""End-to-end tests of the ``sap-eval`` command."""

from __future__ import annotations

import csv
import hashlib
import json
import os
import random
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest
from synthetic import Design, columns_for, default_errors, make_design

import sap_evaluator
from sap_evaluator.cli import main
from sap_evaluator.splits import read_splits

ROOT = Path(__file__).resolve().parents[1]
SPLIT_HEADER = ["track", "fold", "row_id", "family_id", "cluster_id", "split_role"]


def write_csv(path: Path, header: Sequence[str], rows: Sequence[Sequence[Any]]) -> Path:
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows(rows)
    return path


def prediction_rows(design: Design, shift: float = -0.8) -> tuple[list[str], list[list[Any]]]:
    cols = columns_for(design, default_errors([shift + 0.01 * i for i in range(9)]))
    header = list(cols)
    return header, [list(r) for r in zip(*(cols[k] for k in header), strict=True)]


def split_rows(design: Design, with_sequences: bool = True) -> tuple[list[str], list[list[Any]]]:
    rng = random.Random(0)
    letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    seq = {c: "".join(rng.choice(letters) for _ in range(20)) for c in sorted(set(design.cluster))}
    header = SPLIT_HEADER + (["item_id", "sequence"] if with_sequences else [])
    rows: list[list[Any]] = []
    for track in (1, 2):
        folds = design.folds(track)
        for k in range(5):
            for i, r in enumerate(design.row_ids):
                role = "test" if folds[i] == k else "train"
                row: list[Any] = [track, k, r, design.family[i], design.cluster[i], role]
                if with_sequences:
                    row += [r, seq[design.cluster[i]] + r]
                rows.append(row)
    return header, rows


@pytest.fixture()
def inputs(tmp_path: Path) -> tuple[Path, Path]:
    design = make_design()
    pred = write_csv(tmp_path / "oof_predictions.csv", *prediction_rows(design))
    splits = write_csv(tmp_path / "split_assignments.csv", *split_rows(design))
    return pred, splits


def run(
    capsys: pytest.CaptureFixture[str], pred: Path, splits: Path, out: Path, *extra: str
) -> tuple[int, str, str]:
    code = main(
        ["--predictions", str(pred), "--splits", str(splits), "--out-dir", str(out), *extra]
    )
    captured = capsys.readouterr()
    return code, captured.out, captured.err


def test_one_command_writes_json_and_markdown(
    inputs: tuple[Path, Path], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    pred, splits = inputs
    out = tmp_path / "report"
    code, stdout, _ = run(capsys, pred, splits, out, "--require-pass")
    assert code == 0
    assert "joint verdict: JOINT; certificates: all PASS" in stdout
    payload = json.loads((out / "sap_report.json").read_text(encoding="utf-8"))
    assert payload["generator"] == f"sap-eval {sap_evaluator.__version__}"
    digest = hashlib.sha256(pred.read_bytes()).hexdigest()
    assert payload["inputs"]["predictions"]["sha256"] == digest
    report = payload["report"]
    assert report["plan"]["bootstrap_draws"] == 20000
    assert report["confirmatory"]["joint"]["status"] == "JOINT"
    regions = [a["contrast"]["interval"]["region"] for a in report["confirmatory"]["analyses"]]
    assert regions == ["MATERIAL_SUPERIORITY", "MATERIAL_SUPERIORITY"]
    certs = report["certificates"]
    assert certs["all_pass"] is True
    assert len(certs["certificates"]) == 10
    assert {b["track"]: b["p_min"] for b in certs["purge_bounds"]} == {1: 0, 2: 0}
    assert certs["family_support"][0]["passes"] is True
    assert [c["stratum"] for c in certs["cycle_spaces"]] == [
        "all_rows",
        "track1_roster",
        "track2_roster",
    ]
    assert all(len(b["statistics"]) > 0 for b in report["bootstrap"])
    assert len(report["bootstrap"]) == 6

    md = (out / "sap_report.md").read_text(encoding="utf-8")
    for needle in (
        "| Model | Runs | Family-macro MAE | Row MAE |",
        "| Model | Runs | Equal-family equal-cluster MAE | Row MAE |",
        "t_(8, 0.9875) = 2.751524",
        "**Joint verdict: JOINT**",
        "## Paired group x seed bootstrap (section 8)",
        "20,000 draws per analysis",
        "Leave one family out:",
        "Leave one seed out:",
        "K_max = 10",
        "Unavoidable purge P_min",
        "| Stratum | E | \\|I\\| families | \\|J\\| clusters | K | q |",
        "All certificates pass: **yes**",
    ):
        assert needle in md, needle


def test_certificates_unverified_without_items_and_sequences(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    design = make_design()
    pred = write_csv(tmp_path / "p.csv", *prediction_rows(design))
    splits = write_csv(tmp_path / "s.csv", *split_rows(design, with_sequences=False))
    code, stdout, _ = run(capsys, pred, splits, tmp_path, "--no-bootstrap")
    assert code == 0 and "NOT all PASS" in stdout
    report = json.loads((tmp_path / "sap_report.json").read_text(encoding="utf-8"))["report"]
    assert {c["status"] for c in report["certificates"]["certificates"]} == {"UNVERIFIED"}
    assert report["certificates"]["certificates"][0]["n_shared_raw_15grams"] == "NA"
    code, _, _ = run(capsys, pred, splits, tmp_path, "--no-bootstrap", "--require-pass")
    assert code == 1


def test_duplicate_prediction_key_is_rejected_unless_lenient(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    design = make_design()
    header, rows = prediction_rows(design)
    pred = write_csv(tmp_path / "p.csv", header, [*rows, rows[0]])
    splits = write_csv(tmp_path / "s.csv", *split_rows(design))
    code, _, err = run(capsys, pred, splits, tmp_path / "strict", "--no-bootstrap")
    assert code == 2 and "rejected before scoring" in err
    assert not (tmp_path / "strict" / "sap_report.json").exists()
    code, _, _ = run(capsys, pred, splits, tmp_path / "lenient", "--no-bootstrap", "--lenient")
    assert code == 0
    report = json.loads((tmp_path / "lenient" / "sap_report.json").read_text(encoding="utf-8"))
    cells = report["report"]["eligibility"]["problem_cells"]
    assert [c["reasons"] for c in cells] == [["duplicate_predictions"]]
    assert report["inputs"]["key_policy"].startswith("lenient")


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (lambda rows: [*rows, rows[3]], "duplicate split assignment"),
        (lambda rows: [[*rows[0][:5], "holdout", *rows[0][6:]], *rows[1:]], "unknown split_role"),
        (lambda rows: [[*rows[0][:3], "OTHER", *rows[0][4:]], *rows[1:]], "conflicting family_id"),
    ],
)
def test_bad_split_files_are_rejected(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], mutate: Any, message: str
) -> None:
    design = make_design()
    pred = write_csv(tmp_path / "p.csv", *prediction_rows(design))
    header, rows = split_rows(design)
    splits = write_csv(tmp_path / "s.csv", header, mutate(rows))
    code, _, err = run(capsys, pred, splits, tmp_path, "--no-bootstrap")
    assert code == 2 and message in err


def test_duplicate_normalized_header_and_missing_file(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    design = make_design()
    header, rows = prediction_rows(design)
    pred = write_csv(tmp_path / "p.csv", [*header[:-1], " y_true "], rows)
    splits = write_csv(tmp_path / "s.csv", *split_rows(design))
    code, _, err = run(capsys, pred, splits, tmp_path, "--no-bootstrap")
    assert code == 2 and "duplicate column name(s) 'y_true'" in err
    code, _, err = run(capsys, tmp_path / "absent.csv", splits, tmp_path, "--no-bootstrap")
    assert code == 2 and "no such file" in err


def test_split_loader_builds_rosters_and_purges(tmp_path: Path) -> None:
    rows = [
        [1, 0, "r1", "A", "X", "test"],
        [1, 0, "r2", "B", "X", "purged"],
        [1, 0, "r3", "B", "Y", "train"],
        [1, 0, "r4", "C", "Z", "val"],
        [1, 1, "r1", "A", "X", "purged"],
        [1, 1, "r2", "B", "X", "test"],
        [1, 1, "r3", "B", "Y", "test"],
        [1, 1, "r4", "C", "Z", "train"],
    ]
    path = write_csv(tmp_path / "s.csv", SPLIT_HEADER, rows)
    loaded = read_splits(path)
    first, second = loaded.splits
    assert first.train == {"r3"} and first.validation == {"r4"} and first.test == ("r1",)
    assert dict(first.purged) == {"r2": "unspecified"}
    assert first.before == {"r2", "r3"}
    assert second.test == ("r2", "r3")
    roster = loaded.rosters[1]
    assert roster.row_ids == ("r1", "r2", "r3") and roster.folds == (0, 1, 1)
    assert loaded.track_rows[1] == {"r1", "r2", "r3", "r4"}
    assert not loaded.has_items and not loaded.has_sequences


def test_parquet_predictions_match_csv(
    inputs: tuple[Path, Path], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    pred_csv, splits = inputs
    design = make_design()
    cols = columns_for(design, default_errors([-0.8 + 0.01 * i for i in range(9)]))
    pred_pq = tmp_path / "oof_predictions.parquet"
    pq.write_table(pa.table(cols), str(pred_pq))
    assert run(capsys, pred_csv, splits, tmp_path / "csv", "--bootstrap-draws", "200")[0] == 0
    assert run(capsys, pred_pq, splits, tmp_path / "pq", "--bootstrap-draws", "200")[0] == 0
    a = json.loads((tmp_path / "csv" / "sap_report.json").read_text(encoding="utf-8"))
    b = json.loads((tmp_path / "pq" / "sap_report.json").read_text(encoding="utf-8"))
    assert a["report"] == b["report"]


def test_module_entrypoint_and_console_script(tmp_path: Path) -> None:
    path = str(ROOT / "src") + os.pathsep + os.environ.get("PYTHONPATH", "")
    env = {**os.environ, "PYTHONPATH": path}
    proc = subprocess.run(
        [sys.executable, "-m", "sap_evaluator", "--version"],
        capture_output=True,
        text=True,
        env=env,
        check=True,
    )
    assert proc.stdout.strip() == f"sap-eval {sap_evaluator.__version__}"
    pyproject = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert 'sap-eval = "sap_evaluator.cli:main"' in pyproject
