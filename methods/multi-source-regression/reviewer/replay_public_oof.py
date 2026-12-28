"""CPU replay of the public 450-cell grid on its observed outer test rosters.

Run `python reviewer/replay_public_oof.py` from methods/multi-source-regression
after installing the repository requirements. No output files are created.

The released OOF and outer-role CSVs are a different schema from sap-eval's
standard inputs. Use the evaluator API with test rosters only. In particular,
dev_train_val cannot recover the seed-specific train/validation assignments.
The two archived Track 1 comparisons are conditional on the executed roster.
"""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import pandas as pd

from sap_evaluator.ingest import Codes, EvaluationRoster, PredictionTable
from sap_evaluator.pipeline import evaluate
from sap_evaluator.protocol import (
    B3_MLP_SUMMARY, B4_POS1D_SEQANN, DEFAULT_PROTOCOL,
    M1_GRAPH_FULL, M2_GRAPH_NOANN, M3_GRAPH_NOCROSSEDGE,
)

HERE = Path(__file__).resolve().parent
TRACKS = {"s5_leave_family": 1, "s5_within_family_target": 2}
# Only the five scheduled models enter the grid. B0, B1 and B2 are references.
MODELS = {
    "B3_MLP_SeqMod": B3_MLP_SUMMARY,
    "B4_Pos1D_SeqMod": B4_POS1D_SEQANN,
    "M1_ModGNN_Full": M1_GRAPH_FULL,
    "M2_ModGNN_NoMod": M2_GRAPH_NOANN,
    "M3_ModGNN_NoCrossEdge": M3_GRAPH_NOCROSSEDGE,
}


def verified_archive() -> dict[str, Path]:
    with (HERE / "v127/manifest.csv").open(encoding="utf-8", newline="") as f:
        manifest = {row["key"]: row for row in csv.DictReader(f)}
    paths = {}
    for key in ("L2", "L3", "L4"):
        entry = manifest[key]
        path = HERE.parent / entry["path_from_multi_source_regression"]
        if hashlib.sha256(path.read_bytes()).hexdigest() != entry["sha256"]:
            raise ValueError(f"{key}: SHA-256 mismatch for {path.name}")
        paths[key] = path
    return paths


def outer_test_rosters(path: Path) -> dict[int, EvaluationRoster]:
    split = pd.read_csv(path, keep_default_na=False)
    rosters = {}
    for name, track in TRACKS.items():
        rows = split.loc[(split.track == name) & (split.outer_role == "test")]
        if len(rows) != 31_138 or set(rows.row_id) != set(split.loc[split.track == name, "row_id"]):
            raise ValueError(f"Track {track}: incomplete outer test partition")
        rosters[track] = EvaluationRoster(
            track, tuple(rows.row_id), tuple(rows.fold), tuple(rows.family_id), tuple(rows.cluster_id)
        )
    return rosters


def predictions(path: Path) -> PredictionTable:
    frame = pd.read_csv(path, keep_default_na=False, dtype={
        key: "category" for key in ("track", "model", "row_id", "family_id", "cluster_id")
    })
    rows = frame.loc[frame.model.isin(MODELS)]

    def codes(column: pd.Series) -> Codes:
        # The evaluator uses integer codes into sorted identifier levels.
        indices, labels = pd.factorize(column, sort=True)
        if (indices < 0).any():
            raise ValueError(f"Missing {column.name} in archived predictions")
        return Codes(indices, tuple(labels))

    return PredictionTable(
        track=rows.track.map(TRACKS).to_numpy(dtype="int64"),
        fold=rows.fold.to_numpy(dtype="int64"),
        seed=rows.seed.to_numpy(dtype="int64"),
        model=codes(rows.model.map(MODELS)),
        row_id=codes(rows.row_id),
        family_id=codes(rows.family_id),
        cluster_id=codes(rows.cluster_id),
        y_true=rows.y_true.to_numpy(dtype="float64"),
        y_pred=rows.y_pred.to_numpy(dtype="float64"),
    )


def main() -> None:
    paths = verified_archive()
    report = evaluate(
        predictions(paths["L2"]), rosters=outer_test_rosters(paths["L3"]),
        run_bootstrap=False, strict=True,
    )
    e = report.eligibility
    if e.n_eligible != DEFAULT_PROTOCOL.n_planned_cells or e.n_unplanned_present:
        raise ValueError(f"Unexpected grid: {e.n_eligible} eligible, {e.n_unplanned_present} unplanned")
    print(f"L2/L3/L4 SHA-256 verified. Eligible model/fold/seed/track cells: {e.n_eligible}/{e.n_planned}")
    primary = next(r for r in e.rosters if r.track == DEFAULT_PROTOCOL.primary_track)
    print(f"Track 1 executed N={primary.n_rows:,}, SAP N={primary.expected.n_rows:,}, "
          f"roster counts match={primary.matches_expected}")
    print("Frozen predictions and outer test assignments only. No refits, bootstrap or SAP §15 certification.")
    archived = json.loads(paths["L4"].read_text(encoding="utf-8"))
    contrasts = archived["tracks"]["s5_leave_family"]["contrasts"]
    if report.confirmatory is None or len(report.confirmatory.analyses) != 2:
        raise ValueError("Both Track 1 primary comparisons are required")
    for analysis in report.confirmatory.analyses:
        c = analysis.contrast
        key = f"{c.focal[:2]}_minus_{c.comparator[:2]}"
        reference = contrasts[key]
        interval = c.interval
        if not interval.evaluable:
            raise ValueError(f"{key}: {interval.reason}")
        # Compare at the manuscript's printed precision. Public OOF values have six decimals.
        numbers = (interval.mean_difference, interval.lower, interval.upper)
        fields = ("mean_diff_pp", "simultaneous_95_ci_lo_pp", "simultaneous_95_ci_hi_pp")
        if (any(f"{v:.4f}" != f"{reference[k]:.4f}" for v, k in zip(numbers, fields, strict=True))
                or interval.region.value != reference["four_region_verdict"]):
            raise ValueError(f"{key}: replay disagrees with L4")
        print(f"{key}: {numbers[0]:+.4f} pp [{numbers[1]:+.4f}, {numbers[2]:+.4f}] "
              f"(simultaneous 95%), {interval.region.value}")


if __name__ == "__main__":
    main()
