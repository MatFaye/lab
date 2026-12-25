"""Load standardized out-of-fold predictions and apply the section 11 eligibility checks.

Standard long format, one row per scored ``(track, fold, seed, model, row_id)``:

=============  ==========================================================
``track``      1 (leave-source-family-out) or 2 (clusters within families)
``fold``       outer fold, 0-4
``seed``       training seed (any single integer for deterministic B0)
``model``      configuration name, e.g. ``M1_Graph_Full``
``row_id``     frozen row identifier
``family_id``  source family
``cluster_id`` global shared-15-gram cluster
``y_true``     outcome on the 0-100 scale
``y_pred``     final out-of-fold prediction on the original scale
=============  ==========================================================

CSV (any delimiter, ``.tsv``/``.tab`` default to tab) and Parquet (needs
``pyarrow``) are accepted. Identifier cells are compared as stripped strings.
Missing or non-numeric ``y_pred`` cells are kept as NaN so they surface as
``non_finite_predictions`` failures of their cell instead of aborting the load.

:func:`build_panels` checks every cell for duplicate, missing, unexpected and
non-finite predictions and for fold membership, without looking at losses,
and assembles the complete runs of each model into a :class:`TrackPanel`.
Nothing is imputed and no complete-case intersection is taken.
"""

from __future__ import annotations

import csv
import importlib
import math
from array import array
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .protocol import DEFAULT_PROTOCOL, Protocol, RosterCounts
from .stats import BoolArray, FloatArray, IntArray

__all__ = [
    "PREDICTION_COLUMNS",
    "CellStatus",
    "Codes",
    "EligibilityReport",
    "EvaluationRoster",
    "InputError",
    "KEY_ERROR_REASONS",
    "ModelCellCounts",
    "ModelRuns",
    "PredictionTable",
    "RosterSummary",
    "TrackPanel",
    "build_panels",
    "encode_strings",
    "read_columns",
    "read_predictions",
]

PREDICTION_COLUMNS: tuple[str, ...] = (
    "track",
    "fold",
    "seed",
    "model",
    "row_id",
    "family_id",
    "cluster_id",
    "y_true",
    "y_pred",
)
_STRING_COLUMNS = ("model", "row_id", "family_id", "cluster_id")
_INT_COLUMNS = ("track", "fold", "seed")
_FLOAT_COLUMNS = ("y_true", "y_pred")
_NA_TOKENS = frozenset({"", "na", "nan", "null", "none"})


class InputError(ValueError):
    """Unreadable input, a missing column or an integrity violation."""


# --------------------------------------------------------------------------- #
# Dictionary-encoded string columns
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Codes:
    """A dictionary-encoded string column whose levels are sorted (canonical order)."""

    codes: IntArray
    levels: tuple[str, ...]

    def __len__(self) -> int:
        return int(self.codes.size)

    def labels(self, index: IntArray | None = None) -> list[str]:
        """Decode all values, or the values at ``index``."""
        chosen = self.codes if index is None else self.codes[index]
        levels = self.levels
        return [levels[c] for c in chosen.tolist()]


def _canonicalize(raw_codes: IntArray, raw_levels: Sequence[str]) -> Codes:
    order = sorted(range(len(raw_levels)), key=raw_levels.__getitem__)
    remap = np.empty(len(raw_levels), dtype=np.int64)
    remap[np.asarray(order, dtype=np.int64)] = np.arange(len(raw_levels), dtype=np.int64)
    codes = remap[raw_codes] if raw_codes.size else raw_codes.astype(np.int64)
    return Codes(codes=codes.astype(np.int64), levels=tuple(raw_levels[i] for i in order))


def encode_strings(values: Iterable[Any], name: str) -> Codes:
    """Encode identifier values as stripped strings; blanks raise :class:`InputError`."""
    index: dict[str, int] = {}
    raw = array("q")
    for position, value in enumerate(values):
        text = _clean_key(value)
        if text is None:
            raise InputError(f"{name} is empty at row {position}")
        code = index.get(text)
        if code is None:
            code = index[text] = len(index)
        raw.append(code)
    return _canonicalize(np.frombuffer(raw, dtype=np.int64).copy(), list(index))


def _clean_key(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, float) and math.isnan(value):
        return None
    text = str(value).strip()
    return text or None


def _parse_int(value: Any, name: str, position: int) -> int:
    if isinstance(value, bool):
        raise InputError(f"{name} must be an integer at row {position}, got {value!r}")
    if isinstance(value, (int, np.integer)):
        return int(value)
    text = str(value).strip()
    try:
        return int(text)
    except ValueError:
        pass
    try:
        number = float(text)
    except ValueError:
        raise InputError(f"{name} must be an integer at row {position}, got {value!r}") from None
    if not (math.isfinite(number) and number.is_integer()):
        raise InputError(f"{name} must be an integer at row {position}, got {value!r}")
    return int(number)


def _parse_float(value: Any, name: str, position: int) -> float:
    if value is None:
        return math.nan
    if isinstance(value, bool):
        raise InputError(f"{name} must be numeric at row {position}, got {value!r}")
    if isinstance(value, (int, float, np.integer, np.floating)):
        return float(value)
    text = str(value).strip()
    if text.lower() in _NA_TOKENS:
        return math.nan
    try:
        return float(text)
    except ValueError:
        raise InputError(f"{name} must be numeric at row {position}, got {value!r}") from None


# --------------------------------------------------------------------------- #
# File readers
# --------------------------------------------------------------------------- #
def _delimiter_for(path: Path, explicit: str | None) -> str:
    if explicit is not None:
        if explicit in ("\\t", "tab", "TAB"):
            return "\t"
        if len(explicit) != 1:
            raise InputError(f"delimiter must be one character, got {explicit!r}")
        return explicit
    return "\t" if path.suffix.lower() in (".tsv", ".tab") else ","


def _read_csv(
    path: Path,
    string_cols: Sequence[str],
    int_cols: Sequence[str],
    float_cols: Sequence[str],
    optional_string_cols: Sequence[str],
    delimiter: str | None,
) -> dict[str, Any]:
    delim = _delimiter_for(path, delimiter)
    try:
        handle = open(path, newline="", encoding="utf-8-sig")
    except FileNotFoundError:
        raise InputError(f"no such file: {path}") from None
    except IsADirectoryError:
        raise InputError(f"is a directory, not a file: {path}") from None
    with handle:
        reader = csv.reader(handle, delimiter=delim)
        try:
            header_raw = next(reader, None)
            if header_raw is None:
                raise InputError(f"{path} is empty; expected a header row")
            header = [h.replace("\ufeff", "").strip() for h in header_raw]
            _reject_duplicate_columns(header, path)
            required = [*string_cols, *int_cols, *float_cols]
            missing = [c for c in required if c not in header]
            if missing:
                raise InputError(
                    f"missing column(s) {', '.join(map(repr, missing))} in {path}; "
                    f"available: {', '.join(map(repr, header))}"
                )
            present_optional = [c for c in optional_string_cols if c in header]
            col_index = {c: header.index(c) for c in [*required, *present_optional]}
            str_index: dict[str, dict[str, int]] = {
                c: {} for c in [*string_cols, *present_optional]
            }
            str_raw: dict[str, array[int]] = {c: array("q") for c in str_index}
            int_vals: dict[str, array[int]] = {c: array("q") for c in int_cols}
            float_vals: dict[str, array[float]] = {c: array("d") for c in float_cols}
            optional_blank = {c: False for c in present_optional}
            width = len(header)
            position = -1
            for line in reader:
                if not line or (len(line) == 1 and not line[0].strip()):
                    continue
                position += 1
                if len(line) < width:
                    raise InputError(
                        f"{path} line {reader.line_num}: expected {width} fields, got {len(line)}"
                    )
                for c in string_cols:
                    text = line[col_index[c]].strip()
                    if not text:
                        raise InputError(f"{path} line {reader.line_num}: empty {c}")
                    codes = str_index[c]
                    code = codes.get(text)
                    if code is None:
                        code = codes[text] = len(codes)
                    str_raw[c].append(code)
                for c in present_optional:
                    text = line[col_index[c]].strip()
                    if not text:
                        optional_blank[c] = True
                    codes = str_index[c]
                    code = codes.get(text)
                    if code is None:
                        code = codes[text] = len(codes)
                    str_raw[c].append(code)
                for c in int_cols:
                    int_vals[c].append(_parse_int(line[col_index[c]], c, position))
                for c in float_cols:
                    float_vals[c].append(_parse_float(line[col_index[c]], c, position))
        except csv.Error as exc:
            raise InputError(f"cannot parse {path} at line {reader.line_num}: {exc}") from None
        except UnicodeDecodeError as exc:
            raise InputError(f"{path} is not UTF-8 text ({exc.reason})") from None
    out: dict[str, Any] = {}
    for c, raw in str_raw.items():
        codes_arr = np.frombuffer(raw, dtype=np.int64).copy() if len(raw) else np.zeros(0, np.int64)
        out[c] = _canonicalize(codes_arr, list(str_index[c]))
    for c, ints in int_vals.items():
        out[c] = np.frombuffer(ints, dtype=np.int64).copy() if len(ints) else np.zeros(0, np.int64)
    for c, floats in float_vals.items():
        out[c] = (
            np.frombuffer(floats, dtype=np.float64).copy()
            if len(floats)
            else np.zeros(0, np.float64)
        )
    for c, blank in optional_blank.items():
        if blank:
            out[f"{c}__has_blank"] = True
    return out


def _reject_duplicate_columns(header: Sequence[str], path: Path) -> None:
    """Refuse a header whose names repeat after stripping whitespace and BOM."""
    seen: set[str] = set()
    repeated: list[str] = []
    for name in header:
        if name in seen and name not in repeated:
            repeated.append(name)
        seen.add(name)
    if repeated:
        raise InputError(
            f"duplicate column name(s) {', '.join(map(repr, repeated))} in {path} after "
            "stripping whitespace; rename them so each column is unique"
        )


def _require_pyarrow() -> tuple[Any, Any, Any]:
    try:
        pa = importlib.import_module("pyarrow")
        pq = importlib.import_module("pyarrow.parquet")
        pc = importlib.import_module("pyarrow.compute")
    except ImportError:
        raise InputError(
            "reading Parquet needs pyarrow: pip install 'sap-evaluator[parquet]'"
        ) from None
    return pa, pq, pc


def _read_parquet(
    path: Path,
    string_cols: Sequence[str],
    int_cols: Sequence[str],
    float_cols: Sequence[str],
    optional_string_cols: Sequence[str],
) -> dict[str, Any]:
    pa, pq, pc = _require_pyarrow()
    if not path.exists():
        raise InputError(f"no such file: {path}")
    try:
        schema_names: list[str] = list(pq.read_schema(str(path)).names)
    except Exception as exc:
        raise InputError(f"cannot read Parquet schema of {path}: {exc}") from None
    _reject_duplicate_columns([n.strip() for n in schema_names], path)
    required = [*string_cols, *int_cols, *float_cols]
    missing = [c for c in required if c not in schema_names]
    if missing:
        raise InputError(
            f"missing column(s) {', '.join(map(repr, missing))} in {path}; "
            f"available: {', '.join(map(repr, schema_names))}"
        )
    present_optional = [c for c in optional_string_cols if c in schema_names]
    table = pq.read_table(str(path), columns=[*required, *present_optional])
    out: dict[str, Any] = {}
    for c in [*string_cols, *present_optional]:
        column = table.column(c).cast(pa.string())
        if column.null_count and c in string_cols:
            raise InputError(f"{path}: column {c} has {column.null_count} null value(s)")
        column = pc.fill_null(column, "")
        stripped = pc.utf8_trim_whitespace(column).combine_chunks()
        if c in string_cols and bool(pc.any(pc.equal(stripped, "")).as_py()):
            raise InputError(f"{path}: column {c} has empty value(s)")
        if c not in string_cols and bool(pc.any(pc.equal(stripped, "")).as_py()):
            out[f"{c}__has_blank"] = True
        encoded = stripped.dictionary_encode()
        raw_codes = np.asarray(encoded.indices.to_numpy(zero_copy_only=False), dtype=np.int64)
        levels = [str(v) for v in encoded.dictionary.to_pylist()]
        out[c] = _canonicalize(raw_codes, levels)
    for c in int_cols:
        column = table.column(c)
        if column.null_count:
            raise InputError(f"{path}: column {c} has {column.null_count} null value(s)")
        try:
            ints = column.cast(pa.int64())
        except Exception as exc:
            raise InputError(f"{path}: column {c} is not integer-valued ({exc})") from None
        out[c] = np.asarray(ints.to_numpy(), dtype=np.int64)
    for c in float_cols:
        column = table.column(c)
        try:
            floats = column.cast(pa.float64())
        except Exception as exc:
            raise InputError(f"{path}: column {c} is not numeric ({exc})") from None
        out[c] = np.asarray(floats.to_numpy(zero_copy_only=False), dtype=np.float64)
    return out


def read_columns(
    path: str | Path,
    string_cols: Sequence[str],
    int_cols: Sequence[str] = (),
    float_cols: Sequence[str] = (),
    optional_string_cols: Sequence[str] = (),
    delimiter: str | None = None,
) -> dict[str, Any]:
    """Read typed columns from CSV/TSV or Parquet (chosen by file suffix).

    String columns come back as :class:`Codes`, integer columns as ``int64``
    arrays and float columns as ``float64`` arrays (blank or ``NA`` cells as
    NaN). Optional string columns are returned only when present; the key
    ``"<name>__has_blank"`` is set when one has blank cells.
    """
    p = Path(path)
    if p.suffix.lower() in (".parquet", ".pq"):
        return _read_parquet(p, string_cols, int_cols, float_cols, optional_string_cols)
    return _read_csv(p, string_cols, int_cols, float_cols, optional_string_cols, delimiter)


# --------------------------------------------------------------------------- #
# Prediction table
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class PredictionTable:
    """Columnar long-format predictions (see the module docstring)."""

    track: IntArray
    fold: IntArray
    seed: IntArray
    model: Codes
    row_id: Codes
    family_id: Codes
    cluster_id: Codes
    y_true: FloatArray
    y_pred: FloatArray

    def __post_init__(self) -> None:
        n = self.track.size
        sizes = {
            "fold": self.fold.size,
            "seed": self.seed.size,
            "model": len(self.model),
            "row_id": len(self.row_id),
            "family_id": len(self.family_id),
            "cluster_id": len(self.cluster_id),
            "y_true": self.y_true.size,
            "y_pred": self.y_pred.size,
        }
        bad = {k: v for k, v in sizes.items() if v != n}
        if bad:
            raise InputError(f"column lengths differ from track ({n}): {bad}")

    @property
    def n_records(self) -> int:
        return int(self.track.size)

    @classmethod
    def from_columns(cls, columns: Mapping[str, Sequence[Any] | Any]) -> PredictionTable:
        """Build from a mapping of column name to values (lists or arrays)."""
        missing = [c for c in PREDICTION_COLUMNS if c not in columns]
        if missing:
            raise InputError(f"missing column(s): {', '.join(missing)}")
        ints = {
            c: np.asarray(
                [_parse_int(v, c, i) for i, v in enumerate(_as_list(columns[c]))], dtype=np.int64
            )
            for c in _INT_COLUMNS
        }
        floats = {
            c: np.asarray(
                [_parse_float(v, c, i) for i, v in enumerate(_as_list(columns[c]))],
                dtype=np.float64,
            )
            for c in _FLOAT_COLUMNS
        }
        strings = {c: encode_strings(_as_list(columns[c]), c) for c in _STRING_COLUMNS}
        return cls(
            track=ints["track"],
            fold=ints["fold"],
            seed=ints["seed"],
            model=strings["model"],
            row_id=strings["row_id"],
            family_id=strings["family_id"],
            cluster_id=strings["cluster_id"],
            y_true=floats["y_true"],
            y_pred=floats["y_pred"],
        )

    @classmethod
    def from_records(cls, records: Iterable[Mapping[str, Any]]) -> PredictionTable:
        """Build from an iterable of row mappings (e.g. ``DataFrame.to_dict("records")``)."""
        cols: dict[str, list[Any]] = {c: [] for c in PREDICTION_COLUMNS}
        for i, rec in enumerate(records):
            for c in PREDICTION_COLUMNS:
                if c not in rec:
                    raise InputError(f"record {i} lacks column {c!r}")
                cols[c].append(rec[c])
        return cls.from_columns(cols)


def _as_list(values: Sequence[Any] | Any) -> list[Any]:
    if isinstance(values, np.ndarray):
        return list(values.tolist())
    return list(values)


def read_predictions(path: str | Path, delimiter: str | None = None) -> PredictionTable:
    """Read a standardized prediction file (CSV/TSV or Parquet)."""
    cols = read_columns(
        path,
        string_cols=_STRING_COLUMNS,
        int_cols=_INT_COLUMNS,
        float_cols=_FLOAT_COLUMNS,
        delimiter=delimiter,
    )
    return PredictionTable(
        track=cols["track"],
        fold=cols["fold"],
        seed=cols["seed"],
        model=cols["model"],
        row_id=cols["row_id"],
        family_id=cols["family_id"],
        cluster_id=cols["cluster_id"],
        y_true=cols["y_true"],
        y_pred=cols["y_pred"],
    )


# --------------------------------------------------------------------------- #
# Evaluation rosters, panels and the eligibility report
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class EvaluationRoster:
    """The locked rows of one track with their certified outer fold, family and cluster."""

    track: int
    row_ids: tuple[str, ...]
    folds: tuple[int, ...]
    family_ids: tuple[str, ...]
    cluster_ids: tuple[str, ...]

    def __post_init__(self) -> None:
        n = len(self.row_ids)
        if not (len(self.folds) == len(self.family_ids) == len(self.cluster_ids) == n):
            raise InputError("EvaluationRoster fields must have equal lengths")
        if len(set(self.row_ids)) != n:
            raise InputError(f"EvaluationRoster for track {self.track} repeats row ids")


@dataclass(frozen=True)
class ModelRuns:
    """Complete pooled out-of-fold runs of one model on one track.

    ``predictions[r]`` holds run ``r`` (seed ``seeds[r]``) aligned with the
    panel rows. ``missing_seeds`` lists scheduled seeds without a complete,
    eligible run; a model is ``complete`` only when it has none.
    """

    model: str
    deterministic: bool
    seeds: tuple[int, ...]
    predictions: FloatArray
    missing_seeds: tuple[int, ...]

    @property
    def n_runs(self) -> int:
        return len(self.seeds)

    @property
    def complete(self) -> bool:
        return not self.missing_seeds and self.n_runs > 0


@dataclass(frozen=True)
class TrackPanel:
    """All eligible rows of one track, aligned across models and runs.

    Rows are in canonical (sorted ``row_id``) order. ``family`` and ``cluster``
    are codes into ``families`` and ``clusters`` (sorted canonical IDs).
    """

    track: int
    row_ids: tuple[str, ...]
    fold: IntArray
    family: IntArray
    families: tuple[str, ...]
    cluster: IntArray
    clusters: tuple[str, ...]
    y_true: FloatArray
    runs: Mapping[str, ModelRuns] = field(default_factory=dict)

    @property
    def n_rows(self) -> int:
        return len(self.row_ids)

    def abs_errors(self, model: str) -> FloatArray:
        """``|y - y_hat|`` for each complete run of ``model``: shape ``(n_runs, n_rows)``."""
        runs = self.runs[model]
        return np.abs(runs.predictions - self.y_true[None, :])

    def restrict(self, mask: BoolArray) -> TrackPanel:
        """Panel on the rows where ``mask`` is true (codes keep their meaning)."""
        if mask.shape != (self.n_rows,):
            raise ValueError(f"mask must have shape ({self.n_rows},), got {mask.shape}")
        idx = np.flatnonzero(mask)
        runs = {
            name: ModelRuns(
                model=r.model,
                deterministic=r.deterministic,
                seeds=r.seeds,
                predictions=r.predictions[:, idx],
                missing_seeds=r.missing_seeds,
            )
            for name, r in self.runs.items()
        }
        return TrackPanel(
            track=self.track,
            row_ids=tuple(self.row_ids[i] for i in idx.tolist()),
            fold=self.fold[idx],
            family=self.family[idx],
            families=self.families,
            cluster=self.cluster[idx],
            clusters=self.clusters,
            y_true=self.y_true[idx],
            runs=runs,
        )


@dataclass(frozen=True)
class CellStatus:
    """Eligibility of one ``(track, fold, seed, model)`` cell."""

    track: int
    fold: int
    seed: int
    model: str
    status: str
    n_predictions: int
    n_expected: int
    n_missing_rows: int
    n_duplicated_rows: int
    n_unexpected_rows: int
    n_non_finite: int
    reasons: tuple[str, ...]


@dataclass(frozen=True)
class ModelCellCounts:
    """Planned, present, eligible, ineligible and missing cells of one model on one track."""

    track: int
    model: str
    n_planned: int
    n_present: int
    n_eligible: int
    n_ineligible: int
    n_missing: int
    complete_run_seeds: tuple[int, ...]
    incomplete_seeds: tuple[int, ...]


@dataclass(frozen=True)
class RosterSummary:
    """Row, family and cluster counts of a track, reconciled with the locked counts."""

    track: int
    source: str
    n_rows: int
    n_families: int
    n_clusters: int
    expected: RosterCounts | None
    matches_expected: bool | None
    n_rows_with_fold_conflict: int


@dataclass(frozen=True)
class EligibilityReport:
    """Section 11 inventory. ``problem_cells`` lists every cell that is not eligible."""

    n_planned: int
    n_planned_present: int
    n_eligible: int
    n_ineligible: int
    n_missing: int
    n_unplanned_present: int
    by_model: tuple[ModelCellCounts, ...]
    problem_cells: tuple[CellStatus, ...]
    rosters: tuple[RosterSummary, ...]


def _group_reduce_check(keys: IntArray, values: IntArray | FloatArray) -> IntArray:
    """Keys whose values are not all identical."""
    if keys.size == 0:
        return np.zeros(0, dtype=np.int64)
    order = np.lexsort((values, keys))
    k = keys[order]
    v = values[order]
    starts = np.flatnonzero(np.r_[True, k[1:] != k[:-1]])
    lo = np.minimum.reduceat(v, starts)
    hi = np.maximum.reduceat(v, starts)
    return np.asarray(k[starts][lo != hi], dtype=np.int64)


def _first_values(keys: IntArray, values: IntArray | FloatArray, n_keys: int) -> Any:
    out = np.zeros(n_keys, dtype=values.dtype)
    out[keys[::-1]] = values[::-1]
    return out


def _modal_fold(row_pos: IntArray, folds: IntArray, n_rows: int) -> tuple[IntArray, int]:
    """Most common fold per row (lowest fold on ties) and the number of conflicting rows."""
    ref = np.full(n_rows, -1, dtype=np.int64)
    if row_pos.size == 0:
        return ref, 0
    pairs = np.stack([row_pos, folds], axis=1)
    uniq, counts = np.unique(pairs, axis=0, return_counts=True)
    order = np.lexsort((uniq[:, 1], -counts, uniq[:, 0]))
    uniq = uniq[order]
    first = np.r_[True, uniq[1:, 0] != uniq[:-1, 0]]
    ref[uniq[first, 0]] = uniq[first, 1]
    n_distinct = np.bincount(uniq[:, 0], minlength=n_rows)
    return ref, int(np.count_nonzero(n_distinct > 1))


#: Cell reasons that mean a prediction key is repeated, missing or unexpected.
KEY_ERROR_REASONS: tuple[str, ...] = (
    "duplicate_predictions",
    "missing_rows",
    "fold_membership_mismatch",
)


def build_panels(
    table: PredictionTable,
    protocol: Protocol = DEFAULT_PROTOCOL,
    rosters: Mapping[int, EvaluationRoster] | None = None,
    strict: bool = False,
) -> tuple[dict[int, TrackPanel], EligibilityReport]:
    """Check every cell and assemble complete runs into one panel per track.

    Args:
        table: Long-format predictions.
        protocol: Locked design (tracks, folds, seeds, roster).
        rosters: Optional locked evaluation roster per track. When given it
            defines the required rows and their certified folds; otherwise the
            rows are the union of all predicted rows of the track and each
            row's reference fold is its most common fold (conflicts counted).
        strict: Raise instead of marking cells ineligible when any present
            cell repeats a ``(track, fold, seed, model, row_id)`` key, lacks a
            required row, or predicts a row outside its fold
            (:data:`KEY_ERROR_REASONS`). Nothing is scored either way: this
            runs before any loss is computed. Wholly absent cells are still
            reported as ``missing_cell``.

    Returns:
        ``(panels, report)``. A run (model, seed) enters a panel only if all
        its folds are eligible; a cell is eligible when it predicts every
        required row of its fold exactly once with finite values and nothing
        else.

    Raises:
        InputError: If a row's family, cluster or ``y_true`` differs between
            cells, a ``y_true`` is non-finite, predictions disagree with the
            roster on family or cluster, or (``strict``) a key is repeated,
            missing or unexpected.
    """
    rosters = dict(rosters or {})
    model_levels = table.model.levels
    row_levels = table.row_id.levels
    planned_folds = set(protocol.folds)
    planned_seeds = set(protocol.seeds)
    roster_models = set(protocol.roster)

    panels: dict[int, TrackPanel] = {}
    problem_cells: list[CellStatus] = []
    by_model: list[ModelCellCounts] = []
    roster_summaries: list[RosterSummary] = []
    seen_planned: set[tuple[int, int, int, str]] = set()
    n_eligible_planned = n_ineligible_planned = n_unplanned_present = 0
    key_errors: list[str] = []

    track_values = sorted(set(protocol.tracks) | set(np.unique(table.track).tolist()))
    for track in track_values:
        idx = np.flatnonzero(table.track == track)
        row_code = table.row_id.codes[idx]
        fam_code = table.family_id.codes[idx]
        clu_code = table.cluster_id.codes[idx]
        y_true = table.y_true[idx]
        if not np.isfinite(y_true).all():
            bad = int(np.count_nonzero(~np.isfinite(y_true)))
            raise InputError(f"track {track}: {bad} record(s) have a non-finite y_true")
        for name, values in (("family_id", fam_code), ("cluster_id", clu_code), ("y_true", y_true)):
            conflicted = _group_reduce_check(row_code, values)
            if conflicted.size:
                examples = ", ".join(row_levels[c] for c in conflicted[:5].tolist())
                raise InputError(
                    f"track {track}: {conflicted.size} row(s) have conflicting {name} "
                    f"across cells (e.g. {examples})"
                )

        # Universe of required rows, their reference folds and attributes.
        roster = rosters.get(track)
        if roster is not None:
            universe = tuple(sorted(roster.row_ids))
            pos_of_label = {r: i for i, r in enumerate(universe)}
            by_label = {
                r: (f, fam, clu)
                for r, f, fam, clu in zip(
                    roster.row_ids, roster.folds, roster.family_ids, roster.cluster_ids, strict=True
                )
            }
            ref_fold = np.asarray([by_label[r][0] for r in universe], dtype=np.int64)
            fam_labels = [by_label[r][1] for r in universe]
            clu_labels = [by_label[r][2] for r in universe]
            n_fold_conflict = 0
            source = "roster"
        else:
            present = np.unique(row_code)
            universe = tuple(row_levels[c] for c in present.tolist())
            pos_of_label = {r: i for i, r in enumerate(universe)}
            fam_labels = []
            clu_labels = []
            ref_fold = np.zeros(0, dtype=np.int64)
            n_fold_conflict = 0
            source = "predictions"
        n_rows = len(universe)
        pos_of_code = np.full(len(row_levels), -1, dtype=np.int64)
        for code, label in enumerate(row_levels):
            label_pos = pos_of_label.get(label)
            if label_pos is not None:
                pos_of_code[code] = label_pos
        row_pos = pos_of_code[row_code] if row_code.size else np.zeros(0, np.int64)

        in_universe = row_pos >= 0
        first_fam = _first_values(row_pos[in_universe], fam_code[in_universe], n_rows)
        first_clu = _first_values(row_pos[in_universe], clu_code[in_universe], n_rows)
        seen_rows = np.zeros(n_rows, dtype=np.bool_)
        seen_rows[row_pos[in_universe]] = True
        y_panel = np.full(n_rows, np.nan)
        y_panel[row_pos[in_universe]] = y_true[in_universe]

        if roster is None:
            ref_fold, n_fold_conflict = _modal_fold(row_pos, table.fold[idx], n_rows)
            fam_labels = [table.family_id.levels[c] for c in first_fam.tolist()]
            clu_labels = [table.cluster_id.levels[c] for c in first_clu.tolist()]
        else:
            seen_idx = np.flatnonzero(seen_rows)
            for p in seen_idx.tolist():
                pf = table.family_id.levels[int(first_fam[p])]
                pcl = table.cluster_id.levels[int(first_clu[p])]
                if pf != fam_labels[p] or pcl != clu_labels[p]:
                    raise InputError(
                        f"track {track}: row {universe[p]!r} has family/cluster "
                        f"{pf!r}/{pcl!r} in predictions but {fam_labels[p]!r}/"
                        f"{clu_labels[p]!r} in the roster"
                    )

        families = tuple(sorted(set(fam_labels)))
        clusters = tuple(sorted(set(clu_labels)))
        fam_index = {f: i for i, f in enumerate(families)}
        clu_index = {c: i for i, c in enumerate(clusters)}
        family_arr = np.asarray([fam_index[f] for f in fam_labels], dtype=np.int64)
        cluster_arr = np.asarray([clu_index[c] for c in clu_labels], dtype=np.int64)

        expected = protocol.expected_track1 if track == protocol.primary_track else None
        matches = (
            None
            if expected is None
            else (n_rows, len(families), len(clusters))
            == (expected.n_rows, expected.n_families, expected.n_clusters)
        )
        roster_summaries.append(
            RosterSummary(
                track=track,
                source=source,
                n_rows=n_rows,
                n_families=len(families),
                n_clusters=len(clusters),
                expected=expected,
                matches_expected=matches,
                n_rows_with_fold_conflict=n_fold_conflict,
            )
        )
        expected_by_fold = {
            int(f): np.flatnonzero(ref_fold == f) for f in np.unique(ref_fold).tolist()
        }

        # Cells.
        seeds_t = table.seed[idx]
        folds_t = table.fold[idx]
        models_t = table.model.codes[idx]
        preds_t = table.y_pred[idx]
        cell_key = np.stack([models_t, seeds_t, folds_t], axis=1)
        if idx.size:
            cells, inverse = np.unique(cell_key, axis=0, return_inverse=True)
            inverse = np.asarray(inverse).reshape(-1)
        else:
            cells, inverse = np.zeros((0, 3), dtype=np.int64), np.zeros(0, dtype=np.int64)
        order = np.argsort(inverse, kind="stable")
        bounds = np.cumsum(np.bincount(inverse, minlength=len(cells)))
        run_preds: dict[tuple[str, int], FloatArray] = {}
        run_ok_folds: dict[tuple[str, int], set[int]] = {}
        cell_state: dict[tuple[str, int, int], str] = {}
        start = 0
        for c_i, (m_code, seed, fold) in enumerate(cells.tolist()):
            stop = int(bounds[c_i])
            members = order[start:stop]
            start = stop
            model = model_levels[m_code]
            pos = row_pos[members]
            reasons: list[str] = []
            deterministic = model in protocol.deterministic_models
            if fold not in planned_folds:
                reasons.append("unplanned_fold")
            if not deterministic and model in roster_models and seed not in planned_seeds:
                reasons.append("unplanned_seed")
            exp_rows = expected_by_fold.get(int(fold), np.zeros(0, dtype=np.int64))
            valid = pos >= 0
            n_unexpected = int(np.count_nonzero(~valid))
            n_unexpected += int(np.count_nonzero(ref_fold[pos[valid]] != fold))
            if n_unexpected:
                reasons.append("fold_membership_mismatch")
            uniq_pos, counts = np.unique(pos[valid], return_counts=True)
            n_dup = int(np.count_nonzero(counts > 1))
            if n_dup:
                reasons.append("duplicate_predictions")
            n_missing = int(np.setdiff1d(exp_rows, uniq_pos, assume_unique=True).size)
            if n_missing:
                reasons.append("missing_rows")
            n_nonfinite = int(np.count_nonzero(~np.isfinite(preds_t[members])))
            if n_nonfinite:
                reasons.append("non_finite_predictions")
            status = "eligible" if not reasons else "ineligible"
            if strict and any(r in KEY_ERROR_REASONS for r in reasons):
                key_errors.append(
                    f"track={track} fold={fold} seed={seed} model={model}: "
                    f"{n_dup} duplicated, {n_missing} missing, {n_unexpected} unexpected row(s)"
                )
            planned = (
                model in roster_models
                and not deterministic
                and seed in planned_seeds
                and fold in planned_folds
                and track in protocol.tracks
            )
            if planned:
                seen_planned.add((track, fold, seed, model))
                if status == "eligible":
                    n_eligible_planned += 1
                else:
                    n_ineligible_planned += 1
            else:
                n_unplanned_present += 1
            cell_state[(model, seed, fold)] = status
            if status != "eligible":
                problem_cells.append(
                    CellStatus(
                        track=track,
                        fold=fold,
                        seed=seed,
                        model=model,
                        status=status,
                        n_predictions=int(members.size),
                        n_expected=int(exp_rows.size),
                        n_missing_rows=n_missing,
                        n_duplicated_rows=n_dup,
                        n_unexpected_rows=n_unexpected,
                        n_non_finite=n_nonfinite,
                        reasons=tuple(reasons),
                    )
                )
                continue
            key = (model, seed)
            vec = run_preds.get(key)
            if vec is None:
                vec = run_preds[key] = np.full(n_rows, np.nan)
            vec[pos] = preds_t[members]
            run_ok_folds.setdefault(key, set()).add(fold)

        if key_errors:
            shown = "; ".join(key_errors[:5])
            more = f" (+{len(key_errors) - 5} more)" if len(key_errors) > 5 else ""
            raise InputError(
                f"{len(key_errors)} cell(s) with repeated, missing or unexpected prediction "
                f"keys, rejected before scoring: {shown}{more}"
            )

        # Missing planned cells of this track.
        if track in protocol.tracks:
            for model in protocol.roster:
                for seed in protocol.seeds:
                    for fold in protocol.folds:
                        if (model, seed, fold) not in cell_state:
                            problem_cells.append(
                                CellStatus(
                                    track=track,
                                    fold=fold,
                                    seed=seed,
                                    model=model,
                                    status="missing",
                                    n_predictions=0,
                                    n_expected=int(
                                        expected_by_fold.get(fold, np.zeros(0)).size
                                    ),
                                    n_missing_rows=int(
                                        expected_by_fold.get(fold, np.zeros(0)).size
                                    ),
                                    n_duplicated_rows=0,
                                    n_unexpected_rows=0,
                                    n_non_finite=0,
                                    reasons=("missing_cell",),
                                )
                            )

        # Complete runs per model.
        present_models = sorted({model_levels[m] for m in np.unique(models_t).tolist()})
        ordered_models = [m for m in protocol.roster if m in present_models or track in protocol.tracks]
        ordered_models += [m for m in present_models if m not in protocol.roster]
        runs: dict[str, ModelRuns] = {}
        required_folds = set(int(f) for f in protocol.folds)
        for model in ordered_models:
            deterministic = model in protocol.deterministic_models
            seeds_present = sorted({s for (m, s) in run_ok_folds if m == model})
            all_seeds_present = sorted(
                {s for (m, s, _f) in cell_state if m == model}
            )
            if model in roster_models and not deterministic:
                candidate = [s for s in protocol.seeds]
            else:
                candidate = all_seeds_present
            complete = [
                s
                for s in candidate
                if s in seeds_present and run_ok_folds[(model, s)] >= required_folds
            ]
            incomplete = tuple(s for s in candidate if s not in complete)
            if deterministic and len(complete) > 1:
                first = run_preds[(model, complete[0])]
                if not all(np.array_equal(first, run_preds[(model, s)]) for s in complete[1:]):
                    raise InputError(
                        f"track {track}: deterministic model {model} has {len(complete)} "
                        f"differing runs (seeds {complete}); supply exactly one"
                    )
                complete = complete[:1]
                incomplete = ()
            if model in roster_models and not deterministic:
                states = [
                    cell_state.get((model, s, f)) for s in protocol.seeds for f in protocol.folds
                ]
                by_model.append(
                    ModelCellCounts(
                        track=track,
                        model=model,
                        n_planned=len(protocol.seeds) * len(protocol.folds)
                        if track in protocol.tracks
                        else 0,
                        n_present=sum(st is not None for st in states),
                        n_eligible=sum(st == "eligible" for st in states),
                        n_ineligible=sum(st == "ineligible" for st in states),
                        n_missing=sum(st is None for st in states),
                        complete_run_seeds=tuple(complete),
                        incomplete_seeds=incomplete,
                    )
                )
            if not complete:
                continue
            preds = np.stack([run_preds[(model, s)] for s in complete])
            runs[model] = ModelRuns(
                model=model,
                deterministic=deterministic,
                seeds=tuple(complete),
                predictions=preds,
                missing_seeds=incomplete,
            )

        panels[track] = TrackPanel(
            track=track,
            row_ids=universe,
            fold=ref_fold,
            family=family_arr,
            families=families,
            cluster=cluster_arr,
            clusters=clusters,
            y_true=y_panel,
            runs=runs,
        )

    n_planned = protocol.n_planned_cells
    report = EligibilityReport(
        n_planned=n_planned,
        n_planned_present=len(seen_planned),
        n_eligible=n_eligible_planned,
        n_ineligible=n_ineligible_planned,
        n_missing=n_planned - len(seen_planned),
        n_unplanned_present=n_unplanned_present,
        by_model=tuple(by_model),
        problem_cells=tuple(
            sorted(problem_cells, key=lambda c: (c.track, c.model, c.seed, c.fold))
        ),
        rosters=tuple(roster_summaries),
    )
    return panels, report
