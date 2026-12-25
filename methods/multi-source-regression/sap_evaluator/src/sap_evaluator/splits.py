"""Load ``split_assignments.csv`` into fold memberships, rosters and row attributes.

One row per ``(track, fold, row_id)``:

================  ==========================================================
``track``         1 or 2
``fold``          outer fold, 0-4
``row_id``        frozen row identifier
``family_id``     source family
``cluster_id``    global shared-15-gram cluster
``split_role``    ``train``, ``val``, ``test`` or ``purged``
``purge_reason``  optional; reason of a ``purged`` row (blank -> ``unspecified``)
``item_id``       optional exact-item key (enables the shared-item check)
``sequence``      optional raw sequence (enables the shared-15-gram check)
================  ==========================================================

``train_before`` of a fold is ``train | purged``. Each track's locked roster
is every row the file lists for that track, so a row that is never a test
row is reported as missing from the test partition. Everything is checked
before any scoring: a repeated ``(track, fold, row_id)`` key, an unknown
role, or a row whose family, cluster, item or sequence differs between lines
raises :class:`~sap_evaluator.ingest.InputError`.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .certificates import FoldSplit, RowAttributes
from .ingest import Codes, EvaluationRoster, InputError, read_columns

__all__ = ["SPLIT_COLUMNS", "SPLIT_ROLES", "SplitAssignments", "read_splits"]

SPLIT_COLUMNS: tuple[str, ...] = (
    "track",
    "fold",
    "row_id",
    "family_id",
    "cluster_id",
    "split_role",
)
SPLIT_ROLES: tuple[str, ...] = ("train", "val", "test", "purged")
_OPTIONAL = ("purge_reason", "item_id", "sequence")


@dataclass(frozen=True)
class SplitAssignments:
    """Everything the certificates and the evaluation need from the split file."""

    attributes: RowAttributes
    splits: tuple[FoldSplit, ...]
    #: Every row the file lists, per track (the locked roster).
    track_rows: Mapping[int, frozenset[str]]
    #: Test rows with their fold, per track; rows tested twice are left out
    #: here (the certificates report them as repeated).
    rosters: Mapping[int, EvaluationRoster]
    n_records: int
    has_items: bool
    has_sequences: bool


def _consistent(name: str, rows: Codes, values: Codes, n_rows: int) -> tuple[str, ...]:
    """One value per row id, or :class:`InputError` naming the first conflict."""
    first = np.full(n_rows, -1, dtype=np.int64)
    codes = values.codes
    row_codes = rows.codes
    _, idx = np.unique(row_codes, return_index=True)
    first[row_codes[idx]] = codes[idx]
    conflict = np.flatnonzero(first[row_codes] != codes)
    if conflict.size:
        i = int(conflict[0])
        row = rows.levels[int(row_codes[i])]
        raise InputError(
            f"row {row!r} has conflicting {name}: "
            f"{values.levels[int(first[row_codes[i]])]!r} vs {values.levels[int(codes[i])]!r}"
        )
    return tuple(values.levels[int(c)] for c in first.tolist())


def read_splits(path: str | Path, delimiter: str | None = None) -> SplitAssignments:
    """Read and validate a split-assignment file (CSV/TSV or Parquet)."""
    cols = read_columns(
        path,
        string_cols=("row_id", "family_id", "cluster_id", "split_role"),
        int_cols=("track", "fold"),
        optional_string_cols=_OPTIONAL,
        delimiter=delimiter,
    )
    track = cols["track"]
    fold = cols["fold"]
    row_id: Codes = cols["row_id"]
    role: Codes = cols["split_role"]
    n = len(row_id)
    if n == 0:
        raise InputError(f"{path} has no split assignments")
    role_names = [r.lower() for r in role.levels]
    unknown = sorted(set(role_names) - set(SPLIT_ROLES))
    if unknown:
        raise InputError(
            f"unknown split_role value(s) {', '.join(map(repr, unknown))}; "
            f"expected one of {', '.join(SPLIT_ROLES)}"
        )
    role_code = np.asarray([SPLIT_ROLES.index(r) for r in role_names], dtype=np.int64)[role.codes]

    n_row_levels = len(row_id.levels)
    keys = np.stack([track, fold, row_id.codes], axis=1)
    _, first_index, counts = np.unique(keys, axis=0, return_index=True, return_counts=True)
    if first_index.size != n:
        i = int(first_index[np.flatnonzero(counts > 1)[0]])
        raise InputError(
            f"duplicate split assignment for (track={int(track[i])}, fold={int(fold[i])}, "
            f"row_id={row_id.levels[int(row_id.codes[i])]!r}); each key must appear once"
        )

    families = _consistent("family_id", row_id, cols["family_id"], n_row_levels)
    clusters = _consistent("cluster_id", row_id, cols["cluster_id"], n_row_levels)
    has_items = "item_id" in cols and "item_id__has_blank" not in cols
    has_sequences = "sequence" in cols and "sequence__has_blank" not in cols
    items = _consistent("item_id", row_id, cols["item_id"], n_row_levels) if has_items else None
    sequences = (
        _consistent("sequence", row_id, cols["sequence"], n_row_levels) if has_sequences else None
    )
    attributes = RowAttributes(
        row_ids=row_id.levels,
        family_ids=families,
        cluster_ids=clusters,
        item_ids=items,
        sequences=sequences,
    )

    reasons: Codes | None = cols.get("purge_reason")
    order = np.lexsort((row_id.codes, fold, track))
    splits: list[FoldSplit] = []
    track_rows: dict[int, set[str]] = {}
    tested: dict[int, dict[str, list[int]]] = {}
    members: dict[tuple[int, int], dict[str, list[str]]] = {}
    purged: dict[tuple[int, int], dict[str, str]] = {}
    levels = row_id.levels
    for i in order.tolist():
        t, k = int(track[i]), int(fold[i])
        r = levels[int(row_id.codes[i])]
        track_rows.setdefault(t, set()).add(r)
        groups = members.setdefault((t, k), {name: [] for name in SPLIT_ROLES})
        purged.setdefault((t, k), {})
        role_name = SPLIT_ROLES[int(role_code[i])]
        groups[role_name].append(r)
        if role_name == "purged":
            reason = "" if reasons is None else reasons.levels[int(reasons.codes[i])]
            purged[(t, k)][r] = reason or "unspecified"
        elif role_name == "test":
            tested.setdefault(t, {}).setdefault(r, []).append(k)
    for (t, k), groups in sorted(members.items()):
        splits.append(
            FoldSplit(
                track=t,
                fold=k,
                train=frozenset(groups["train"]),
                validation=frozenset(groups["val"]),
                test=tuple(groups["test"]),
                purged=purged[(t, k)],
            )
        )
    family_of = dict(zip(attributes.row_ids, families, strict=True))
    cluster_of = dict(zip(attributes.row_ids, clusters, strict=True))
    rosters: dict[int, EvaluationRoster] = {}
    for t, by_row in sorted(tested.items()):
        once = sorted(r for r, ks in by_row.items() if len(ks) == 1)
        rosters[t] = EvaluationRoster(
            track=t,
            row_ids=tuple(once),
            folds=tuple(by_row[r][0] for r in once),
            family_ids=tuple(family_of[r] for r in once),
            cluster_ids=tuple(cluster_of[r] for r in once),
        )
    return SplitAssignments(
        attributes=attributes,
        splits=tuple(splits),
        track_rows={t: frozenset(rows) for t, rows in track_rows.items()},
        rosters=rosters,
        n_records=n,
        has_items=has_items,
        has_sequences=has_sequences,
    )
