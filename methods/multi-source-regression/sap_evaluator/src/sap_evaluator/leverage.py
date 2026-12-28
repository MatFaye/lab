"""Design-side weighting sensitivity, conditional on an already fixed grouping."""

from __future__ import annotations

import csv
import gzip
import math
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from .ingest import InputError


@dataclass(frozen=True)
class FamilyLeverage:
    n_g: int
    row_share: float
    weight_share: float
    leverage: float


@dataclass(frozen=True)
class LeverageReport:
    n_rows: int
    n_families: int
    tau2: float | str
    max_leverage: float
    families: dict[str, FamilyLeverage]


def leverage_report(sizes: Mapping[str, int], tau2: float = math.inf) -> LeverageReport:
    """Compute Proposition 1 at a fixed working variance ratio (0=row, +inf=family).

    The ratio is measured in units of the working row variance. There is no
    estimation of variance components, outcome-dependent tuning or model scoring.
    """
    if not sizes:
        raise InputError("expected at least one family")
    if math.isnan(tau2) or tau2 < 0:
        raise InputError("tau2 must be nonnegative or inf")
    weights = {}
    for family, n in sizes.items():
        if not family.strip() or not isinstance(n, int) or isinstance(n, bool) or n < 1:
            raise InputError("expected nonempty family_id and positive integer n_g")
        weights[family] = 1.0 if math.isinf(tau2) else 1.0 / (1.0 / n + tau2)
    total = sum(sizes.values())
    normalizer = math.fsum(weights.values())
    families = {}
    for family, n in sorted(sizes.items()):
        row_share = n / total
        share = row_share if tau2 == 0 else weights[family] / normalizer
        families[family] = FamilyLeverage(n, row_share, share, share / row_share)
    return LeverageReport(
        total,
        len(sizes),
        "inf" if math.isinf(tau2) else tau2,
        max(entry.leverage for entry in families.values()),
        families,
    )


def read_family_sizes(path: Path, *, roster: bool = False) -> dict[str, int]:
    """Read family_id,n_g or count each Track 1 test ID once across outer folds."""
    required = {"track", "row_id", "family_id", "outer_role"} if roster else {"family_id", "n_g"}
    sizes: Counter[str] = Counter()
    members: dict[str, str] = {}
    tested: set[str] = set()
    with (
        gzip.open(path, "rt", encoding="utf-8-sig", newline="")
        if path.suffix == ".gz"
        else path.open(encoding="utf-8-sig", newline="")
    ) as handle:
        reader = csv.DictReader(handle, strict=True)
        fields = reader.fieldnames or []
        if len(fields) != len(set(fields)) or not required.issubset(fields):
            raise InputError(f"expected unique CSV headers including {sorted(required)}")
        if not roster and set(fields) != required:
            raise InputError("sizes CSV must contain only family_id,n_g")
        for row in reader:
            if None in row or any(row[key] is None for key in required):
                raise InputError(f"malformed CSV record at line {reader.line_num}")
            if roster and row["track"] != "s5_leave_family":
                continue
            family = row["family_id"].strip()
            if not roster:
                if family in sizes:
                    raise InputError(f"duplicate family_id at line {reader.line_num}")
                sizes[family] = int(row["n_g"])
                continue
            # row_id is an opaque identifier. Do not parse its embedded metadata.
            rid = row["row_id"].strip()
            if not rid or members.setdefault(rid, family) != family:
                raise InputError(f"empty row_id or inconsistent family at line {reader.line_num}")
            if row["outer_role"] == "test":
                if rid in tested:
                    raise InputError(f"duplicate Track 1 test row at line {reader.line_num}")
                tested.add(rid)
                sizes[family] += 1
    if len(tested) != len(members):
        raise InputError("missing Track 1 test assignment")
    return dict(sizes)
