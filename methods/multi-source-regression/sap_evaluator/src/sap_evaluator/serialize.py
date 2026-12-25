"""Strict-JSON serialization in which every undefined value becomes ``"NA"``.

Analysis code uses ``None`` (or a float NaN from NumPy) for undefined
quantities, such as a Spearman coefficient on a constant predictor. The plan
forbids substituting zero for those (section 9), so :func:`to_jsonable` maps
``None``, NaN and +/-Inf to the string ``"NA"`` and never to a number.
"""

from __future__ import annotations

import dataclasses
import json
import math
from collections.abc import Mapping
from enum import Enum
from typing import Any

import numpy as np

__all__ = ["NA", "dumps", "is_na", "to_jsonable"]

#: Serialized marker for an undefined statistic.
NA = "NA"


def is_na(value: Any) -> bool:
    """True for ``None``, ``"NA"``, NaN and +/-Inf."""
    if value is None or (isinstance(value, str) and value == NA):
        return True
    if isinstance(value, (float, np.floating)):
        return not math.isfinite(float(value))
    return False


def to_jsonable(obj: Any) -> Any:
    """Convert ``obj`` to plain JSON types, writing undefined values as ``"NA"``.

    Dataclasses become dicts of their fields, enums their values, NumPy
    scalars and arrays Python numbers and lists, tuples and sets lists (sets
    sorted), and mapping keys strings.
    """
    if obj is None:
        return NA
    if isinstance(obj, Enum):
        return to_jsonable(obj.value)
    if isinstance(obj, (bool, np.bool_)):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        number = float(obj)
        return number if math.isfinite(number) else NA
    if isinstance(obj, str):
        return obj
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return {f.name: to_jsonable(getattr(obj, f.name)) for f in dataclasses.fields(obj)}
    if isinstance(obj, Mapping):
        return {str(to_jsonable(k)): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, np.ndarray):
        return [to_jsonable(v) for v in obj.tolist()]
    if isinstance(obj, (set, frozenset)):
        return [to_jsonable(v) for v in sorted(obj, key=str)]
    if isinstance(obj, (list, tuple)):
        return [to_jsonable(v) for v in obj]
    raise TypeError(f"cannot serialize {type(obj).__name__}: {obj!r}")


def dumps(obj: Any, indent: int | None = 2) -> str:
    """Serialize ``obj`` with :func:`to_jsonable` to strict JSON (no NaN tokens)."""
    return json.dumps(to_jsonable(obj), indent=indent, allow_nan=False, sort_keys=False)
