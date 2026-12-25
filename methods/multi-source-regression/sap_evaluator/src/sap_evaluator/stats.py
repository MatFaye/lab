"""Numerical building blocks with no dependency beyond NumPy.

* Student-t CDF and quantile through the regularized incomplete beta function
  (Lentz continued fraction), so ``t_{8, 0.9875}`` is computed to full double
  precision instead of being hard-coded (section 7).
* Midranks, midrank Spearman correlation and exact pair counts for
  concordance and Kendall's ``tau_b``. Undefined coefficients are ``None``,
  never ``0.0`` (section 9).
* A midpoint median that averages the two central values for even counts.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

__all__ = [
    "BoolArray",
    "FloatArray",
    "IntArray",
    "PairCounts",
    "UnionFind",
    "is_constant",
    "kendall_tau_b",
    "median_midpoint",
    "midranks",
    "pair_counts",
    "regularized_incomplete_beta",
    "spearman",
    "student_t_cdf",
    "student_t_ppf",
]

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int64]
BoolArray = npt.NDArray[np.bool_]

_FPMIN = 1e-300
_CF_EPS = 1e-16
_CF_MAXIT = 1000


# --------------------------------------------------------------------------- #
# Student t
# --------------------------------------------------------------------------- #
def _beta_continued_fraction(a: float, b: float, x: float) -> float:
    """Continued fraction for the incomplete beta function (modified Lentz)."""
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    d = 1.0 / (d if abs(d) >= _FPMIN else _FPMIN)
    h = d
    for m in range(1, _CF_MAXIT + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) >= _FPMIN else _FPMIN)
        c = 1.0 + aa / c
        c = c if abs(c) >= _FPMIN else _FPMIN
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) >= _FPMIN else _FPMIN)
        c = 1.0 + aa / c
        c = c if abs(c) >= _FPMIN else _FPMIN
        delta = d * c
        h *= delta
        if abs(delta - 1.0) <= _CF_EPS:
            return h
    raise ArithmeticError(f"incomplete beta continued fraction did not converge (a={a}, b={b})")


def regularized_incomplete_beta(x: float, a: float, b: float) -> float:
    """``I_x(a, b)`` for ``0 <= x <= 1`` and ``a, b > 0``."""
    if not (a > 0.0 and b > 0.0):
        raise ValueError(f"need a > 0 and b > 0, got a={a}, b={b}")
    if not 0.0 <= x <= 1.0:
        raise ValueError(f"need 0 <= x <= 1, got {x}")
    if x == 0.0 or x == 1.0:
        return x
    log_front = (
        math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log1p(-x)
    )
    front = math.exp(log_front)
    if x < (a + 1.0) / (a + b + 2.0):
        return front * _beta_continued_fraction(a, b, x) / a
    return 1.0 - front * _beta_continued_fraction(b, a, 1.0 - x) / b


def _t_upper_tail(t: float, df: float) -> float:
    """``P(T > t)`` for ``t >= 0``."""
    x = df / (df + t * t)
    return 0.5 * regularized_incomplete_beta(x, df / 2.0, 0.5)


def student_t_cdf(t: float, df: float) -> float:
    """CDF of Student's t with ``df > 0`` degrees of freedom."""
    if not df > 0.0:
        raise ValueError(f"df must be > 0, got {df}")
    if math.isnan(t):
        return math.nan
    if math.isinf(t):
        return 1.0 if t > 0 else 0.0
    tail = _t_upper_tail(abs(t), df)
    return 1.0 - tail if t > 0 else tail


def student_t_ppf(p: float, df: float) -> float:
    """Quantile of Student's t, found by bisection on the upper tail to the last ulp.

    For ``p > 0.5`` it solves ``P(T > t) = 1 - p`` on ``t >= 0`` working in the
    tail, so there is no cancellation for quantiles such as 0.9875.
    """
    if not df > 0.0:
        raise ValueError(f"df must be > 0, got {df}")
    if not 0.0 < p < 1.0:
        raise ValueError(f"p must be in (0, 1), got {p}")
    if p == 0.5:
        return 0.0
    if p < 0.5:
        return -student_t_ppf(1.0 - p, df)
    q = 1.0 - p
    lo, hi = 0.0, 1.0
    while _t_upper_tail(hi, df) > q:
        lo, hi = hi, hi * 2.0
        if math.isinf(hi):
            return math.inf
    for _ in range(2000):
        mid = 0.5 * (lo + hi)
        if mid <= lo or mid >= hi:
            break
        if _t_upper_tail(mid, df) > q:
            lo = mid
        else:
            hi = mid
    return hi


# --------------------------------------------------------------------------- #
# Ranks and correlation
# --------------------------------------------------------------------------- #
def _as_float_vector(values: npt.ArrayLike, name: str) -> FloatArray:
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional, got shape {arr.shape}")
    return arr


def is_constant(values: npt.ArrayLike) -> bool:
    """True when every value is equal (an empty vector counts as constant)."""
    arr = _as_float_vector(values, "values")
    return arr.size == 0 or bool(np.min(arr) == np.max(arr))


def midranks(values: npt.ArrayLike) -> FloatArray:
    """1-based ranks with tied values sharing the average of their positions."""
    arr = _as_float_vector(values, "values")
    n = arr.size
    out = np.empty(n, dtype=np.float64)
    if n == 0:
        return out
    order = np.argsort(arr, kind="mergesort")
    ordered = arr[order]
    new_group = np.empty(n, dtype=np.bool_)
    new_group[0] = True
    new_group[1:] = ordered[1:] != ordered[:-1]
    starts = np.flatnonzero(new_group)
    ends = np.append(starts[1:], n)
    average = (starts + ends - 1) / 2.0 + 1.0
    out[order] = np.repeat(average, ends - starts)
    return out


def spearman(x: npt.ArrayLike, y: npt.ArrayLike) -> float | None:
    """Midrank Spearman correlation; ``None`` when undefined.

    Undefined means fewer than two pairs, a non-finite value, or a constant
    input on either side (for example a fold-constant median predictor).
    """
    xa = _as_float_vector(x, "x")
    ya = _as_float_vector(y, "y")
    if xa.size != ya.size:
        raise ValueError(f"x and y differ in length: {xa.size} vs {ya.size}")
    if xa.size < 2 or not (np.isfinite(xa).all() and np.isfinite(ya).all()):
        return None
    if is_constant(xa) or is_constant(ya):
        return None
    rx = midranks(xa)
    ry = midranks(ya)
    dx = rx - rx.mean()
    dy = ry - ry.mean()
    denom = math.sqrt(float(np.dot(dx, dx)) * float(np.dot(dy, dy)))
    if denom == 0.0:
        return None
    return max(-1.0, min(1.0, float(np.dot(dx, dy)) / denom))


@dataclass(frozen=True)
class PairCounts:
    """Exact classification of all ``n (n - 1) / 2`` unordered pairs.

    ``ties_prediction_only`` are pairs with unequal outcomes and tied
    predictions (``T_p`` of section 12); ``ties_outcome_only`` the reverse;
    ``ties_both`` pairs tied on both sides.
    """

    n: int
    n_pairs: int
    concordant: int
    discordant: int
    ties_prediction_only: int
    ties_outcome_only: int
    ties_both: int

    @property
    def n_unequal_outcome_pairs(self) -> int:
        """Denominator ``C + D + T_p`` of the concordance ``A_h``."""
        return self.concordant + self.discordant + self.ties_prediction_only

    @property
    def concordance(self) -> float | None:
        """``(C + T_p / 2) / (C + D + T_p)``, ``None`` without an unequal-outcome pair."""
        denom = self.n_unequal_outcome_pairs
        if denom == 0:
            return None
        return (self.concordant + 0.5 * self.ties_prediction_only) / denom


def pair_counts(outcome: npt.ArrayLike, prediction: npt.ArrayLike, block: int = 1024) -> PairCounts:
    """Count concordant, discordant and tied pairs exactly (blocked ``O(n^2)``).

    Blocks of ``block`` rows are compared against all later rows, so memory is
    ``O(block * n)``. Inputs must be finite.
    """
    y = _as_float_vector(outcome, "outcome")
    p = _as_float_vector(prediction, "prediction")
    if y.size != p.size:
        raise ValueError(f"outcome and prediction differ in length: {y.size} vs {p.size}")
    if not (np.isfinite(y).all() and np.isfinite(p).all()):
        raise ValueError("pair_counts needs finite outcomes and predictions")
    if block < 1:
        raise ValueError(f"block must be >= 1, got {block}")
    n = y.size
    conc = disc = t_pred = t_out = t_both = 0
    for start in range(0, n, block):
        stop = min(start + block, n)
        if stop >= n and start + 1 >= n:
            break
        cols = slice(start + 1, n)
        sy = np.sign(y[None, cols] - y[start:stop, None])
        sp = np.sign(p[None, cols] - p[start:stop, None])
        i_idx = np.arange(start, stop)[:, None]
        j_idx = np.arange(start + 1, n)[None, :]
        upper = j_idx > i_idx
        prod = sy * sp
        y_tie = sy == 0
        p_tie = sp == 0
        conc += int(np.count_nonzero((prod > 0) & upper))
        disc += int(np.count_nonzero((prod < 0) & upper))
        t_pred += int(np.count_nonzero(p_tie & ~y_tie & upper))
        t_out += int(np.count_nonzero(y_tie & ~p_tie & upper))
        t_both += int(np.count_nonzero(y_tie & p_tie & upper))
    return PairCounts(
        n=n,
        n_pairs=n * (n - 1) // 2,
        concordant=conc,
        discordant=disc,
        ties_prediction_only=t_pred,
        ties_outcome_only=t_out,
        ties_both=t_both,
    )


def kendall_tau_b(counts: PairCounts) -> float | None:
    """Kendall's ``tau_b`` from pair counts; ``None`` if either side is all ties."""
    n0 = counts.n_pairs
    n_pred_ties = counts.ties_prediction_only + counts.ties_both
    n_out_ties = counts.ties_outcome_only + counts.ties_both
    denom = (n0 - n_pred_ties) * (n0 - n_out_ties)
    if denom <= 0:
        return None
    return (counts.concordant - counts.discordant) / math.sqrt(denom)


def median_midpoint(values: npt.ArrayLike) -> float:
    """Median averaging the two central values for even counts; raises on empty input."""
    arr = _as_float_vector(values, "values")
    if arr.size == 0:
        raise ValueError("median of an empty vector is undefined")
    ordered = np.sort(arr)
    mid = arr.size // 2
    if arr.size % 2:
        return float(ordered[mid])
    return float(ordered[mid - 1] / 2.0 + ordered[mid] / 2.0)


# --------------------------------------------------------------------------- #
# Union-Find
# --------------------------------------------------------------------------- #
class UnionFind:
    """Disjoint-set forest with union by size and path compression."""

    __slots__ = ("_parent", "_size")

    def __init__(self, n: int = 0) -> None:
        self._parent: list[int] = list(range(n))
        self._size: list[int] = [1] * n

    def __len__(self) -> int:
        return len(self._parent)

    def add(self) -> int:
        """Create a singleton set and return its id."""
        node = len(self._parent)
        self._parent.append(node)
        self._size.append(1)
        return node

    def find(self, node: int) -> int:
        """Root of ``node``'s set, compressing the path."""
        parent = self._parent
        root = node
        while parent[root] != root:
            root = parent[root]
        while node != root:
            parent[node], node = root, parent[node]
        return root

    def union(self, a: int, b: int) -> None:
        """Merge the sets holding ``a`` and ``b``."""
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return
        if self._size[ra] < self._size[rb]:
            ra, rb = rb, ra
        self._parent[rb] = ra
        self._size[ra] += self._size[rb]
