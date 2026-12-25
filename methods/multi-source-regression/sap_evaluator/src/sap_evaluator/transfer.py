"""Benchmark B: frozen zero-shot table and the separate supervised-calibration table.

Zero-shot (section 12). Each frozen A fit is scored separately on identical B
rows and metrics are averaged with equal weight over fits. Within each
comparable stratum ``h``, among pairs with unequal outcomes, ``C_h``
concordant, ``D_h`` discordant and ``T_p,h`` prediction-tied pairs give

``A_h = (C_h + T_p,h / 2) / (C_h + D_h + T_p,h)``,

averaged equally over strata with at least one unequal-outcome pair, so a
constant score gets exactly 0.5. Kendall ``tau_b``, midrank Spearman (pooled and
within strata), raw MAE, mean signed error (prediction minus target) and the
median residual are also reported; undefined coefficients are ``None``
(``"NA"``) with counts. ``Recall@k`` and ``NDCG@k`` are tie-aware (expected
values under uniform random tie-breaking) and flagged exploratory, because
the plan fixes no retrieval budget.

Supervised target calibration (section 13) never feeds the zero-shot table.
B rows linked by family, exact item or global cluster form intact groups,
assigned in descending size (ties by canonical ID) to the currently smallest
of up to five folds. For each fit and held-out fold the parameters are
estimated on the complementary folds only: identity, shift-only (``b = 1``),
affine ``min sum |y - a - b p|`` with ``b >= 0`` (smallest optimal slope,
midpoint-median intercept) and the calibration-set median. Held-out losses
are pooled per fit, then averaged over fits, giving
``G_calibration = MAE_raw - MAE_affine`` and
``G_predictive = MAE_median - MAE_affine`` on identical held-out rows.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt

from .ingest import InputError, encode_strings
from .protocol import DEFAULT_PROTOCOL, Protocol
from .stats import (
    FloatArray,
    IntArray,
    UnionFind,
    kendall_tau_b,
    median_midpoint,
    pair_counts,
    spearman,
)

__all__ = [
    "AffineFit",
    "CalibrationFold",
    "CalibrationModelRow",
    "CalibrationTable",
    "ExternalPanel",
    "FitZeroShot",
    "StrictSubset",
    "StratumConcordance",
    "ZeroShotModelRow",
    "ZeroShotTable",
    "assign_calibration_folds",
    "calibration_groups",
    "fit_constant",
    "fit_l1_affine",
    "fit_shift",
    "ndcg_at_k",
    "pooled_stratum_concordance",
    "recall_at_k",
    "strict_transfer_subset",
    "stratum_concordance",
    "supervised_calibration_table",
    "zero_shot_fit",
    "zero_shot_table",
]


# --------------------------------------------------------------------------- #
# Input panel
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class ExternalPanel:
    """Benchmark B rows with every frozen fit's scores, rows in canonical order.

    ``predictions[model]`` has shape ``(n_fits, n_rows)``; ``fits[model][r]`` is
    the ``(fold, seed)`` of A checkpoint ``r``.
    """

    row_ids: tuple[str, ...]
    y_true: FloatArray
    strata: tuple[str, ...]
    predictions: Mapping[str, FloatArray]
    fits: Mapping[str, tuple[tuple[int, int], ...]]
    family_ids: tuple[str, ...] | None = None
    item_ids: tuple[str, ...] | None = None
    cluster_ids: tuple[str, ...] | None = None

    @property
    def n_rows(self) -> int:
        return len(self.row_ids)

    @classmethod
    def from_columns(cls, columns: Mapping[str, Sequence[Any] | Any]) -> ExternalPanel:
        """Build from long columns ``model, fold, seed, row_id, stratum, y_true, y_pred``.

        Optional ``family_id``, ``item_id``, ``cluster_id`` enable calibration
        grouping. Every fit must score every row exactly once with a finite value.
        """
        required = ("model", "fold", "seed", "row_id", "stratum", "y_true", "y_pred")
        missing = [c for c in required if c not in columns]
        if missing:
            raise InputError(f"missing column(s): {', '.join(missing)}")
        model = encode_strings(list(columns["model"]), "model")
        row = encode_strings(list(columns["row_id"]), "row_id")
        fold = np.asarray(columns["fold"], dtype=np.int64)
        seed = np.asarray(columns["seed"], dtype=np.int64)
        y_true = np.asarray(columns["y_true"], dtype=np.float64)
        y_pred = np.asarray(columns["y_pred"], dtype=np.float64)
        strata_raw = [str(v).strip() for v in columns["stratum"]]
        n_rows = len(row.levels)
        if not np.isfinite(y_true).all():
            raise InputError("y_true has non-finite values")

        def per_row(values: Sequence[Any], name: str) -> tuple[str, ...]:
            out: list[str | None] = [None] * n_rows
            for code, v in zip(row.codes.tolist(), values, strict=True):
                text = str(v).strip()
                if out[code] is None:
                    out[code] = text
                elif out[code] != text:
                    raise InputError(f"row {row.levels[code]!r} has conflicting {name}")
            return tuple(v or "" for v in out)

        strata = per_row(strata_raw, "stratum")
        y_row = np.full(n_rows, np.nan)
        for code, v in zip(row.codes.tolist(), y_true.tolist(), strict=True):
            if math.isnan(y_row[code]):
                y_row[code] = v
            elif y_row[code] != v:
                raise InputError(f"row {row.levels[code]!r} has conflicting y_true")
        optional = {
            name: per_row(list(columns[name]), name) if name in columns else None
            for name in ("family_id", "item_id", "cluster_id")
        }
        predictions: dict[str, FloatArray] = {}
        fits: dict[str, tuple[tuple[int, int], ...]] = {}
        for m_code, m_name in enumerate(model.levels):
            sel = np.flatnonzero(model.codes == m_code)
            keys = sorted({(int(f), int(s)) for f, s in zip(fold[sel], seed[sel], strict=True)})
            mat = np.full((len(keys), n_rows), np.nan)
            seen = np.zeros((len(keys), n_rows), dtype=np.int64)
            index = {k: i for i, k in enumerate(keys)}
            for i in sel.tolist():
                r = index[(int(fold[i]), int(seed[i]))]
                mat[r, row.codes[i]] = y_pred[i]
                seen[r, row.codes[i]] += 1
            if not (seen == 1).all() or not np.isfinite(mat).all():
                bad = [keys[r] for r in range(len(keys)) if not (seen[r] == 1).all()]
                raise InputError(
                    f"model {m_name}: fits {bad[:5]} do not score every B row exactly once "
                    "with a finite value"
                )
            predictions[m_name] = mat
            fits[m_name] = tuple(keys)
        return cls(
            row_ids=row.levels,
            y_true=y_row,
            strata=strata,
            predictions=predictions,
            fits=fits,
            family_ids=optional["family_id"],
            item_ids=optional["item_id"],
            cluster_ids=optional["cluster_id"],
        )


# --------------------------------------------------------------------------- #
# Zero-shot metrics
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class StratumConcordance:
    """Pair counts and ``A_h`` of one stratum for one fit."""

    stratum: str
    n_rows: int
    n_unequal_outcome_pairs: int
    concordant: int
    discordant: int
    prediction_ties: int
    concordance: float | None
    kendall_tau_b: float | None
    spearman: float | None


def _strata_index(strata: Sequence[str]) -> dict[str, IntArray]:
    labels = np.asarray(strata, dtype=object)
    return {
        s: np.flatnonzero(labels == s).astype(np.int64)
        for s in sorted(set(strata))
    }


def stratum_concordance(
    y: npt.ArrayLike, p: npt.ArrayLike, strata: Sequence[str]
) -> tuple[tuple[StratumConcordance, ...], float | None, int]:
    """Per-stratum concordance and its equal-weight mean over eligible strata."""
    ya = np.asarray(y, dtype=np.float64)
    pa = np.asarray(p, dtype=np.float64)
    rows: list[StratumConcordance] = []
    for s, idx in _strata_index(strata).items():
        counts = pair_counts(ya[idx], pa[idx])
        rows.append(
            StratumConcordance(
                stratum=s,
                n_rows=int(idx.size),
                n_unequal_outcome_pairs=counts.n_unequal_outcome_pairs,
                concordant=counts.concordant,
                discordant=counts.discordant,
                prediction_ties=counts.ties_prediction_only,
                concordance=counts.concordance,
                kendall_tau_b=kendall_tau_b(counts),
                spearman=spearman(pa[idx], ya[idx]),
            )
        )
    eligible = [r.concordance for r in rows if r.concordance is not None]
    mean = math.fsum(eligible) / len(eligible) if eligible else None
    return tuple(rows), mean, len(eligible)


def pooled_stratum_concordance(rows: Sequence[StratumConcordance]) -> float | None:
    """Within-stratum pairs pooled across strata: ``sum(C + T/2) / sum(C + D + T)``.

    Reported next to the plan's equal-stratum mean, never instead of it: large
    strata dominate the pooled value. ``None`` when no stratum has a pair.
    """
    c = sum(r.concordant for r in rows)
    d = sum(r.discordant for r in rows)
    t = sum(r.prediction_ties for r in rows)
    total = c + d + t
    return (c + 0.5 * t) / total if total else None


def _topk_membership(scores: FloatArray, k: int) -> FloatArray:
    """Probability that each item is in the top ``k`` under random tie-breaking."""
    asc = np.sort(scores)
    n = scores.size
    right = np.searchsorted(asc, scores, side="right")
    left = np.searchsorted(asc, scores, side="left")
    n_above = n - right
    n_equal = right - left
    slots = np.clip(k - n_above, 0, n_equal)
    return np.asarray(slots / n_equal, dtype=np.float64)


def recall_at_k(y: npt.ArrayLike, p: npt.ArrayLike, k: int) -> float:
    """Expected ``|top-k(p) & top-k(y)| / k`` with tie-aware membership on both sides."""
    ya = np.asarray(y, dtype=np.float64)
    pa = np.asarray(p, dtype=np.float64)
    if not 0 < k <= ya.size:
        raise ValueError(f"need 0 < k <= n, got k={k}, n={ya.size}")
    return float(np.dot(_topk_membership(pa, k), _topk_membership(ya, k)) / k)


def ndcg_at_k(y: npt.ArrayLike, p: npt.ArrayLike, k: int) -> float | None:
    """Tie-aware NDCG@k with linear gains ``y >= 0``; ``None`` when the ideal DCG is zero."""
    ya = np.asarray(y, dtype=np.float64)
    pa = np.asarray(p, dtype=np.float64)
    if not 0 < k <= ya.size:
        raise ValueError(f"need 0 < k <= n, got k={k}, n={ya.size}")
    if (ya < 0).any():
        raise ValueError("NDCG gains must be non-negative")
    n = ya.size
    discount = np.zeros(n)
    discount[:k] = 1.0 / np.log2(np.arange(k) + 2.0)
    ideal = float(np.dot(np.sort(ya)[::-1], discount))
    if ideal == 0.0:
        return None
    order = np.argsort(-pa, kind="mergesort")
    ps = pa[order]
    gs = ya[order]
    starts = np.flatnonzero(np.r_[True, ps[1:] != ps[:-1]])
    ends = np.r_[starts[1:], n]
    cum = np.r_[0.0, np.cumsum(discount)]
    dcg = 0.0
    for a, b in zip(starts.tolist(), ends.tolist(), strict=True):
        dcg += float(gs[a:b].mean()) * float(cum[b] - cum[a])
    return dcg / ideal


@dataclass(frozen=True)
class FitZeroShot:
    """Zero-shot metrics of one frozen A fit on Benchmark B."""

    model: str
    fold: int
    seed: int
    concordance: float | None
    n_eligible_strata: int
    #: Supplementary: within-stratum pairs pooled (not the plan's estimand).
    concordance_pooled_pairs: float | None
    kendall_tau_b: float | None
    kendall_tau_b_within_strata: float | None
    n_strata_tau_defined: int
    spearman: float | None
    spearman_within_strata: float | None
    n_strata_spearman_defined: int
    mae: float
    mean_signed_error: float
    median_residual: float
    recall_at_k: dict[int, float | None]
    ndcg_at_k: dict[int, float | None]
    n_strata_retrieval: dict[int, int]
    strata: tuple[StratumConcordance, ...]


def _mean_defined(values: Sequence[float | None]) -> tuple[float | None, int]:
    defined = [v for v in values if v is not None]
    return (math.fsum(defined) / len(defined) if defined else None), len(defined)


def zero_shot_fit(
    model: str,
    fit: tuple[int, int],
    y: FloatArray,
    p: FloatArray,
    strata: Sequence[str],
    ks: Sequence[int] = (),
) -> FitZeroShot:
    """Every zero-shot metric for one fit."""
    rows, conc, n_eligible = stratum_concordance(y, p, strata)
    pooled = pair_counts(y, p)
    tau_within, n_tau = _mean_defined([r.kendall_tau_b for r in rows])
    rho_within, n_rho = _mean_defined([r.spearman for r in rows])
    residual = p - y
    eligible_strata = {r.stratum for r in rows if r.concordance is not None}
    index = _strata_index(strata)
    recall: dict[int, float | None] = {}
    ndcg: dict[int, float | None] = {}
    n_retrieval: dict[int, int] = {}
    for k in ks:
        r_vals: list[float | None] = []
        n_vals: list[float | None] = []
        for s, idx in index.items():
            if s in eligible_strata and idx.size > k:
                r_vals.append(recall_at_k(y[idx], p[idx], k))
                n_vals.append(ndcg_at_k(y[idx], p[idx], k))
        recall[k], n_retrieval[k] = _mean_defined(r_vals)
        ndcg[k], _ = _mean_defined(n_vals)
    return FitZeroShot(
        model=model,
        fold=fit[0],
        seed=fit[1],
        concordance=conc,
        n_eligible_strata=n_eligible,
        concordance_pooled_pairs=pooled_stratum_concordance(rows),
        kendall_tau_b=kendall_tau_b(pooled),
        kendall_tau_b_within_strata=tau_within,
        n_strata_tau_defined=n_tau,
        spearman=spearman(p, y),
        spearman_within_strata=rho_within,
        n_strata_spearman_defined=n_rho,
        mae=float(np.mean(np.abs(residual))),
        mean_signed_error=float(np.mean(residual)),
        median_residual=median_midpoint(residual),
        recall_at_k=recall,
        ndcg_at_k=ndcg,
        n_strata_retrieval=n_retrieval,
        strata=rows,
    )


@dataclass(frozen=True)
class ZeroShotModelRow:
    """Equal-weight average over a model's fits; ``n_*_defined`` count contributing fits."""

    model: str
    n_fits: int
    concordance: float | None
    n_fits_concordance_defined: int
    kendall_tau_b: float | None
    n_fits_tau_defined: int
    kendall_tau_b_within_strata: float | None
    spearman: float | None
    n_fits_spearman_defined: int
    spearman_within_strata: float | None
    mae: float
    mean_signed_error: float
    median_residual: float
    recall_at_k: dict[int, float | None]
    ndcg_at_k: dict[int, float | None]


@dataclass(frozen=True)
class StratumSize:
    """Stratum size and concordance denominator (outcome-only, identical for all models)."""

    stratum: str
    n_rows: int
    n_unequal_outcome_pairs: int
    eligible: bool


@dataclass(frozen=True)
class ZeroShotTable:
    """Section 12 table. Retrieval metrics are exploratory (no prespecified budget)."""

    table: str
    n_rows: int
    strata: tuple[StratumSize, ...]
    n_eligible_strata: int
    ks: tuple[int, ...]
    retrieval_exploratory: bool
    models: tuple[ZeroShotModelRow, ...]
    fits: tuple[FitZeroShot, ...]


def zero_shot_table(
    panel: ExternalPanel,
    models: Sequence[str] | None = None,
    ks: Sequence[int] = (),
    include_fits: bool = False,
) -> ZeroShotTable:
    """Average every zero-shot metric with equal weight over each model's fits."""
    names = list(models) if models is not None else sorted(panel.predictions)
    out_rows: list[ZeroShotModelRow] = []
    all_fits: list[FitZeroShot] = []
    for name in names:
        if name not in panel.predictions:
            raise InputError(f"no Benchmark B predictions for model {name}")
        mat = panel.predictions[name]
        fit_rows = [
            zero_shot_fit(name, fit, panel.y_true, mat[r], panel.strata, ks)
            for r, fit in enumerate(panel.fits[name])
        ]
        all_fits.extend(fit_rows)
        conc, n_conc = _mean_defined([f.concordance for f in fit_rows])
        tau, n_tau = _mean_defined([f.kendall_tau_b for f in fit_rows])
        tau_w, _ = _mean_defined([f.kendall_tau_b_within_strata for f in fit_rows])
        rho, n_rho = _mean_defined([f.spearman for f in fit_rows])
        rho_w, _ = _mean_defined([f.spearman_within_strata for f in fit_rows])
        out_rows.append(
            ZeroShotModelRow(
                model=name,
                n_fits=len(fit_rows),
                concordance=conc,
                n_fits_concordance_defined=n_conc,
                kendall_tau_b=tau,
                n_fits_tau_defined=n_tau,
                kendall_tau_b_within_strata=tau_w,
                spearman=rho,
                n_fits_spearman_defined=n_rho,
                spearman_within_strata=rho_w,
                mae=math.fsum(f.mae for f in fit_rows) / len(fit_rows),
                mean_signed_error=math.fsum(f.mean_signed_error for f in fit_rows) / len(fit_rows),
                median_residual=math.fsum(f.median_residual for f in fit_rows) / len(fit_rows),
                recall_at_k={k: _mean_defined([f.recall_at_k[k] for f in fit_rows])[0] for k in ks},
                ndcg_at_k={k: _mean_defined([f.ndcg_at_k[k] for f in fit_rows])[0] for k in ks},
            )
        )
    first = all_fits[0].strata if all_fits else stratum_concordance(
        panel.y_true, np.zeros(panel.n_rows), panel.strata
    )[0]
    sizes = tuple(
        StratumSize(s.stratum, s.n_rows, s.n_unequal_outcome_pairs, s.n_unequal_outcome_pairs > 0)
        for s in first
    )
    return ZeroShotTable(
        table="zero_shot_transfer",
        n_rows=panel.n_rows,
        strata=sizes,
        n_eligible_strata=sum(s.eligible for s in sizes),
        ks=tuple(ks),
        retrieval_exploratory=True,
        models=tuple(out_rows),
        fits=tuple(all_fits) if include_fits else (),
    )


# --------------------------------------------------------------------------- #
# Strict transfer subset
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class StrictSubset:
    """B rows isolated from all A development data under the frozen rules."""

    n_rows: int
    n_retained: int
    retained_row_ids: tuple[str, ...]
    n_unknown_provenance: int
    n_shared_family: int
    n_shared_exact_item: int
    n_shared_15gram: int
    excluded: dict[str, tuple[str, ...]]
    claim_supported: bool


def strict_transfer_subset(
    row_ids: Sequence[str],
    family_ids: Sequence[str | None],
    item_ids: Sequence[str | None],
    sequences: Sequence[str | None],
    a_families: Collection[str],
    a_items: Collection[str],
    a_sequences: Collection[str],
    protocol: Protocol = DEFAULT_PROTOCOL,
) -> StrictSubset:
    """Exclude B rows that share a family, exact item or raw ``k``-gram with A.

    ``a_*`` cover the union of A training, validation and model-selection data
    under common canonicalization. Rows with unknown family, item or sequence
    are excluded as unknown provenance (isolation cannot be verified).
    """
    k = protocol.kgram_k
    a_fam = set(a_families)
    a_item = set(a_items)
    a_grams: set[str] = set()
    for s in a_sequences:
        a_grams |= {s[i : i + k] for i in range(len(s) - k + 1)}
    excluded: dict[str, list[str]] = {
        "unknown_provenance": [],
        "shared_family": [],
        "shared_exact_item": [],
        "shared_15gram": [],
    }
    retained: list[str] = []
    for r, fam, it, seq in zip(row_ids, family_ids, item_ids, sequences, strict=True):
        if not fam or not it or seq is None:
            excluded["unknown_provenance"].append(r)
            continue
        hit = False
        if fam in a_fam:
            excluded["shared_family"].append(r)
            hit = True
        if it in a_item:
            excluded["shared_exact_item"].append(r)
            hit = True
        if any(seq[i : i + k] in a_grams for i in range(len(seq) - k + 1)):
            excluded["shared_15gram"].append(r)
            hit = True
        if not hit:
            retained.append(r)
    return StrictSubset(
        n_rows=len(row_ids),
        n_retained=len(retained),
        retained_row_ids=tuple(sorted(retained)),
        n_unknown_provenance=len(excluded["unknown_provenance"]),
        n_shared_family=len(excluded["shared_family"]),
        n_shared_exact_item=len(excluded["shared_exact_item"]),
        n_shared_15gram=len(excluded["shared_15gram"]),
        excluded={key: tuple(sorted(v)) for key, v in excluded.items()},
        claim_supported=bool(retained),
    )


# --------------------------------------------------------------------------- #
# Supervised calibration
# --------------------------------------------------------------------------- #
def calibration_groups(
    row_ids: Sequence[str],
    family_ids: Sequence[str] | None = None,
    item_ids: Sequence[str] | None = None,
    cluster_ids: Sequence[str] | None = None,
) -> tuple[str, ...]:
    """Connected groups of rows linked by a shared family, exact item or global cluster.

    Each group is labeled by its canonical ID, the smallest member ``row_id``.
    """
    n = len(row_ids)
    uf = UnionFind(n)
    for keys in (family_ids, item_ids, cluster_ids):
        if keys is None:
            continue
        if len(keys) != n:
            raise ValueError("linking keys must align with row_ids")
        first: dict[str, int] = {}
        for i, key in enumerate(keys):
            if not key:
                continue
            owner = first.setdefault(key, i)
            if owner != i:
                uf.union(owner, i)
    roots = [uf.find(i) for i in range(n)]
    canonical: dict[int, str] = {}
    for i, root in enumerate(roots):
        current = canonical.get(root)
        if current is None or row_ids[i] < current:
            canonical[root] = row_ids[i]
    return tuple(canonical[r] for r in roots)


def assign_calibration_folds(groups: Sequence[str], n_folds: int = 5) -> tuple[tuple[int, ...], int]:
    """Greedy balanced assignment of intact groups; returns per-row folds and folds used.

    Groups are taken in descending size (ties by canonical ID) and each goes
    to the currently smallest fold (lowest index on ties). At most
    ``min(n_folds, n_groups)`` folds are used.
    """
    if n_folds < 1:
        raise ValueError(f"n_folds must be >= 1, got {n_folds}")
    sizes = Counter(groups)
    order = sorted(sizes, key=lambda g: (-sizes[g], g))
    n_used = min(n_folds, len(order))
    load = [0] * n_used
    fold_of: dict[str, int] = {}
    for g in order:
        target = min(range(n_used), key=lambda f: (load[f], f))
        fold_of[g] = target
        load[target] += sizes[g]
    return tuple(fold_of[g] for g in groups), n_used


@dataclass(frozen=True)
class AffineFit:
    """L1 affine calibration ``y ~ a + b p`` with ``b >= 0``."""

    intercept: float
    slope: float
    objective: float


def _l1_objective(y: FloatArray, p: FloatArray, a: float, b: float) -> float:
    return float(np.abs(y - a - b * p).sum())


def _right_derivative(y: FloatArray, p: FloatArray, b: float, k: int) -> float:
    """Right derivative of ``f(b) = min_a sum |y - a - b p|`` (sum of top-k minus bottom-k)."""
    r = y - b * p
    order = np.lexsort((-p, r))
    ps = p[order]
    return float(ps[:k].sum() - ps[-k:].sum()) if k else 0.0


def _profile_loss(y: FloatArray, p: FloatArray, b: float) -> float:
    """``min_a sum |y - a - b p|``, attained at the midpoint median intercept."""
    return _l1_objective(y, p, median_midpoint(y - b * p), b)


def _snap_to_breakpoint(y: FloatArray, p: FloatArray, b: float) -> float:
    """Replace a bisected slope by the exact kink it approximates.

    The smallest optimal slope is a breakpoint ``(y_i - y_j) / (p_i - p_j)``
    of the piecewise-linear profile loss, where two residuals cross. Rounding
    in ``y - b p`` can stop the bisection an ulp away (``0.9999999999999999``
    for an exact ``1``), so the crossing slopes of residuals adjacent at ``b``
    that lie within ``1e-12`` (relative) of ``b`` are tried, and the nearest is
    kept when its loss is no worse.
    """
    order = np.lexsort((-p, y - b * p))
    ys, ps = y[order], p[order]
    dp = ps[:-1] - ps[1:]
    keep = dp != 0.0
    if not keep.any():
        return b
    slopes = (ys[:-1] - ys[1:])[keep] / dp[keep]
    tol = 1e-12 * max(1.0, abs(b))
    near = slopes[(np.abs(slopes - b) <= tol) & (slopes >= 0.0)]
    if near.size == 0:
        return b
    candidate = float(near[np.argmin(np.abs(near - b))])
    base = _profile_loss(y, p, b)
    if _profile_loss(y, p, candidate) <= base + 1e-12 * max(1.0, base):
        return candidate
    return b


def _finite_pair(y: npt.ArrayLike, p: npt.ArrayLike, name: str) -> tuple[FloatArray, FloatArray]:
    ya = np.asarray(y, dtype=np.float64)
    pa = np.asarray(p, dtype=np.float64)
    if ya.size == 0 or ya.size != pa.size:
        raise ValueError("need equal-length, non-empty y and p")
    if not (np.isfinite(ya).all() and np.isfinite(pa).all()):
        raise ValueError(f"{name} needs finite inputs")
    return ya, pa


def fit_shift(y: npt.ArrayLike, p: npt.ArrayLike) -> float:
    """L1 shift-only calibration ``y ~ p + s``: the midpoint median of ``y - p``.

    Any ``s`` between the two middle residuals minimizes the L1 loss when
    ``n`` is even; the midpoint is the plan's tie-break (``[0, 10] -> 5.0``).
    """
    ya, pa = _finite_pair(y, p, "fit_shift")
    return median_midpoint(ya - pa)


def fit_constant(y: npt.ArrayLike) -> float:
    """L1 constant comparator ``y ~ m``: the midpoint median of ``y``."""
    ya = np.asarray(y, dtype=np.float64)
    if ya.size == 0 or not np.isfinite(ya).all():
        raise ValueError("fit_constant needs non-empty, finite y")
    return median_midpoint(ya)


def fit_l1_affine(y: npt.ArrayLike, p: npt.ArrayLike) -> AffineFit:
    """Least-absolute-deviation affine fit with a non-negative slope.

    ``f(b) = min_a sum |y_i - a - b p_i|`` is convex and piecewise linear in
    ``b``; its right derivative is ``sum_{bottom k} p - sum_{top k} p`` over the
    residual order at ``b + 0`` (``k = n // 2``). The smallest optimal slope on
    ``b >= 0`` is ``inf {b >= 0 : f'_+(b) >= 0}``, found by bisection to the last
    ulp and then snapped to the exact breakpoint ``(y_i - y_j)/(p_i - p_j)`` it
    approximates; the intercept is the midpoint median of ``y - b p``. So the choice
    is lexicographic: minimum L1 loss over ``b >= 0``, then the smallest such
    ``b``, then the midpoint intercept (``p = [0, 1, 2, 3]``,
    ``y = [2, 2, 4, 8]``: the loss is flat on ``b`` in ``[1, 3]``, giving
    ``b = 1.0``, ``a = 2.0``).
    """
    ya, pa = _finite_pair(y, p, "fit_l1_affine")
    k = ya.size // 2
    if _right_derivative(ya, pa, 0.0, k) >= 0.0:
        b = 0.0
    else:
        lo, hi = 0.0, 1.0
        while _right_derivative(ya, pa, hi, k) < 0.0:
            lo, hi = hi, hi * 2.0
            if not math.isfinite(hi):  # pragma: no cover - needs |p| gaps near 1e-308
                raise ArithmeticError("slope bracket overflowed")
        for _ in range(2000):
            mid = 0.5 * (lo + hi)
            if mid <= lo or mid >= hi:
                break
            if _right_derivative(ya, pa, mid, k) < 0.0:
                lo = mid
            else:
                hi = mid
        b = _snap_to_breakpoint(ya, pa, hi)
    a = median_midpoint(ya - b * pa)
    return AffineFit(intercept=a, slope=b, objective=_l1_objective(ya, pa, a, b))


@dataclass(frozen=True)
class CalibrationFold:
    """Parameters estimated for one fit on the complement of one held-out B fold."""

    fit_fold: int
    fit_seed: int
    heldout_fold: int
    n_calibration: int
    n_heldout: int
    shift: float
    affine_intercept: float
    affine_slope: float
    median: float


@dataclass(frozen=True)
class CalibrationModelRow:
    """Held-out MAEs averaged over fits, and the two calibration gains."""

    model: str
    n_fits: int
    mae_identity: float
    mae_shift: float
    mae_affine: float
    mae_median: float
    g_calibration: float
    g_predictive: float
    mean_affine_slope: float
    folds: tuple[CalibrationFold, ...]


@dataclass(frozen=True)
class CalibrationTable:
    """Section 13 table, always labeled supervised target calibration."""

    table: str
    status: str
    reason: str | None
    n_rows: int
    n_groups: int
    n_folds: int
    fold_sizes: tuple[int, ...]
    linking_keys: tuple[str, ...]
    models: tuple[CalibrationModelRow, ...]


def supervised_calibration_table(
    panel: ExternalPanel,
    models: Sequence[str] | None = None,
    protocol: Protocol = DEFAULT_PROTOCOL,
) -> CalibrationTable:
    """Fit calibrations on disjoint B groups and score them on held-out groups."""
    names = list(models) if models is not None else sorted(panel.predictions)
    links = tuple(
        name
        for name, keys in (
            ("family_id", panel.family_ids),
            ("item_id", panel.item_ids),
            ("cluster_id", panel.cluster_ids),
        )
        if keys is not None
    )
    groups = calibration_groups(panel.row_ids, panel.family_ids, panel.item_ids, panel.cluster_ids)
    n_groups = len(set(groups))
    if not links or n_groups < 2:
        reason = (
            "no family/item/cluster keys, so group independence cannot be verified"
            if not links
            else f"only {n_groups} independent group(s)"
        )
        return CalibrationTable(
            table="supervised_target_calibration",
            status="OMITTED",
            reason=reason,
            n_rows=panel.n_rows,
            n_groups=n_groups,
            n_folds=0,
            fold_sizes=(),
            linking_keys=links,
            models=(),
        )
    fold_of_row, n_folds = assign_calibration_folds(groups, protocol.n_calibration_folds)
    folds = np.asarray(fold_of_row, dtype=np.int64)
    y = panel.y_true
    out: list[CalibrationModelRow] = []
    for name in names:
        if name not in panel.predictions:
            raise InputError(f"no Benchmark B predictions for model {name}")
        mat = panel.predictions[name]
        per_fit: list[tuple[float, float, float, float]] = []
        fold_rows: list[CalibrationFold] = []
        slopes: list[float] = []
        for r, (fit_fold, fit_seed) in enumerate(panel.fits[name]):
            p = mat[r]
            err = {m: np.empty(panel.n_rows) for m in ("identity", "shift", "affine", "median")}
            for f in range(n_folds):
                held = folds == f
                cal = ~held
                shift = fit_shift(y[cal], p[cal])
                aff = fit_l1_affine(y[cal], p[cal])
                med = fit_constant(y[cal])
                err["identity"][held] = np.abs(y[held] - p[held])
                err["shift"][held] = np.abs(y[held] - (p[held] + shift))
                err["affine"][held] = np.abs(y[held] - (aff.intercept + aff.slope * p[held]))
                err["median"][held] = np.abs(y[held] - med)
                slopes.append(aff.slope)
                fold_rows.append(
                    CalibrationFold(
                        fit_fold=fit_fold,
                        fit_seed=fit_seed,
                        heldout_fold=f,
                        n_calibration=int(cal.sum()),
                        n_heldout=int(held.sum()),
                        shift=shift,
                        affine_intercept=aff.intercept,
                        affine_slope=aff.slope,
                        median=med,
                    )
                )
            per_fit.append(
                (
                    float(err["identity"].mean()),
                    float(err["shift"].mean()),
                    float(err["affine"].mean()),
                    float(err["median"].mean()),
                )
            )
        ident, shift_mae, affine, median = (
            math.fsum(v[i] for v in per_fit) / len(per_fit) for i in range(4)
        )
        out.append(
            CalibrationModelRow(
                model=name,
                n_fits=len(per_fit),
                mae_identity=ident,
                mae_shift=shift_mae,
                mae_affine=affine,
                mae_median=median,
                g_calibration=ident - affine,
                g_predictive=median - affine,
                mean_affine_slope=math.fsum(slopes) / len(slopes),
                folds=tuple(fold_rows),
            )
        )
    return CalibrationTable(
        table="supervised_target_calibration",
        status="OK",
        reason=None,
        n_rows=panel.n_rows,
        n_groups=n_groups,
        n_folds=n_folds,
        fold_sizes=tuple(int(np.count_nonzero(folds == f)) for f in range(n_folds)),
        linking_keys=links,
        models=tuple(out),
    )
