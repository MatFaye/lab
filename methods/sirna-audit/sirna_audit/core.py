"""Core audit routines for multi-source tabular regression datasets.

Every function here is pure Python (standard library only), deterministic and
free of I/O, so the same code backs the CLI and can be imported into notebooks
or pipelines. Row-oriented functions accept any iterable of mappings, e.g. a
:class:`csv.DictReader` or ``DataFrame.to_dict("records")``.

Conventions
-----------
* A *key* cell (source, condition, item) is empty when it is ``None``, a float
  NaN, or text that is blank after stripping. Keys are compared as stripped
  strings, so ``7`` and ``"7"`` are the same key. Rows whose key is empty are
  skipped by the function that needs that key.
* A *numeric* cell is parsed with :func:`float`. ``None``, blanks, booleans,
  unparseable text, NaN and +/-Inf never count as finite numbers.
* Statistics that are undefined for empty input are returned as ``None``
  (JSON ``null``), never as NaN, so every result serialises to strict JSON.
"""

from __future__ import annotations

import math
import random
import statistics
from bisect import bisect_left
from collections import defaultdict
from collections.abc import Hashable, Iterable, Mapping, Sequence
from itertools import combinations
from typing import Any, TypeVar

__all__ = [
    "HIGH_RISK_SHARED_ITEM_AND_VALUE",
    "audit_bipartite_connectivity",
    "audit_circular_roster",
    "audit_cross_source_duplicates",
    "audit_data_contract",
    "cluster_shared_kgrams",
    "two_level_bootstrap_ci",
]

Row = Mapping[str, Any]
_K = TypeVar("_K", bound=Hashable)

#: Number of shared ``(item, value)`` pairs at which a source pair is flagged
#: ``"high_risk_family_duplicate"`` by :func:`audit_cross_source_duplicates`.
HIGH_RISK_SHARED_ITEM_AND_VALUE = 5


# --------------------------------------------------------------------------- #
# Internal helpers
# --------------------------------------------------------------------------- #
class _UnionFind:
    """Disjoint-set forest with union by size and full path compression.

    Any sequence of ``m`` operations on ``n`` elements costs
    ``O(m * alpha(n))``, where ``alpha`` is the inverse Ackermann function.
    """

    __slots__ = ("_parent", "_size")

    def __init__(self, n: int = 0) -> None:
        self._parent: list[int] = list(range(n))
        self._size: list[int] = [1] * n

    def add(self) -> int:
        """Create a new singleton set and return its element id."""
        node = len(self._parent)
        self._parent.append(node)
        self._size.append(1)
        return node

    def find(self, node: int) -> int:
        """Return the root of ``node``'s set, compressing the path to it."""
        parent = self._parent
        root = node
        while parent[root] != root:
            root = parent[root]
        while node != root:
            nxt = parent[node]
            parent[node] = root
            node = nxt
        return root

    def union(self, a: int, b: int) -> None:
        """Merge the sets containing ``a`` and ``b``."""
        root_a, root_b = self.find(a), self.find(b)
        if root_a == root_b:
            return
        size = self._size
        if size[root_a] < size[root_b]:
            root_a, root_b = root_b, root_a
        self._parent[root_b] = root_a
        size[root_a] += size[root_b]


def _clean_key(value: Any) -> str | None:
    """Return ``value`` as a stripped string, or ``None`` if it is empty."""
    if value is None:
        return None
    if isinstance(value, float) and math.isnan(value):
        return None
    text = str(value).strip()
    return text or None


def _is_blank(value: Any) -> bool:
    return value is None or (isinstance(value, str) and not value.strip())


def _parse_float(value: Any) -> float | None:
    """Parse ``value`` with :func:`float`; ``None`` if blank, bool or unparseable.

    NaN and +/-Inf are returned as-is so callers can tell them apart from text.
    """
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, str):
        value = value.strip()
        if not value:
            return None
    try:
        return float(value)
    except OverflowError:  # an int too large for a float is numeric but not finite
        return math.inf
    except (TypeError, ValueError):
        return None


def _to_finite_float(value: Any) -> float | None:
    number = _parse_float(value)
    if number is None or not math.isfinite(number):
        return None
    return number


def _pct(numerator: int, denominator: int) -> float:
    return 100.0 * numerator / denominator if denominator else 0.0


def _mean(values: Sequence[float]) -> float:
    """Arithmetic mean that cannot overflow for finite inputs."""
    try:
        return statistics.fmean(values)
    except OverflowError:
        n = len(values)
        return math.fsum(v / n for v in values)


def _median(values: Sequence[float]) -> float:
    """Median that cannot overflow for finite inputs (no ``a + b`` near the limit)."""
    ordered = sorted(values)
    mid = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[mid]
    return ordered[mid - 1] / 2 + ordered[mid] / 2


def _quantile(sorted_values: Sequence[float], q: float) -> float:
    """Linear-interpolation quantile of pre-sorted data (NumPy's default method)."""
    position = q * (len(sorted_values) - 1)
    lower = math.floor(position)
    upper = min(lower + 1, len(sorted_values) - 1)
    weight = position - lower
    return sorted_values[lower] + (sorted_values[upper] - sorted_values[lower]) * weight


def _pairwise_overlap(sets_by_source: Mapping[str, set[_K]]) -> dict[tuple[str, str], int]:
    """Count shared keys for every pair of sources that shares at least one.

    Uses an inverted index (key -> sources holding it), so the cost is
    ``O(sum_k s_k**2)`` with ``s_k`` the number of sources holding key ``k``,
    instead of intersecting every pair of sources. Pairs are ``(a, b)`` with
    ``a < b``.
    """
    holders: dict[_K, list[str]] = defaultdict(list)
    for source in sorted(sets_by_source):
        for key in sets_by_source[source]:
            holders[key].append(source)
    counts: dict[tuple[str, str], int] = defaultdict(int)
    for sources in holders.values():
        if len(sources) > 1:
            for pair in combinations(sources, 2):
                counts[pair] += 1
    return dict(counts)


def _cluster_sums(
    errors_by_seed: Sequence[Sequence[float]],
    obs_cluster: Sequence[int],
    n_clusters: int,
    name: str,
) -> list[list[float]]:
    """Collapse per-observation errors into one sum per (seed, cluster)."""
    n_obs = len(obs_cluster)
    tables: list[list[float]] = []
    for s, errors in enumerate(errors_by_seed):
        if len(errors) != n_obs:
            raise ValueError(f"{name}[{s}] has {len(errors)} values but cluster_ids has {n_obs}")
        sums = [0.0] * n_clusters
        for cluster, error in zip(obs_cluster, errors, strict=True):
            value = float(error)
            if not math.isfinite(value):
                raise ValueError(f"{name}[{s}] contains a non-finite value: {error!r}")
            sums[cluster] += value
        tables.append(sums)
    return tables


def _resampled_seed_mean(
    tables: Sequence[list[float]], draw: Sequence[int], rng: random.Random
) -> float:
    """Total error over the drawn clusters, averaged over resampled seeds.

    With a single seed no seed draw is made (and no randomness is consumed).
    Each distinct seed's total is computed once per replicate.
    """
    n_seeds = len(tables)
    if n_seeds == 1:
        return sum(map(tables[0].__getitem__, draw))
    totals: dict[int, float] = {}
    accumulated = 0.0
    for s in rng.choices(range(n_seeds), k=n_seeds):
        total = totals.get(s)
        if total is None:
            total = totals[s] = sum(map(tables[s].__getitem__, draw))
        accumulated += total
    return accumulated / n_seeds


# --------------------------------------------------------------------------- #
# 1. Bipartite source-condition connectivity
# --------------------------------------------------------------------------- #
def audit_bipartite_connectivity(
    rows: Iterable[Row], source_col: str, cond_col: str
) -> dict[str, Any]:
    """Audit how well data sources are linked through shared conditions."""
    uf = _UnionFind()
    source_node: dict[str, int] = {}
    cond_node: dict[str, int] = {}
    cond_sources: dict[str, set[str]] = defaultdict(set)
    cond_obs: dict[str, int] = defaultdict(int)
    n_obs = n_skipped = 0

    for row in rows:
        source = _clean_key(row.get(source_col))
        cond = _clean_key(row.get(cond_col))
        if source is None or cond is None:
            n_skipped += 1
            continue
        n_obs += 1
        s_node = source_node.get(source)
        if s_node is None:
            s_node = source_node[source] = uf.add()
        c_node = cond_node.get(cond)
        if c_node is None:
            c_node = cond_node[cond] = uf.add()
        uf.union(s_node, c_node)
        cond_sources[cond].add(source)
        cond_obs[cond] += 1

    comp_sources: dict[int, list[str]] = defaultdict(list)
    for source, node in source_node.items():
        comp_sources[uf.find(node)].append(source)
    comp_obs: dict[int, int] = defaultdict(int)
    for cond, node in cond_node.items():
        comp_obs[uf.find(node)] += cond_obs[cond]

    n_components = len(comp_sources)
    isolated = sorted(members[0] for members in comp_sources.values() if len(members) == 1)
    if comp_sources:
        largest = max(comp_sources, key=lambda root: (len(comp_sources[root]), comp_obs[root]))
        largest_sources, largest_obs = len(comp_sources[largest]), comp_obs[largest]
    else:
        largest_sources = largest_obs = 0
    shared_obs = sum(cond_obs[c] for c, srcs in cond_sources.items() if len(srcs) >= 2)

    return {
        "n_obs": n_obs,
        "n_skipped": n_skipped,
        "n_sources": len(source_node),
        "n_conditions": len(cond_node),
        "n_components": n_components,
        "largest_comp_sources": largest_sources,
        "largest_comp_obs_pct": _pct(largest_obs, n_obs),
        "isolated_sources": len(isolated),
        "isolated_source_ids": isolated,
        "min_bridging_edges": max(0, n_components - 1),
        "obs_on_shared_cond_pct": _pct(shared_obs, n_obs),
    }


# --------------------------------------------------------------------------- #
# 2. Cross-source duplicates
# --------------------------------------------------------------------------- #
def audit_cross_source_duplicates(
    rows: Iterable[Row],
    source_col: str,
    item_col: str,
    val_col: str | None = None,
    *,
    normalize_rna: bool = False,
) -> list[dict[str, Any]]:
    """Find pairs of sources that report the same items (and the same values)."""
    items_by_source: dict[str, set[str]] = defaultdict(set)
    item_values_by_source: dict[str, set[tuple[str, float]]] = defaultdict(set)

    for row in rows:
        source = _clean_key(row.get(source_col))
        raw_item = _clean_key(row.get(item_col))
        if source is None or raw_item is None:
            continue
        item = raw_item.upper().replace("T", "U") if normalize_rna else raw_item.upper()
        items_by_source[source].add(item)
        if val_col is not None:
            value = _to_finite_float(row.get(val_col))
            if value is not None:
                item_values_by_source[source].add((item, round(value, 3)))

    shared_items = _pairwise_overlap(items_by_source)
    shared_item_values = _pairwise_overlap(item_values_by_source)

    report: list[dict[str, Any]] = []
    for (source_a, source_b), n_shared in shared_items.items():
        n_shared_values = shared_item_values.get((source_a, source_b), 0)
        if n_shared_values >= HIGH_RISK_SHARED_ITEM_AND_VALUE:
            flag = "high_risk_family_duplicate"
        elif n_shared_values > 0:
            flag = "shared_item_and_value"
        else:
            flag = "shared_item"
        n_a, n_b = len(items_by_source[source_a]), len(items_by_source[source_b])
        report.append(
            {
                "source_a": source_a,
                "source_b": source_b,
                "n_items_a": n_a,
                "n_items_b": n_b,
                "shared_items": n_shared,
                "shared_item_and_value": n_shared_values,
                "overlap_pct_of_smaller": _pct(n_shared, min(n_a, n_b)),
                "flag": flag,
            }
        )
    report.sort(
        key=lambda r: (
            -r["shared_item_and_value"],
            -r["shared_items"],
            r["source_a"],
            r["source_b"],
        )
    )
    return report


# --------------------------------------------------------------------------- #
# 3. Shared k-gram clustering
# --------------------------------------------------------------------------- #
def cluster_shared_kgrams(
    items: Iterable[str], k: int = 15, *, normalize_rna: bool = False
) -> dict[str, str]:
    """Cluster strings that share at least one contiguous ``k``-gram."""
    if k < 1:
        raise ValueError(f"k must be >= 1, got {k}")
    raw_items = list(items)
    for item in raw_items:
        if not isinstance(item, str):
            raise TypeError(f"items must be str, got {type(item).__name__}: {item!r}")
    distinct = {s.upper().replace("T", "U") for s in raw_items} if normalize_rna else set(raw_items)
    ordered = sorted(distinct)

    uf = _UnionFind(len(ordered))
    first_owner: dict[str, int] = {}
    for idx, text in enumerate(ordered):
        for start in range(len(text) - k + 1):
            owner = first_owner.setdefault(text[start : start + k], idx)
            if owner != idx:
                uf.union(owner, idx)

    roots = [uf.find(idx) for idx in range(len(ordered))]
    rank: dict[int, int] = {}
    for root in roots:
        if root not in rank:
            rank[root] = len(rank) + 1
    width = max(5, len(str(len(rank))))
    return {
        text: f"KG{k}_{rank[root]:0{width}d}" for text, root in zip(ordered, roots, strict=True)
    }


# --------------------------------------------------------------------------- #
# 4. Circular train/holdout roster
# --------------------------------------------------------------------------- #
def audit_circular_roster(
    train_positions: Iterable[int],
    holdout_positions: Iterable[int],
    domain_len: int = 3182,
    item_len: int = 19,
    context_len: int = 61,
) -> dict[str, Any]:
    """Measure how close holdout items sit to training items on a circular domain."""
    if domain_len <= 0:
        raise ValueError(f"domain_len must be > 0, got {domain_len}")
    train_list = list(train_positions)
    holdout = [p % domain_len for p in holdout_positions]
    train = sorted({p % domain_len for p in train_list})

    nearest: list[int] = []
    if train:
        n_train_unique = len(train)
        for pos in holdout:
            i = bisect_left(train, pos)
            best = domain_len
            for other in (train[i % n_train_unique], train[i - 1]):
                gap = abs(pos - other) % domain_len
                best = min(best, gap, domain_len - gap)
            nearest.append(best)

    n_item = sum(1 for d in nearest if d < item_len)
    n_context = sum(1 for d in nearest if d < context_len)
    return {
        "n_train": len(train_list),
        "n_holdout": len(holdout),
        "min_circ_dist": min(nearest) if nearest else None,
        "n_item_overlap": n_item,
        "item_overlap_pct": _pct(n_item, len(nearest)),
        "n_context_overlap": n_context,
        "context_overlap_pct": _pct(n_context, len(nearest)),
    }


# --------------------------------------------------------------------------- #
# 5. Numeric data contract
# --------------------------------------------------------------------------- #
def audit_data_contract(
    rows: Iterable[Row], val_col: str, lo: float = 0.0, hi: float = 100.0
) -> dict[str, Any]:
    """Check a numeric target column against an expected closed range."""
    if math.isnan(lo) or math.isnan(hi) or lo > hi:
        raise ValueError(f"need lo <= hi, got lo={lo}, hi={hi}")

    values: list[float] = []
    n_rows = n_missing = n_non_numeric = n_non_finite = 0
    for row in rows:
        n_rows += 1
        raw = row.get(val_col)
        if _is_blank(raw):
            n_missing += 1
            continue
        number = _parse_float(raw)
        if number is None:
            n_non_numeric += 1
        elif not math.isfinite(number):
            n_non_finite += 1
        else:
            values.append(number)

    clean = [v for v in values if lo <= v <= hi]
    n_below = sum(1 for v in values if v < lo)
    n_out = len(values) - len(clean)
    return {
        "n_rows": n_rows,
        "n_numeric": len(values),
        "n_missing": n_missing,
        "n_non_numeric": n_non_numeric,
        "n_non_finite": n_non_finite,
        "n_out_of_bounds": n_out,
        "n_below_lo": n_below,
        "n_above_hi": n_out - n_below,
        "in_bounds_pct": 100.0 * len(clean) / len(values) if values else None,
        "raw_mean": _mean(values) if values else None,
        "raw_median": _median(values) if values else None,
        "raw_min": min(values) if values else None,
        "raw_max": max(values) if values else None,
        "clean_mean": _mean(clean) if clean else None,
        "clean_median": _median(clean) if clean else None,
    }


# --------------------------------------------------------------------------- #
# 6. Two-level (cluster x seed) bootstrap of an MAE difference
# --------------------------------------------------------------------------- #
def two_level_bootstrap_ci(
    base_ae_by_seed: Sequence[Sequence[float]],
    cur_ae_by_seed: Sequence[Sequence[float]],
    cluster_ids: Sequence[str],
    paired: bool = True,
    B: int = 5000,
    seed: int = 777,
    *,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Percentile CI for ``MAE(cur) - MAE(base)``, resampling clusters and seeds."""
    n_obs = len(cluster_ids)
    if n_obs == 0:
        raise ValueError("cluster_ids is empty; nothing to bootstrap")
    if not base_ae_by_seed or not cur_ae_by_seed:
        raise ValueError("base_ae_by_seed and cur_ae_by_seed each need at least one seed")
    if B < 1:
        raise ValueError(f"B must be >= 1, got {B}")
    if not 0.0 < alpha < 1.0:
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")
    n_base, n_cur = len(base_ae_by_seed), len(cur_ae_by_seed)
    if paired and n_base != n_cur and min(n_base, n_cur) >= 2:
        raise ValueError(
            f"paired=True needs equal seed counts or a single-seed side; "
            f"got {n_base} base vs {n_cur} cur (use paired=False)"
        )

    labels = sorted(set(cluster_ids))
    label_index = {label: i for i, label in enumerate(labels)}
    obs_cluster = [label_index[c] for c in cluster_ids]
    n_clusters = len(labels)
    cluster_size = [0] * n_clusters
    for c in obs_cluster:
        cluster_size[c] += 1

    base_sums = _cluster_sums(base_ae_by_seed, obs_cluster, n_clusters, "base_ae_by_seed")
    cur_sums = _cluster_sums(cur_ae_by_seed, obs_cluster, n_clusters, "cur_ae_by_seed")
    base_mae = math.fsum(math.fsum(t) for t in base_sums) / (n_base * n_obs)
    cur_mae = math.fsum(math.fsum(t) for t in cur_sums) / (n_cur * n_obs)

    n_seeds = max(n_base, n_cur)
    if n_seeds == 1:
        mode = "clusters_only"
    elif n_base == 1:
        mode = "broadcast_base"
    elif n_cur == 1:
        mode = "broadcast_cur"
    elif paired:
        mode = "paired_seeds"
    else:
        mode = "independent_seeds"

    rng = random.Random(seed)
    cluster_pool = range(n_clusters)
    size_of = cluster_size.__getitem__
    replicates: list[float] = []

    if paired or n_base == 1 or n_cur == 1:
        if n_base == 1:
            base_sums = base_sums * n_seeds
        if n_cur == 1:
            cur_sums = cur_sums * n_seeds
        diff = [
            [c - b for c, b in zip(ct, bt, strict=True)]
            for ct, bt in zip(cur_sums, base_sums, strict=True)
        ]
        for _ in range(B):
            draw = rng.choices(cluster_pool, k=n_clusters)
            total_obs = sum(map(size_of, draw))
            replicates.append(_resampled_seed_mean(diff, draw, rng) / total_obs)
    else:
        for _ in range(B):
            draw = rng.choices(cluster_pool, k=n_clusters)
            total_obs = sum(map(size_of, draw))
            cur_total = _resampled_seed_mean(cur_sums, draw, rng)
            base_total = _resampled_seed_mean(base_sums, draw, rng)
            replicates.append((cur_total - base_total) / total_obs)

    replicates.sort()
    ci_lo = _quantile(replicates, alpha / 2)
    ci_hi = _quantile(replicates, 1 - alpha / 2)
    return {
        "delta": cur_mae - base_mae,
        "ci_lo": ci_lo,
        "ci_hi": ci_hi,
        "excludes_zero": ci_lo > 0.0 or ci_hi < 0.0,
        "n_clusters": n_clusters,
        "effective_clusters": (n_obs * n_obs) / sum(s * s for s in cluster_size),
        "n_seeds": n_seeds,
        "n_obs": n_obs,
        "n_seeds_base": n_base,
        "n_seeds_cur": n_cur,
        "base_mae": base_mae,
        "cur_mae": cur_mae,
        "B": B,
        "alpha": alpha,
        "mode": mode,
    }
