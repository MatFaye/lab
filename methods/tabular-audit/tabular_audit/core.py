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

import hashlib
import math
import random
import statistics
from bisect import bisect_left
from collections import defaultdict
from collections.abc import Hashable, Iterable, Mapping, Sequence
from itertools import combinations
from typing import Any, TypeVar

__all__ = [
    "DUPLICATE_SUMMARY_DEFINITIONS",
    "HIGH_RISK_SHARED_ITEM_AND_VALUE",
    "audit_bipartite_connectivity",
    "audit_circular_roster",
    "audit_cross_source_duplicates",
    "audit_data_contract",
    "cluster_shared_kgrams",
    "kgram_fit_id",
    "require_same_kgram_fit",
    "summarize_cross_source_duplicates",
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


def _cluster_values(
    errors_by_seed: Sequence[Sequence[float]],
    obs_cluster: Sequence[int],
    n_clusters: int,
    name: str,
) -> list[list[list[float]]]:
    """Group validated per-observation errors into ``[seed][cluster]`` value lists."""
    n_obs = len(obs_cluster)
    tables: list[list[list[float]]] = []
    for s, errors in enumerate(errors_by_seed):
        if len(errors) != n_obs:
            raise ValueError(f"{name}[{s}] has {len(errors)} values but cluster_ids has {n_obs}")
        groups: list[list[float]] = [[] for _ in range(n_clusters)]
        for cluster, error in zip(obs_cluster, errors, strict=True):
            value = float(error)
            if not math.isfinite(value):
                raise ValueError(f"{name}[{s}] contains a non-finite value: {error!r}")
            groups[cluster].append(value)
        tables.append(groups)
    return tables


def _exact_sums(groups_by_seed: Sequence[Sequence[list[float]]]) -> list[list[float]]:
    """Correctly rounded sum per (seed, cluster), independent of observation order."""
    return [[math.fsum(values) for values in groups] for groups in groups_by_seed]


def _exact_paired_differences(
    cur_groups: Sequence[Sequence[list[float]]],
    base_groups: Sequence[Sequence[list[float]]],
    n_seeds: int,
) -> list[list[float]]:
    """``sum(cur) - sum(base)`` per (seed, cluster) as one correctly rounded sum.

    Accumulating the paired values together (cur positive, base negated) with
    :func:`math.fsum` returns exactly ``0.0`` whenever the two sides hold the
    same multiset of errors, whatever their order; subtracting two separately
    accumulated float sums can leave a spurious ``+/-1e-17`` instead. A
    single-seed side is broadcast across ``n_seeds``.
    """
    out: list[list[float]] = []
    for s in range(n_seeds):
        cur = cur_groups[s if len(cur_groups) > 1 else 0]
        base = base_groups[s if len(base_groups) > 1 else 0]
        out.append(
            [
                math.fsum([*c_vals, *(-v for v in b_vals)])
                for c_vals, b_vals in zip(cur, base, strict=True)
            ]
        )
    return out


def _resampled_seed_mean(
    tables: Sequence[list[float]], draw: Sequence[int], rng: random.Random
) -> float:
    """Total over the drawn clusters, averaged over resampled seeds (``math.fsum`` throughout).

    With a single seed no seed draw is made (and no randomness is consumed).
    Each distinct seed's total is computed once per replicate.
    """
    n_seeds = len(tables)
    if n_seeds == 1:
        return math.fsum(map(tables[0].__getitem__, draw))
    totals: dict[int, float] = {}
    picked: list[float] = []
    for s in rng.choices(range(n_seeds), k=n_seeds):
        total = totals.get(s)
        if total is None:
            total = totals[s] = math.fsum(map(tables[s].__getitem__, draw))
        picked.append(total)
    return math.fsum(picked) / n_seeds


# --------------------------------------------------------------------------- #
# 1. Bipartite source-condition connectivity
# --------------------------------------------------------------------------- #
def audit_bipartite_connectivity(
    rows: Iterable[Row], source_col: str, cond_col: str
) -> dict[str, Any]:
    """Audit how well data sources are linked through shared conditions.

    Sources and conditions are the two vertex sets of an undirected bipartite
    graph, and every row with a non-empty source *and* condition is an edge
    (one observation). Components are found with a path-compressed,
    union-by-size Union-Find in ``O(E * alpha(V))``. Source and condition
    values live in separate namespaces, so a source and a condition with the
    same name are different vertices.

    One component means every source can be calibrated against every other
    through chains of shared conditions. Several components mean per-source
    offsets are not jointly identifiable without bridging data.

    Args:
        rows: Records to audit.
        source_col: Column naming the data source (lab, study, batch...).
        cond_col: Column naming the experimental condition (assay, protocol...).

    Returns:
        A dict with:

        * ``n_obs``: rows with both keys present (edges, repeats counted).
        * ``n_skipped``: rows dropped because either key was empty.
        * ``n_sources``, ``n_conditions``: distinct non-empty values.
        * ``n_components``: connected components of the bipartite graph.
        * ``largest_comp_sources``: sources in the component with most sources.
        * ``largest_comp_obs_pct``: % of observations inside that component.
        * ``isolated_sources``: number of components holding exactly one
          source, i.e. sources sharing no condition with any other source.
        * ``isolated_source_ids``: those sources, sorted.
        * ``min_bridging_edges``: ``max(0, n_components - 1)``, the fewest new
          (source, condition) observations that could join all components.
        * ``obs_on_shared_cond_pct``: % of observations whose condition is
          measured by at least two distinct sources.
    """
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

    # Every condition vertex is attached to at least one source, so the roots
    # of the source vertices are exactly the roots of all components.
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
) -> list[dict[str, Any]]:
    """Find pairs of sources that report the same items (and the same values).

    Items are normalised by stripping and upper-casing. For each pair of
    sources this counts the distinct items they share and, when ``val_col`` is
    given, the distinct ``(item, round(float(value), 3))`` pairs they share.
    Many identical item-value pairs across two sources usually means one
    dataset was copied into the other (a "family" duplicate), which leaks
    labels across any split by source.

    Args:
        rows: Records to audit.
        source_col: Column naming the data source.
        item_col: Column identifying the measured item (sequence, SMILES, ID...).
        val_col: Optional numeric target column. Non-finite or unparseable
            values take part in item matching but never in value matching.

    Returns:
        One dict per source pair sharing at least one item, with keys
        ``source_a`` and ``source_b`` (``source_a < source_b``), ``n_items_a``,
        ``n_items_b``, ``shared_items``, ``shared_item_and_value``,
        ``overlap_pct_of_smaller`` (shared items as a % of the smaller
        source's items) and ``flag``:

        * ``"high_risk_family_duplicate"`` if ``shared_item_and_value >= 5``,
        * ``"shared_item_and_value"`` if ``shared_item_and_value > 0``,
        * ``"shared_item"`` otherwise.

        Sorted by ``(shared_item_and_value, shared_items)`` descending, then
        by source names ascending. Empty if no source pair overlaps.
    """
    items_by_source: dict[str, set[str]] = defaultdict(set)
    item_values_by_source: dict[str, set[tuple[str, float]]] = defaultdict(set)

    for row in rows:
        source = _clean_key(row.get(source_col))
        raw_item = _clean_key(row.get(item_col))
        if source is None or raw_item is None:
            continue
        item = raw_item.upper()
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


def _level_summary(
    keyed_rows: Sequence[tuple[int, str, Hashable]], n_skipped: int
) -> dict[str, Any]:
    """Counts for one key level from ``(row_index, source, key)`` triples."""
    by_key: dict[Hashable, dict[str, list[int]]] = defaultdict(lambda: defaultdict(list))
    for row_index, source, key in keyed_rows:
        by_key[key][source].append(row_index)
    n_shared_keys = 0
    n_row_pairs = 0
    affected_rows: set[int] = set()
    affected_pairs: set[tuple[str, str]] = set()
    for sources in by_key.values():
        if len(sources) < 2:
            continue
        n_shared_keys += 1
        sizes = [len(rows) for rows in sources.values()]
        total = sum(sizes)
        n_row_pairs += (total * total - sum(n * n for n in sizes)) // 2
        for rows in sources.values():
            affected_rows.update(rows)
        affected_pairs.update(combinations(sorted(sources), 2))
    return {
        "n_rows_keyed": len(keyed_rows),
        "n_rows_skipped": n_skipped,
        "n_distinct_keys": len(by_key),
        "n_shared_keys": n_shared_keys,
        "n_affected_source_pairs": len(affected_pairs),
        "n_cross_source_row_pairs": n_row_pairs,
        "n_affected_rows": len(affected_rows),
    }


#: Meaning of each count reported by :func:`summarize_cross_source_duplicates`.
DUPLICATE_SUMMARY_DEFINITIONS: dict[str, str] = {
    "item": "key = normalised item (stripped, upper-cased)",
    "analytical_unit": "key = (item, condition): the unit an analysis treats as one observation",
    "measurement": "key = (item[, condition], value rounded to `decimals`)",
    "n_shared_keys": "distinct keys held by at least two sources (matching items/units/values)",
    "n_affected_source_pairs": "unordered source pairs sharing at least one key",
    "n_cross_source_row_pairs": "N_pairs = sum_k sum_{a<b} n_ak * n_bk (sources a < b, keys k)",
    "n_affected_rows": "distinct input rows whose key is also held by another source",
}


def summarize_cross_source_duplicates(
    rows: Iterable[Row],
    source_col: str,
    item_col: str,
    val_col: str | None = None,
    cond_col: str | None = None,
    decimals: int = 3,
) -> dict[str, Any]:
    """Stratified cross-source duplicate counts that keep distinct quantities apart.

    "How many duplicates" has several non-interchangeable answers, so each key
    level (see :data:`DUPLICATE_SUMMARY_DEFINITIONS`) reports separately:
    matching keys (``n_shared_keys``), affected source pairs, cross-source row
    pairs ``N_pairs = sum_k sum_{a<b} n_ak n_bk`` (``n_ak`` = rows of source
    ``a`` with key ``k``) and distinct affected rows. Two sources with three
    copies each of one item give 1 shared key, 1 source pair, 9 row pairs and
    6 affected rows.

    Levels: ``item`` always; ``analytical_unit`` when ``cond_col`` is given;
    ``measurement`` when ``val_col`` is given (keyed on the unit when a
    condition column exists, else on the item). Rows with an empty source,
    item or condition, or a non-finite value, are skipped by that level and
    counted in its ``n_rows_skipped``.
    """
    item_keys: list[tuple[int, str, Hashable]] = []
    unit_keys: list[tuple[int, str, Hashable]] = []
    value_keys: list[tuple[int, str, Hashable]] = []
    skipped = {"item": 0, "analytical_unit": 0, "measurement": 0}
    n_rows = 0
    for index, row in enumerate(rows):
        n_rows += 1
        source = _clean_key(row.get(source_col))
        raw_item = _clean_key(row.get(item_col))
        if source is None or raw_item is None:
            for level in skipped:
                skipped[level] += 1
            continue
        item = raw_item.upper()
        item_keys.append((index, source, item))
        unit: Hashable = item
        if cond_col is not None:
            cond = _clean_key(row.get(cond_col))
            if cond is None:
                skipped["analytical_unit"] += 1
                skipped["measurement"] += 1
                continue
            unit = (item, cond)
            unit_keys.append((index, source, unit))
        if val_col is not None:
            value = _to_finite_float(row.get(val_col))
            if value is None:
                skipped["measurement"] += 1
            else:
                value_keys.append((index, source, (unit, round(value, decimals))))
    levels: dict[str, Any] = {"item": _level_summary(item_keys, skipped["item"])}
    if cond_col is not None:
        levels["analytical_unit"] = _level_summary(unit_keys, skipped["analytical_unit"])
    if val_col is not None:
        levels["measurement"] = _level_summary(value_keys, skipped["measurement"])
    return {
        "n_rows": n_rows,
        "decimals": decimals,
        "levels": levels,
        "definitions": DUPLICATE_SUMMARY_DEFINITIONS,
    }


# --------------------------------------------------------------------------- #
# 3. Shared k-gram clustering
# --------------------------------------------------------------------------- #
def cluster_shared_kgrams(
    items: Iterable[str], k: int = 15, namespace: str | None = None
) -> dict[str, str]:
    """Cluster strings that share at least one contiguous ``k``-gram.

    Two strings are linked when some length-``k`` substring occurs in both.
    Clusters are the transitive closure of that link, so a chain of
    1-step-shifted tiles (each sharing ``k`` characters with the next) forms
    one cluster even though its first and last members share nothing. Use the
    labels as group keys so near-duplicate sequences never straddle a
    train/test split.

    Every k-gram is hashed once and remembered with the first string that
    produced it; later strings containing it are unioned with that string.
    Time is ``O(L * k)`` for slicing and hashing (``L`` = total characters)
    plus near-constant Union-Find work per k-gram.

    Labels are local to one fit. A label such as ``"KG15_00001"`` is a rank
    within *this* call's item set, so two independently generated mappings
    (another dataset, another track, another run with one extra row) can give
    the same label to unrelated clusters or different labels to the same
    cluster. Never join, compare or count labels across fits: compare the
    items themselves, or refit once on the union. :func:`kgram_fit_id` names
    a fit, :func:`require_same_kgram_fit` refuses to combine labels from
    different fits, and ``namespace`` stamps that scope into every label.

    Args:
        items: Already-normalised strings (for example stripped and
            upper-cased). Duplicates are allowed and get the same label.
        k: k-gram length, ``>= 1``.
        namespace: Optional non-blank prefix written into every label as
            ``"{namespace}/KG{k}_{rank}"``, e.g. the fit's
            :func:`kgram_fit_id`, so labels from different fits can never
            collide.

    Returns:
        ``{item: label}`` for every distinct item, ordered by item. Labels
        read ``"KG{k}_{rank}"``, e.g. ``"KG15_00001"``, with the rank 1-based
        and zero-padded to at least five digits. Clusters are ranked by their
        canonical root, the lexicographically smallest member, so labels
        depend only on the set of items and never on input order. Strings
        shorter than ``k`` have no k-grams and are singleton clusters.

    Raises:
        ValueError: If ``k < 1`` or ``namespace`` is blank.
        TypeError: If an item is not a ``str``.
    """
    if k < 1:
        raise ValueError(f"k must be >= 1, got {k}")
    if namespace is not None and not namespace.strip():
        raise ValueError("namespace must be a non-blank string when given")
    prefix = "" if namespace is None else f"{namespace}/"
    distinct = set(items)
    for item in distinct:
        if not isinstance(item, str):
            raise TypeError(f"items must be str, got {type(item).__name__}: {item!r}")
    ordered = sorted(distinct)

    uf = _UnionFind(len(ordered))
    first_owner: dict[str, int] = {}
    for idx, text in enumerate(ordered):
        for start in range(len(text) - k + 1):
            owner = first_owner.setdefault(text[start : start + k], idx)
            if owner != idx:
                uf.union(owner, idx)

    # Walking items in sorted order, a root is first met at its smallest
    # member, so first-seen order is exactly canonical-root order.
    roots = [uf.find(idx) for idx in range(len(ordered))]
    rank: dict[int, int] = {}
    for root in roots:
        if root not in rank:
            rank[root] = len(rank) + 1
    width = max(5, len(str(len(rank))))
    return {
        text: f"{prefix}KG{k}_{rank[root]:0{width}d}"
        for text, root in zip(ordered, roots, strict=True)
    }


def kgram_fit_id(items: Iterable[str], k: int = 15) -> str:
    """Identify one :func:`cluster_shared_kgrams` fit by its inputs.

    Labels are a deterministic function of ``k`` and the *set* of items, so
    the fit is named by a SHA-256 digest of both: ``"kgfit-"`` plus 16 hex
    digits. Equal ids mean the labels are comparable; different ids mean they
    are not, even when the label strings look alike.
    """
    if k < 1:
        raise ValueError(f"k must be >= 1, got {k}")
    distinct = set(items)
    for item in distinct:
        if not isinstance(item, str):
            raise TypeError(f"items must be str, got {type(item).__name__}: {item!r}")
    digest = hashlib.sha256(f"k={k}\n".encode())
    for item in sorted(distinct):
        encoded = item.encode("utf-8")
        digest.update(len(encoded).to_bytes(8, "big"))
        digest.update(encoded)
    return f"kgfit-{digest.hexdigest()[:16]}"


def require_same_kgram_fit(fit_ids: Iterable[str]) -> str:
    """Return the shared fit id, or raise if labels come from different fits.

    Call this before joining or comparing k-gram cluster labels from several
    sources (runs, tracks, files): labels are only meaningful within the fit
    that produced them.

    Raises:
        ValueError: If no id is given or the ids differ.
    """
    distinct = sorted(set(fit_ids))
    if not distinct:
        raise ValueError("no k-gram fit ids given")
    if len(distinct) > 1:
        raise ValueError(
            "k-gram cluster labels come from different fits "
            f"({', '.join(distinct)}); labels are local to one fit and must not be "
            "compared across runs: compare items, or refit once on the union"
        )
    return distinct[0]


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
    """Measure how close holdout items sit to training items on a circular domain.

    Positions are start coordinates on a circle of length ``domain_len`` (a
    circular genome, plasmid or transcript). They are reduced modulo
    ``domain_len`` first, so 0- and 1-based coordinates both work. The
    distance between ``a`` and ``b`` is ``min(|a - b|, domain_len - |a - b|)``.
    Two items of length ``item_len`` overlap when their distance is below
    ``item_len``; their context windows overlap when it is below
    ``context_len``.

    The nearest training position to each holdout position is found by binary
    search on the sorted training positions, checking the successor and
    predecessor with wrap-around: ``O((T + H) log T)``.

    Args:
        train_positions: Training-set start positions.
        holdout_positions: Holdout-set start positions; each one counts, even
            if repeated.
        domain_len: Circumference of the domain, ``> 0``.
        item_len: Item length; distance ``< item_len`` means the items overlap.
        context_len: Context window length; distance ``< context_len`` means
            the windows overlap.

    Returns:
        ``n_train``, ``n_holdout``, ``min_circ_dist`` (smallest distance from
        any holdout position to its nearest training position, ``None`` if
        either set is empty), ``n_item_overlap``, ``item_overlap_pct``,
        ``n_context_overlap`` and ``context_overlap_pct`` (percentages of
        holdout positions; 0.0 when either set is empty).

    Raises:
        ValueError: If ``domain_len <= 0``.
    """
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
    """Check a numeric target column against an expected closed range.

    Every cell of ``val_col`` is classified as missing (absent, ``None`` or
    blank), non-numeric (unparseable text or a boolean), non-finite (NaN or
    +/-Inf, including the strings ``"nan"`` and ``"inf"``) or a finite number.
    Finite numbers outside ``[lo, hi]`` are out of bounds. Summary statistics
    are reported both on all finite numbers (``raw_*``) and on the in-bounds
    subset (``clean_*``), so you can see how much the violations move them.

    Args:
        rows: Records to audit.
        val_col: Numeric column to check.
        lo: Inclusive lower bound (may be ``-math.inf``).
        hi: Inclusive upper bound (may be ``math.inf``).

    Returns:
        ``n_rows``, ``n_numeric``, ``n_missing``, ``n_non_numeric``,
        ``n_non_finite``, ``n_out_of_bounds``, ``n_below_lo``,
        ``n_above_hi``, ``in_bounds_pct`` (% of finite numbers in bounds),
        ``raw_mean``, ``raw_median``, ``raw_min``, ``raw_max``,
        ``clean_mean`` and ``clean_median``. Statistics with no data behind
        them are ``None``.

    Raises:
        ValueError: If a bound is NaN or ``lo > hi``.
    """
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
    """Percentile CI for ``MAE(cur) - MAE(base)``, resampling clusters and seeds.

    Each argument in ``*_ae_by_seed`` holds one list of per-observation
    absolute errors per training seed, all aligned with ``cluster_ids``. A
    negative ``delta`` means ``cur`` has the lower MAE.

    Each replicate resamples the clusters with replacement (level 1; one draw
    shared by base and cur because they are scored on the same observations)
    and the seeds with replacement (level 2). Within a replicate, a model's
    MAE is total error over the drawn clusters divided by their total
    observation count, averaged over the drawn seeds.

    Seed handling:

    * ``len(base) == len(cur) >= 2`` and ``paired=True``: base seed ``j`` is
      paired with cur seed ``j`` (one seed draw for both).
    * ``len(base) == len(cur) >= 2`` and ``paired=False``, or unequal counts
      that are both ``>= 2`` and ``paired=False``: each side's seeds are drawn
      independently.
    * ``len(base) == 1 < len(cur)``: a deterministic baseline, broadcast to
      ``len(cur)`` copies, so only cur's seeds vary. The mirror case
      ``len(cur) == 1 < len(base)`` is handled the same way.
    * ``len(base) == len(cur) == 1``: clusters only.

    Exactness: every sum is a correctly rounded :func:`math.fsum`, and paired
    differences are accumulated from the paired values in one sum, so two
    sides holding the same multiset of errors (in any order) give ``delta``,
    ``ci_lo`` and ``ci_hi`` of exactly ``0.0`` and ``excludes_zero`` false,
    never a cancellation residue such as ``-5.55e-17``.

    Speed: errors are pre-aggregated once into per-(seed, cluster) sums and
    per-cluster counts, in ``O(S * N)``. Each replicate then makes ``O(C)``
    cluster draws and ``O(S)`` seed draws and never touches the ``N``
    observations again. Combining the draws reads one pre-aggregated sum per
    (distinct drawn seed, drawn cluster), done at C speed with ``map``.

    Args:
        base_ae_by_seed: Baseline absolute errors, ``S_base`` lists of ``N``.
        cur_ae_by_seed: Candidate absolute errors, ``S_cur`` lists of ``N``.
        cluster_ids: Cluster label of each observation, length ``N``.
        paired: Pair seed ``j`` of base with seed ``j`` of cur (see above).
        B: Number of bootstrap replicates, ``>= 1``.
        seed: Seed for the private :class:`random.Random` instance.
        alpha: Two-sided miscoverage; the CI spans the ``alpha/2`` and
            ``1 - alpha/2`` percentiles (linear interpolation).

    Returns:
        ``delta``, ``ci_lo``, ``ci_hi``, ``excludes_zero`` (``ci_lo > 0`` or
        ``ci_hi < 0``), ``n_clusters``, ``n_seeds`` (after broadcasting),
        plus ``n_obs``, ``n_seeds_base``, ``n_seeds_cur``, ``base_mae``,
        ``cur_mae``, ``B``, ``alpha`` and ``mode`` (``"clusters_only"``,
        ``"broadcast_base"``, ``"broadcast_cur"``, ``"paired_seeds"`` or
        ``"independent_seeds"``).

    Raises:
        ValueError: On empty input, ragged lengths, non-finite errors,
            ``B < 1``, ``alpha`` outside ``(0, 1)``, or ``paired=True`` with
            seed counts that differ and are both ``>= 2``.
    """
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

    base_groups = _cluster_values(base_ae_by_seed, obs_cluster, n_clusters, "base_ae_by_seed")
    cur_groups = _cluster_values(cur_ae_by_seed, obs_cluster, n_clusters, "cur_ae_by_seed")
    base_flat = [v for groups in base_groups for values in groups for v in values]
    cur_flat = [v for groups in cur_groups for values in groups for v in values]
    base_mae = math.fsum(base_flat) / (n_base * n_obs)
    cur_mae = math.fsum(cur_flat) / (n_cur * n_obs)
    if n_base == n_cur:
        # One correctly rounded sum of the paired values: exactly 0.0 for equal multisets.
        delta = math.fsum([*cur_flat, *(-v for v in base_flat)]) / (n_cur * n_obs)
    else:
        delta = cur_mae - base_mae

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
        # One seed draw serves both sides: broadcast the single-seed side, then
        # bootstrap the per-(seed, cluster) differences, each accumulated
        # exactly from the paired values rather than as a difference of sums.
        diff = _exact_paired_differences(cur_groups, base_groups, n_seeds)
        for _ in range(B):
            draw = rng.choices(cluster_pool, k=n_clusters)
            total_obs = sum(map(size_of, draw))
            replicates.append(_resampled_seed_mean(diff, draw, rng) / total_obs)
    else:
        base_sums = _exact_sums(base_groups)
        cur_sums = _exact_sums(cur_groups)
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
        "delta": delta,
        "ci_lo": ci_lo,
        "ci_hi": ci_hi,
        "excludes_zero": ci_lo > 0.0 or ci_hi < 0.0,
        "n_clusters": n_clusters,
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
