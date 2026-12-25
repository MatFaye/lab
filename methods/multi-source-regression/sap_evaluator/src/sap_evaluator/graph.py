"""Cycle space and effective resistance of bipartite (family x cluster) graphs.

``G_FC`` has the families ``I`` and the clusters ``J`` as vertices and one
edge per row, so parallel edges are allowed. With ``E`` edges and ``K``
connected components, its cycle space has dimension

    q = E - |I| - |J| + K,

the cyclomatic number (first Betti number). ``q = 0`` means a forest: every
family-cluster link is a bridge and no row is corroborated by an independent
path. Because rows can repeat a (family, cluster) pair, the census reports
both the multigraph ``q`` (one edge per row, as the plan defines ``G_FC``)
and ``q_simple`` on distinct pairs.

The effective resistance between two vertices of a connected component, with
edge conductance equal to its multiplicity, is
``R(u, v) = (e_u - e_v)^T L^+ (e_u - e_v)`` for the weighted Laplacian ``L``;
it is ``1/m`` for ``m`` parallel rows, adds in series, and is infinite
(``None``) between components.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Hashable, Sequence
from dataclasses import dataclass

import numpy as np

from .stats import FloatArray, UnionFind

__all__ = [
    "CycleSpace",
    "FamilyResistance",
    "cycle_space",
    "cycle_space_by_stratum",
    "family_effective_resistance",
]


@dataclass(frozen=True)
class CycleSpace:
    """``(E, |I|, |J|, K, q)`` of one bipartite graph or stratum."""

    stratum: str
    n_edges: int
    n_left: int
    n_right: int
    n_components: int
    q: int
    n_distinct_edges: int
    q_simple: int

    @property
    def is_forest(self) -> bool:
        """No cycles once parallel edges are merged."""
        return self.q_simple == 0


def cycle_space(
    left_ids: Sequence[Hashable], right_ids: Sequence[Hashable], stratum: str = "all"
) -> CycleSpace:
    """Cycle-space dimensions of the bipartite multigraph with one edge per pair.

    Left and right vertices live in separate namespaces, so a family and a
    cluster with the same label are different vertices.
    """
    if len(left_ids) != len(right_ids):
        raise ValueError("left_ids and right_ids must have equal lengths")
    uf = UnionFind()
    left: dict[Hashable, int] = {}
    right: dict[Hashable, int] = {}
    for a, b in zip(left_ids, right_ids, strict=True):
        u = left.get(a)
        if u is None:
            u = left[a] = uf.add()
        v = right.get(b)
        if v is None:
            v = right[b] = uf.add()
        uf.union(u, v)
    n_components = len({uf.find(n) for n in range(len(uf))})
    n_edges = len(left_ids)
    n_distinct = len(set(zip(left_ids, right_ids, strict=True)))
    n_vertices = len(left) + len(right)
    return CycleSpace(
        stratum=stratum,
        n_edges=n_edges,
        n_left=len(left),
        n_right=len(right),
        n_components=n_components,
        q=n_edges - n_vertices + n_components,
        n_distinct_edges=n_distinct,
        q_simple=n_distinct - n_vertices + n_components,
    )


def cycle_space_by_stratum(
    left_ids: Sequence[Hashable],
    right_ids: Sequence[Hashable],
    strata: Sequence[Hashable],
) -> tuple[CycleSpace, ...]:
    """:func:`cycle_space` of each stratum's subgraph, strata in sorted order."""
    if not (len(left_ids) == len(right_ids) == len(strata)):
        raise ValueError("left_ids, right_ids and strata must have equal lengths")
    members: dict[Hashable, list[int]] = {}
    for i, s in enumerate(strata):
        members.setdefault(s, []).append(i)
    out: list[CycleSpace] = []
    for s in sorted(members, key=str):
        idx = members[s]
        out.append(
            cycle_space([left_ids[i] for i in idx], [right_ids[i] for i in idx], stratum=str(s))
        )
    return tuple(out)


@dataclass(frozen=True)
class FamilyResistance:
    """Family-by-family effective resistance through shared clusters.

    ``matrix[a][b]`` is ``None`` when the two families are in different
    components (infinite resistance).
    """

    families: tuple[str, ...]
    matrix: tuple[tuple[float | None, ...], ...]

    def get(self, a: str, b: str) -> float | None:
        i, j = self.families.index(a), self.families.index(b)
        return self.matrix[i][j]


def _component_pinv(
    weights: Sequence[tuple[int, int, int]], pos: dict[int, int]
) -> FloatArray:
    """Moore-Penrose pseudo-inverse of the weighted Laplacian of one connected component."""
    n = len(pos)
    lap: FloatArray = np.zeros((n, n), dtype=np.float64)
    for u, v, w in weights:
        i, j = pos[u], pos[v]
        lap[i, i] += w
        lap[j, j] += w
        lap[i, j] -= w
        lap[j, i] -= w
    # For a connected component, L^+ = (L + 11^T/n)^-1 - 11^T/n.
    ones: FloatArray = np.full((n, n), 1.0 / n)
    inv: FloatArray = np.linalg.inv(lap + ones) - ones
    return inv


def family_effective_resistance(
    family_ids: Sequence[str], cluster_ids: Sequence[str]
) -> FamilyResistance:
    """Effective resistance between every pair of families of ``G_FC``.

    Each row is a unit conductance between its family and its cluster, so
    ``m`` rows on one (family, cluster) pair conduct ``m``. Small values mean
    the families are tied together by many short, parallel cluster paths.
    """
    if len(family_ids) != len(cluster_ids):
        raise ValueError("family_ids and cluster_ids must have equal lengths")
    fam_node: dict[str, int] = {}
    clu_node: dict[str, int] = {}
    uf = UnionFind()
    weights: Counter[tuple[int, int]] = Counter()
    for fam, clu in zip(family_ids, cluster_ids, strict=True):
        f = fam_node.get(fam)
        if f is None:
            f = fam_node[fam] = uf.add()
        c = clu_node.get(clu)
        if c is None:
            c = clu_node[clu] = uf.add()
        uf.union(f, c)
        weights[(f, c)] += 1
    families = tuple(sorted(fam_node))
    by_root: dict[int, list[int]] = {}
    for node in range(len(uf)):
        by_root.setdefault(uf.find(node), []).append(node)
    resistance: dict[tuple[str, str], float] = {}
    name_of = {node: fam for fam, node in fam_node.items()}
    edges_by_root: dict[int, list[tuple[int, int, int]]] = {}
    for (f, c), w in weights.items():
        edges_by_root.setdefault(uf.find(f), []).append((f, c, w))
    for root, nodes in by_root.items():
        comp_fams = [n for n in nodes if n in name_of]
        if len(comp_fams) < 2:
            continue
        pos = {node: i for i, node in enumerate(nodes)}
        pinv = _component_pinv(edges_by_root[root], pos)
        for a in comp_fams:
            for b in comp_fams:
                i, j = pos[a], pos[b]
                value = float(pinv[i, i] + pinv[j, j] - 2.0 * pinv[i, j])
                resistance[(name_of[a], name_of[b])] = max(value, 0.0)
    matrix = tuple(
        tuple(0.0 if a == b else resistance.get((a, b)) for b in families) for a in families
    )
    return FamilyResistance(families=families, matrix=matrix)
