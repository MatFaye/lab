"""Machine-verifiable split certificates and the ``G_FC`` census (section 15).

``G_FC`` has source families and global 15-gram clusters as vertices and one
edge per row. Under exhaustive complementary CV with simultaneous family and
cluster exclusivity every edge of a connected component must fall into one
test fold, so the number of edge-containing components ``K_max`` bounds the
number of nonempty folds (five folds need ``K_max >= 5``).

With ``T_k`` the fitting rows, ``V_k`` validation/model-selection rows,
``E_k`` outer test rows and ``A_k = T_k | V_k``, one certificate per track and
fold recomputes, from identifiers only:

* the test partition of the locked roster (missing and repeated rows);
* ``A_k`` vs ``E_k`` overlap in row IDs, families, exact items, global
  clusters and raw 15-grams (``None``/``"NA"`` when items or sequences are not
  supplied, which leaves the certificate ``UNVERIFIED``, not passed);
* Track 1: ``F(A_k) & F(E_k) == {}`` (and so ``F(T_k) & F(E_k) == {}``);
  Track 2: ``F(E_k) <= F(T_k)``, validation-only support being insufficient;
* validation separation under the track's grouping rule;
* purge accounting: before/after sizes, counts by reason, lost support, and
  the unavoidable purge lower bound (below).

Unavoidable purge. When a global cluster ``c`` with ``n_c`` roster rows is
tested in ``r_c`` distinct outer folds, each of those folds must remove the
cluster's rows tested elsewhere from its fitting data, so complementary CV
purges at least ``P_min = sum_c n_c (r_c - 1)`` rows in total. Per fold the
bound is the number of non-test rows that the track's rule forces out
(rows of ``Cl(E_k)``, and on Track 1 also of ``F(E_k)``); the fold bounds sum
to ``P_min`` when every row is a roster row tested exactly once.

Track 2 support. A family whose rows touch fewer than two clusters
(``G_FC`` degree < 2) can never be tested while supported by fitting rows,
because cluster exclusivity sends all of its rows to one test fold; it and
any test family left with zero fitting rows are listed explicitly.

Membership digests (``*_id`` fields) are SHA-256 over sorted, newline-joined
identifiers (``row<TAB>value`` for maps), so a verifier holding the same
membership files can recompute every field.
"""

from __future__ import annotations

import hashlib
from collections import Counter
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, field

from .graph import CycleSpace, cycle_space
from .protocol import DEFAULT_PROTOCOL, Protocol
from .stats import UnionFind

__all__ = [
    "CERTIFICATE_FIELDS",
    "CertificateBundle",
    "ComponentFoldDiagnostic",
    "FamilySupportCheck",
    "FoldCertificate",
    "FoldSplit",
    "GFCCensus",
    "GFCComponent",
    "PurgeBound",
    "RowAttributes",
    "TrackPartition",
    "certify_splits",
    "gfc_components",
    "kgrams",
    "mapping_digest",
    "membership_digest",
]

#: Required certificate fields, in the order of section 15.
CERTIFICATE_FIELDS: tuple[str, ...] = (
    "track",
    "fold",
    "roster_id",
    "family_map_id",
    "cluster_map_id",
    "component_map_id",
    "train_before_id",
    "train_id",
    "validation_id",
    "test_id",
    "purge_id",
    "n_train_before",
    "n_train",
    "n_validation",
    "n_test",
    "n_purged_by_reason",
    "n_shared_row_ids",
    "n_shared_families",
    "n_shared_exact_items",
    "n_shared_global_clusters",
    "n_shared_raw_15grams",
    "n_test_families_absent_from_fit",
    "n_test_rows_missing",
    "n_test_rows_repeated",
    "validation_checks",
    "fit_scope_checks",
    "status",
    "reason",
)


def membership_digest(ids: Iterable[str]) -> str:
    """``sha256:<hex>`` of the sorted distinct identifiers, one per line."""
    text = "".join(f"{i}\n" for i in sorted(set(ids)))
    return "sha256:" + hashlib.sha256(text.encode("utf-8")).hexdigest()


def mapping_digest(mapping: Mapping[str, str]) -> str:
    """``sha256:<hex>`` of ``key<TAB>value`` lines sorted by key."""
    text = "".join(f"{k}\t{mapping[k]}\n" for k in sorted(mapping))
    return "sha256:" + hashlib.sha256(text.encode("utf-8")).hexdigest()


def kgrams(sequence: str, k: int = 15) -> set[str]:
    """Distinct contiguous ``k``-substrings of ``sequence`` (empty if shorter than ``k``)."""
    if k < 1:
        raise ValueError(f"k must be >= 1, got {k}")
    return {sequence[i : i + k] for i in range(len(sequence) - k + 1)}


@dataclass(frozen=True)
class RowAttributes:
    """Identifiers of every benchmark row (all tracks), under the frozen canonicalization."""

    row_ids: tuple[str, ...]
    family_ids: tuple[str, ...]
    cluster_ids: tuple[str, ...]
    item_ids: tuple[str, ...] | None = None
    sequences: tuple[str, ...] | None = None

    def __post_init__(self) -> None:
        n = len(self.row_ids)
        lengths = [len(self.family_ids), len(self.cluster_ids)]
        lengths += [len(v) for v in (self.item_ids, self.sequences) if v is not None]
        if any(m != n for m in lengths):
            raise ValueError("RowAttributes fields must have equal lengths")
        if len(set(self.row_ids)) != n:
            raise ValueError("RowAttributes repeats row ids")


@dataclass(frozen=True)
class FoldSplit:
    """Membership of one outer fold. ``train_before`` defaults to ``train | purged``."""

    track: int
    fold: int
    train: frozenset[str]
    validation: frozenset[str]
    test: tuple[str, ...]
    purged: Mapping[str, str] = field(default_factory=dict)
    train_before: frozenset[str] | None = None

    @property
    def development(self) -> frozenset[str]:
        """``A_k = T_k | V_k``."""
        return self.train | self.validation

    @property
    def before(self) -> frozenset[str]:
        return self.train_before if self.train_before is not None else self.train | set(self.purged)


@dataclass(frozen=True)
class GFCComponent:
    """One connected component of ``G_FC``."""

    component_id: str
    n_families: int
    n_clusters: int
    n_rows: int
    families: tuple[str, ...]
    #: Cycle-space dimension ``E - |I| - |J| + 1`` with one edge per row.
    q: int
    #: The same on distinct (family, cluster) pairs.
    q_simple: int


@dataclass(frozen=True)
class GFCCensus:
    """Component census of the family x cluster bipartite graph."""

    n_rows: int
    n_family_vertices: int
    n_cluster_vertices: int
    n_components: int
    k_max: int
    n_folds_required: int
    supports_required_folds: bool
    largest_component_rows: int
    largest_component_row_share: float | None
    component_map_id: str
    components: tuple[GFCComponent, ...]
    cycle_space: CycleSpace


def gfc_components(
    row_ids: Sequence[str],
    family_ids: Sequence[str],
    cluster_ids: Sequence[str],
    n_folds_required: int = 5,
) -> tuple[GFCCensus, dict[str, str]]:
    """Connected components of ``G_FC`` and the row -> component map.

    Families and clusters live in separate vertex namespaces. Components are
    labeled ``GFC0001, ...`` by descending row count, then smallest family ID.
    """
    if not (len(row_ids) == len(family_ids) == len(cluster_ids)):
        raise ValueError("row_ids, family_ids and cluster_ids must have equal lengths")
    uf = UnionFind()
    fam_node: dict[str, int] = {}
    clu_node: dict[str, int] = {}
    edge_root_node: list[int] = []
    for fam, clu in zip(family_ids, cluster_ids, strict=True):
        f = fam_node.get(fam)
        if f is None:
            f = fam_node[fam] = uf.add()
        c = clu_node.get(clu)
        if c is None:
            c = clu_node[clu] = uf.add()
        uf.union(f, c)
        edge_root_node.append(f)
    comp_families: dict[int, set[str]] = {}
    comp_clusters: dict[int, set[str]] = {}
    comp_rows: Counter[int] = Counter()
    comp_pairs: dict[int, set[tuple[str, str]]] = {}
    for fam, clu, node in zip(family_ids, cluster_ids, edge_root_node, strict=True):
        comp_pairs.setdefault(uf.find(node), set()).add((fam, clu))
    for fam, node in fam_node.items():
        comp_families.setdefault(uf.find(node), set()).add(fam)
    for clu, node in clu_node.items():
        comp_clusters.setdefault(uf.find(node), set()).add(clu)
    roots = [uf.find(n) for n in edge_root_node]
    comp_rows.update(roots)
    ordered = sorted(comp_families, key=lambda r: (-comp_rows[r], min(comp_families[r])))
    width = max(4, len(str(len(ordered))))
    label = {root: f"GFC{i + 1:0{width}d}" for i, root in enumerate(ordered)}
    components = tuple(
        GFCComponent(
            component_id=label[r],
            n_families=len(comp_families[r]),
            n_clusters=len(comp_clusters.get(r, ())),
            n_rows=comp_rows[r],
            families=tuple(sorted(comp_families[r])),
            q=comp_rows[r] - len(comp_families[r]) - len(comp_clusters.get(r, ())) + 1,
            q_simple=len(comp_pairs[r]) - len(comp_families[r]) - len(comp_clusters.get(r, ())) + 1,
        )
        for r in ordered
    )
    component_of_row = {row: label[root] for row, root in zip(row_ids, roots, strict=True)}
    n_rows = len(row_ids)
    largest = components[0].n_rows if components else 0
    census = GFCCensus(
        n_rows=n_rows,
        n_family_vertices=len(fam_node),
        n_cluster_vertices=len(clu_node),
        n_components=len(components),
        k_max=len(components),
        n_folds_required=n_folds_required,
        supports_required_folds=len(components) >= n_folds_required,
        largest_component_rows=largest,
        largest_component_row_share=largest / n_rows if n_rows else None,
        component_map_id=mapping_digest(component_of_row),
        components=components,
        cycle_space=cycle_space(family_ids, cluster_ids, stratum="all_rows"),
    )
    return census, component_of_row


@dataclass(frozen=True)
class FoldCertificate:
    """One section 15 certificate. The first 28 fields are the required ones."""

    track: int
    fold: int
    roster_id: str
    family_map_id: str
    cluster_map_id: str
    component_map_id: str
    train_before_id: str
    train_id: str
    validation_id: str
    test_id: str
    purge_id: str
    n_train_before: int
    n_train: int
    n_validation: int
    n_test: int
    n_purged_by_reason: dict[str, int]
    n_shared_row_ids: int
    n_shared_families: int
    n_shared_exact_items: int | None
    n_shared_global_clusters: int
    n_shared_raw_15grams: int | None
    n_test_families_absent_from_fit: int
    n_test_rows_missing: int
    n_test_rows_repeated: int
    validation_checks: dict[str, bool | None]
    fit_scope_checks: dict[str, bool | None]
    status: str
    reason: str
    # Supplementary disclosure.
    n_fit_families: int
    n_fit_clusters: int
    n_test_families: int
    n_test_clusters: int
    n_families_lost_to_purge: int
    n_clusters_lost_to_purge: int
    n_test_rows_outside_roster: int
    n_rows_without_attributes: int
    unsupported_test_families: tuple[str, ...]
    #: Unavoidable purge of this fold: non-test rows the track's rule forces out.
    p_min_fold: int
    #: Rows actually removed, ``|train_before - train|``.
    n_purged: int
    #: ``n_purged - p_min_fold``: purges beyond the unavoidable ones (negative = leakage).
    n_purge_excess: int
    #: Track 2: test families whose ``G_FC`` degree (distinct clusters) is below 2.
    n_test_families_degree_lt_2: int | None

    def required(self) -> dict[str, object]:
        """Only the required fields, in section 15 order."""
        return {name: getattr(self, name) for name in CERTIFICATE_FIELDS}


@dataclass(frozen=True)
class TrackPartition:
    """Whether the test sets of a track partition its locked roster exactly once."""

    track: int
    roster_source: str
    roster_id: str
    n_roster_rows: int
    folds: tuple[int, ...]
    n_test_entries: int
    n_missing: int
    n_repeated: int
    n_outside_roster: int
    partition_exact: bool
    purged_design: bool
    n_purged_rows: int


@dataclass(frozen=True)
class PurgeBound:
    """Unavoidable purge ``P_min = sum_c n_c (r_c - 1)`` of one track vs realized purges."""

    track: int
    p_min: int
    n_clusters_tested_in_several_folds: int
    max_folds_per_cluster: int
    p_min_by_fold: dict[int, int]
    sum_p_min_by_fold: int
    n_purged_by_fold: dict[int, int]
    n_purged_total: int
    n_purge_excess_total: int
    #: ``sum_p_min_by_fold == p_min`` (true when all fold-eligible rows are roster rows).
    bound_identity_holds: bool
    #: Every fold purged at least its unavoidable rows.
    meets_lower_bound: bool


@dataclass(frozen=True)
class FamilySupportCheck:
    """Track 2: families that cannot be, or are not, supported by fitting rows."""

    track: int
    degree_scope: str
    n_families: int
    low_degree_families: tuple[str, ...]
    low_degree_test_families: tuple[str, ...]
    #: ``(fold, family)`` for test families with zero fitting rows.
    zero_fit_families: tuple[tuple[int, str], ...]
    passes: bool


@dataclass(frozen=True)
class ComponentFoldDiagnostic:
    """Predicate 5: are ``G_FC`` components kept within one test fold?"""

    track: int
    k_max: int
    n_nonempty_test_folds: int
    n_components_in_roster: int
    n_components_split_across_test_folds: int
    split_component_ids: tuple[str, ...]
    complementary_cv_feasible: bool


@dataclass(frozen=True)
class CertificateBundle:
    """Census, per-track partition checks, component diagnostics and fold certificates."""

    census: GFCCensus
    partitions: tuple[TrackPartition, ...]
    component_diagnostics: tuple[ComponentFoldDiagnostic, ...]
    certificates: tuple[FoldCertificate, ...]
    all_pass: bool
    purge_bounds: tuple[PurgeBound, ...] = ()
    family_support: tuple[FamilySupportCheck, ...] = ()
    #: ``(E, |I|, |J|, K, q)`` of ``G_FC`` on all rows and on each track's roster.
    cycle_spaces: tuple[CycleSpace, ...] = ()


def _status(checks: Iterable[tuple[str, bool | None]]) -> tuple[str, str]:
    failed = [name for name, ok in checks if ok is False]
    unverified = [name for name, ok in checks if ok is None]
    if failed:
        msg = "failed: " + ", ".join(failed)
        if unverified:
            msg += "; unverified: " + ", ".join(unverified)
        return "FAIL", msg
    if unverified:
        return "UNVERIFIED", "unverified: " + ", ".join(unverified)
    return "PASS", "all predicates verified"


def certify_splits(
    attributes: RowAttributes,
    splits: Sequence[FoldSplit],
    evaluation_rows: Mapping[int, Collection[str]] | None = None,
    protocol: Protocol = DEFAULT_PROTOCOL,
) -> CertificateBundle:
    """Recompute every certificate field from identifiers.

    Args:
        attributes: Family, cluster and optionally exact-item and sequence of
            every row referenced by ``splits``.
        splits: One :class:`FoldSplit` per ``(track, fold)``.
        evaluation_rows: Locked evaluation roster per track. Without it the
            roster is taken as the union of the track's test sets, so missing
            rows cannot be detected (``roster_source`` says which applied).
        protocol: Supplies ``kgram_k`` and the number of folds.
    """
    k = protocol.kgram_k
    family = dict(zip(attributes.row_ids, attributes.family_ids, strict=True))
    cluster = dict(zip(attributes.row_ids, attributes.cluster_ids, strict=True))
    item = (
        dict(zip(attributes.row_ids, attributes.item_ids, strict=True))
        if attributes.item_ids is not None
        else None
    )
    grams: dict[str, set[str]] | None = (
        {r: kgrams(s, k) for r, s in zip(attributes.row_ids, attributes.sequences, strict=True)}
        if attributes.sequences is not None
        else None
    )
    census, component_of_row = gfc_components(
        attributes.row_ids, attributes.family_ids, attributes.cluster_ids, len(protocol.folds)
    )
    family_map_id = mapping_digest(family)
    cluster_map_id = mapping_digest(cluster)

    def fams(rows: Iterable[str]) -> set[str]:
        return {family[r] for r in rows if r in family}

    def clus(rows: Iterable[str]) -> set[str]:
        return {cluster[r] for r in rows if r in cluster}

    def items(rows: Iterable[str]) -> set[str] | None:
        return None if item is None else {item[r] for r in rows if r in item}

    def gram_set(rows: Iterable[str]) -> set[str] | None:
        if grams is None:
            return None
        out: set[str] = set()
        for r in rows:
            out |= grams.get(r, set())
        return out

    def overlap(a: set[str] | None, b: set[str] | None) -> int | None:
        return None if a is None or b is None else len(a & b)

    partitions: list[TrackPartition] = []
    diagnostics: list[ComponentFoldDiagnostic] = []
    certificates: list[FoldCertificate] = []
    purge_bounds: list[PurgeBound] = []
    family_support: list[FamilySupportCheck] = []
    cycle_spaces: list[CycleSpace] = [census.cycle_space]
    tracks = sorted({s.track for s in splits})
    for track in tracks:
        track_splits = sorted((s for s in splits if s.track == track), key=lambda s: s.fold)
        test_counts: Counter[str] = Counter()
        for s in track_splits:
            test_counts.update(s.test)
        if evaluation_rows is not None and track in evaluation_rows:
            roster = set(evaluation_rows[track])
            source = "provided"
        else:
            roster = set(test_counts)
            source = "inferred_from_test_sets"
        roster_id = membership_digest(roster)
        n_missing = len(roster - set(test_counts))
        repeated_rows = {r for r, n in test_counts.items() if n > 1}
        outside = set(test_counts) - roster
        n_purged_total = sum(len(s.purged) for s in track_splits)
        partitions.append(
            TrackPartition(
                track=track,
                roster_source=source,
                roster_id=roster_id,
                n_roster_rows=len(roster),
                folds=tuple(s.fold for s in track_splits),
                n_test_entries=sum(test_counts.values()),
                n_missing=n_missing,
                n_repeated=len(repeated_rows),
                n_outside_roster=len(outside),
                partition_exact=n_missing == 0 and not repeated_rows and not outside,
                purged_design=n_purged_total > 0,
                n_purged_rows=n_purged_total,
            )
        )
        comp_folds: dict[str, set[int]] = {}
        for s in track_splits:
            for r in s.test:
                comp = component_of_row.get(r)
                if comp is not None:
                    comp_folds.setdefault(comp, set()).add(s.fold)
        split_ids = tuple(sorted(c for c, fs in comp_folds.items() if len(fs) > 1))
        nonempty = sum(1 for s in track_splits if s.test)
        known_roster = sorted(r for r in roster if r in family)
        cycle_spaces.append(
            cycle_space(
                [family[r] for r in known_roster],
                [cluster[r] for r in known_roster],
                stratum=f"track{track}_roster",
            )
        )
        # P_min = sum_c n_c (r_c - 1) over roster clusters.
        n_c: Counter[str] = Counter(cluster[r] for r in known_roster)
        folds_of_cluster: dict[str, set[int]] = {}
        for s in track_splits:
            for r in s.test:
                if r in cluster:
                    folds_of_cluster.setdefault(cluster[r], set()).add(s.fold)
        r_c = {c: len(fs) for c, fs in folds_of_cluster.items()}
        p_min = sum(n_c[c] * (r - 1) for c, r in r_c.items())
        # G_FC degree of each family over the rows this track references.
        universe: set[str] = set()
        for s in track_splits:
            universe |= s.before | s.validation | set(s.test) | set(s.purged)
        clusters_of_family: dict[str, set[str]] = {}
        for r in universe:
            if r in family:
                clusters_of_family.setdefault(family[r], set()).add(cluster[r])
        low_degree = {f for f, cs in clusters_of_family.items() if len(cs) < 2}
        p_min_by_fold: dict[int, int] = {}
        n_purged_by_fold: dict[int, int] = {}
        zero_fit: list[tuple[int, str]] = []
        tested_families: set[str] = set()
        diagnostics.append(
            ComponentFoldDiagnostic(
                track=track,
                k_max=census.k_max,
                n_nonempty_test_folds=nonempty,
                n_components_in_roster=len(comp_folds),
                n_components_split_across_test_folds=len(split_ids),
                split_component_ids=split_ids,
                complementary_cv_feasible=census.k_max >= nonempty and not split_ids,
            )
        )

        for s in track_splits:
            fit, val, dev = s.train, s.validation, s.development
            test_set = set(s.test)
            before = s.before
            referenced = before | val | test_set | set(s.purged)
            n_unknown = sum(1 for r in referenced if r not in family)
            f_fit, f_val, f_dev, f_test = fams(fit), fams(val), fams(dev), fams(test_set)
            c_fit, c_val, c_dev, c_test = clus(fit), clus(val), clus(dev), clus(test_set)
            n_items = overlap(items(dev), items(test_set))
            n_grams = overlap(gram_set(dev), gram_set(test_set))
            n_repeated = sum(1 for r in test_set if test_counts[r] > 1)
            unsupported = tuple(sorted(f_test - f_fit))
            purged_rows = set(s.purged)
            eligible = (before | val) - test_set
            forced = {
                r
                for r in eligible
                if r in family
                and (cluster[r] in c_test or (track == 1 and family[r] in f_test))
            }
            p_min_fold = len(forced)
            n_purged = len(before - fit)
            p_min_by_fold[s.fold] = p_min_fold
            n_purged_by_fold[s.fold] = n_purged
            tested_families |= f_test
            low_degree_test = sorted(f_test & low_degree)
            if track != 1:
                zero_fit.extend((s.fold, f) for f in unsupported)
            validation_checks: dict[str, bool | None] = {
                "validation_disjoint_from_test_rows": not (val & test_set),
                "validation_disjoint_from_fit_rows": not (val & fit),
            }
            if track == 1:
                validation_checks["validation_families_disjoint_from_test"] = not (f_val & f_test)
                validation_checks["validation_families_disjoint_from_fit"] = not (f_val & f_fit)
            else:
                validation_checks["validation_clusters_disjoint_from_test"] = not (c_val & c_test)
                validation_checks["validation_clusters_disjoint_from_fit"] = not (c_val & c_fit)
            fit_checks: dict[str, bool | None] = {
                "all_rows_have_attributes": n_unknown == 0,
                "train_subset_of_train_before": fit <= before,
                "purge_accounts_for_removed_rows": (before - fit) == purged_rows,
                "purged_rows_not_in_fit": not (purged_rows & fit),
                "test_rows_in_roster": not (test_set - roster),
                "test_partition_exact": n_missing == 0 and not repeated_rows and not outside,
                "development_test_rows_disjoint": not (dev & test_set),
                "exact_items_disjoint": None if n_items is None else n_items == 0,
                "global_clusters_disjoint": not (c_dev & c_test),
                "raw_15grams_disjoint": None if n_grams is None else n_grams == 0,
            }
            if track == 1:
                fit_checks["families_disjoint_development"] = not (f_dev & f_test)
                fit_checks["families_disjoint_fit"] = not (f_fit & f_test)
            else:
                fit_checks["test_families_supported_by_fit"] = f_test <= f_fit
                fit_checks["test_families_degree_ge_2"] = not low_degree_test
            status, reason = _status([*validation_checks.items(), *fit_checks.items()])
            certificates.append(
                FoldCertificate(
                    track=track,
                    fold=s.fold,
                    roster_id=roster_id,
                    family_map_id=family_map_id,
                    cluster_map_id=cluster_map_id,
                    component_map_id=census.component_map_id,
                    train_before_id=membership_digest(before),
                    train_id=membership_digest(fit),
                    validation_id=membership_digest(val),
                    test_id=membership_digest(test_set),
                    purge_id=mapping_digest(dict(s.purged)),
                    n_train_before=len(before),
                    n_train=len(fit),
                    n_validation=len(val),
                    n_test=len(s.test),
                    n_purged_by_reason=dict(sorted(Counter(s.purged.values()).items())),
                    n_shared_row_ids=len(dev & test_set),
                    n_shared_families=len(f_dev & f_test),
                    n_shared_exact_items=n_items,
                    n_shared_global_clusters=len(c_dev & c_test),
                    n_shared_raw_15grams=n_grams,
                    n_test_families_absent_from_fit=len(unsupported),
                    n_test_rows_missing=n_missing,
                    n_test_rows_repeated=n_repeated,
                    validation_checks=validation_checks,
                    fit_scope_checks=fit_checks,
                    status=status,
                    reason=reason,
                    n_fit_families=len(f_fit),
                    n_fit_clusters=len(c_fit),
                    n_test_families=len(f_test),
                    n_test_clusters=len(c_test),
                    n_families_lost_to_purge=len(fams(before) - f_fit),
                    n_clusters_lost_to_purge=len(clus(before) - c_fit),
                    n_test_rows_outside_roster=len(test_set - roster),
                    n_rows_without_attributes=n_unknown,
                    unsupported_test_families=unsupported,
                    p_min_fold=p_min_fold,
                    n_purged=n_purged,
                    n_purge_excess=n_purged - p_min_fold,
                    n_test_families_degree_lt_2=None if track == 1 else len(low_degree_test),
                )
            )
        sum_bound = sum(p_min_by_fold.values())
        n_purged_total = sum(n_purged_by_fold.values())
        purge_bounds.append(
            PurgeBound(
                track=track,
                p_min=p_min,
                n_clusters_tested_in_several_folds=sum(1 for r in r_c.values() if r > 1),
                max_folds_per_cluster=max(r_c.values(), default=0),
                p_min_by_fold=p_min_by_fold,
                sum_p_min_by_fold=sum_bound,
                n_purged_by_fold=n_purged_by_fold,
                n_purged_total=n_purged_total,
                n_purge_excess_total=n_purged_total - sum_bound,
                bound_identity_holds=sum_bound == p_min,
                meets_lower_bound=all(
                    n_purged_by_fold[k] >= p_min_by_fold[k] for k in p_min_by_fold
                ),
            )
        )
        if track != 1:
            low_test = tuple(sorted(low_degree & tested_families))
            family_support.append(
                FamilySupportCheck(
                    track=track,
                    degree_scope="rows referenced by the track's splits",
                    n_families=len(clusters_of_family),
                    low_degree_families=tuple(sorted(low_degree)),
                    low_degree_test_families=low_test,
                    zero_fit_families=tuple(sorted(zero_fit)),
                    passes=not low_test and not zero_fit,
                )
            )
    return CertificateBundle(
        census=census,
        partitions=tuple(partitions),
        component_diagnostics=tuple(diagnostics),
        certificates=tuple(certificates),
        all_pass=bool(certificates) and all(c.status == "PASS" for c in certificates),
        purge_bounds=tuple(purge_bounds),
        family_support=tuple(family_support),
        cycle_spaces=tuple(cycle_spaces),
    )
