"""G_FC census, component counting and per-fold leakage certificates."""

from __future__ import annotations

import json
from collections import deque

import pytest

from sap_evaluator.certificates import (
    CERTIFICATE_FIELDS,
    FoldCertificate,
    FoldSplit,
    RowAttributes,
    certify_splits,
    gfc_components,
    kgrams,
    mapping_digest,
    membership_digest,
)
from sap_evaluator.protocol import Protocol
from sap_evaluator.serialize import dumps


def _bfs_components(families: list[str], clusters: list[str]) -> int:
    adj: dict[tuple[str, str], set[tuple[str, str]]] = {}
    for f, c in zip(families, clusters, strict=True):
        adj.setdefault(("F", f), set()).add(("C", c))
        adj.setdefault(("C", c), set()).add(("F", f))
    seen: set[tuple[str, str]] = set()
    n = 0
    for start in adj:
        if start in seen:
            continue
        n += 1
        queue = deque([start])
        seen.add(start)
        while queue:
            for nxt in adj[queue.popleft()]:
                if nxt not in seen:
                    seen.add(nxt)
                    queue.append(nxt)
    return n


def test_gfc_components_and_k_max() -> None:
    # F1-c1-F2 linked by shared cluster c1; F3 alone; F4-c4, F4-c5 one component.
    rows = ["r1", "r2", "r3", "r4", "r5", "r6"]
    fams = ["F1", "F2", "F2", "F3", "F4", "F4"]
    clus = ["c1", "c1", "c2", "c3", "c4", "c5"]
    census, comp = gfc_components(rows, fams, clus, n_folds_required=5)
    assert census.n_components == census.k_max == 3
    assert not census.supports_required_folds
    assert census.n_family_vertices == 4 and census.n_cluster_vertices == 5
    sizes = [(c.n_families, c.n_clusters, c.n_rows) for c in census.components]
    assert sizes == [(2, 2, 3), (1, 2, 2), (1, 1, 1)]
    assert comp["r1"] == comp["r2"] == comp["r3"] == "GFC0001"
    assert comp["r4"] == "GFC0003"
    assert census.largest_component_row_share == pytest.approx(0.5)
    assert census.component_map_id == mapping_digest(comp)


def test_gfc_component_count_matches_bfs() -> None:
    import random

    rng = random.Random(4)
    for _ in range(20):
        n = rng.randint(1, 40)
        fams = [f"F{rng.randint(0, 8)}" for _ in range(n)]
        clus = [f"C{rng.randint(0, 12)}" for _ in range(n)]
        census, _ = gfc_components([f"r{i}" for i in range(n)], fams, clus)
        assert census.k_max == _bfs_components(fams, clus)
        assert sum(c.n_rows for c in census.components) == n


def _attrs(with_items: bool = True, with_sequences: bool = True) -> RowAttributes:
    # Families A..E, one or two clusters each; items/sequences unique per row.
    rows = [f"r{i}" for i in range(10)]
    fams = ["A", "A", "B", "B", "C", "C", "D", "D", "E", "E"]
    clus = ["a1", "a2", "b1", "b2", "c1", "c2", "d1", "d2", "e1", "e2"]
    items = [f"item{i}" for i in range(10)]
    seqs = [chr(65 + i) * 20 for i in range(10)]  # no 15-gram shared between rows
    return RowAttributes(
        row_ids=tuple(rows),
        family_ids=tuple(fams),
        cluster_ids=tuple(clus),
        item_ids=tuple(items) if with_items else None,
        sequences=tuple(seqs) if with_sequences else None,
    )


def _track1_splits() -> list[FoldSplit]:
    fam_rows = {f: [f"r{2 * i}", f"r{2 * i + 1}"] for i, f in enumerate("ABCDE")}
    out = []
    for k, f in enumerate("ABCDE"):
        test = tuple(fam_rows[f])
        others = [r for g, rs in fam_rows.items() if g != f for r in rs]
        val = frozenset(fam_rows["ABCDE"[(k + 1) % 5]])
        out.append(
            FoldSplit(track=1, fold=k, train=frozenset(others) - val, validation=val, test=test)
        )
    return out


def test_clean_track1_split_passes_every_predicate() -> None:
    attrs = _attrs()
    bundle = certify_splits(attrs, _track1_splits(), {1: set(attrs.row_ids)})
    assert bundle.all_pass
    for cert in bundle.certificates:
        assert cert.status == "PASS", cert.reason
        assert cert.n_shared_families == cert.n_shared_global_clusters == 0
        assert cert.n_shared_exact_items == 0 and cert.n_shared_raw_15grams == 0
        assert cert.n_test_rows_missing == cert.n_test_rows_repeated == 0
        assert (cert.n_train, cert.n_validation, cert.n_test) == (6, 2, 2)
        assert cert.train_id == membership_digest(_track1_splits()[cert.fold].train)
    (partition,) = bundle.partitions
    assert partition.partition_exact and partition.roster_source == "provided"


def test_required_fields_are_present_in_order() -> None:
    attrs = _attrs()
    bundle = certify_splits(attrs, _track1_splits())
    cert = bundle.certificates[0]
    assert tuple(cert.required()) == CERTIFICATE_FIELDS
    payload = json.loads(dumps(cert))
    assert list(payload)[: len(CERTIFICATE_FIELDS)] == list(CERTIFICATE_FIELDS)
    assert len(CERTIFICATE_FIELDS) == 28


def test_track1_family_leakage_is_detected() -> None:
    attrs = _attrs()
    splits = _track1_splits()
    leaky = splits[0]
    # Put one row of the test family A into training.
    splits[0] = FoldSplit(1, 0, leaky.train | {"r1"}, leaky.validation, ("r0",))
    bundle = certify_splits(attrs, splits, {1: set(attrs.row_ids)})
    cert = bundle.certificates[0]
    assert cert.status == "FAIL"
    assert cert.fit_scope_checks["families_disjoint_fit"] is False
    assert cert.fit_scope_checks["families_disjoint_development"] is False
    assert cert.n_shared_families == 1
    # r1 is now missing from every test set.
    assert cert.n_test_rows_missing == 1
    assert cert.fit_scope_checks["test_partition_exact"] is False
    assert not bundle.all_pass


def test_cluster_item_and_kgram_leakage_are_detected() -> None:
    base = _attrs()
    clusters = list(base.cluster_ids)
    clusters[2] = "a1"  # B's first row shares global cluster a1 with family A
    items = list(base.item_ids or ())
    items[4] = "item0"  # C's first row is the same exact item as r0
    seqs = [chr(65 + i) * 20 for i in range(10)]
    seqs[6] = "Q" * 5 + "A" * 15  # D's first row shares a 15-gram with r0
    attrs = RowAttributes(base.row_ids, base.family_ids, tuple(clusters), tuple(items), tuple(seqs))
    cert = certify_splits(attrs, _track1_splits()).certificates[0]  # fold 0 tests family A
    assert cert.status == "FAIL"
    assert cert.n_shared_global_clusters == 1
    assert cert.n_shared_exact_items == 1
    assert cert.n_shared_raw_15grams == 1
    for name in ("global_clusters_disjoint", "exact_items_disjoint", "raw_15grams_disjoint"):
        assert cert.fit_scope_checks[name] is False


def test_missing_items_and_sequences_leave_certificate_unverified() -> None:
    attrs = _attrs(with_items=False, with_sequences=False)
    bundle = certify_splits(attrs, _track1_splits(), {1: set(attrs.row_ids)})
    for cert in bundle.certificates:
        assert cert.status == "UNVERIFIED"
        assert cert.n_shared_exact_items is None and cert.n_shared_raw_15grams is None
        assert "exact_items_disjoint" in cert.reason and "raw_15grams_disjoint" in cert.reason
        assert json.loads(dumps(cert))["n_shared_raw_15grams"] == "NA"
    assert not bundle.all_pass


def test_track2_support_and_purge_accounting() -> None:
    attrs = _attrs(with_items=False, with_sequences=False)
    # Track 2: test cluster a1 (family A); A must still appear in fit via a2.
    good = FoldSplit(
        track=2,
        fold=0,
        train=frozenset({"r1", "r2", "r3", "r4", "r5", "r6", "r7", "r8"}),
        validation=frozenset(),
        test=("r0",),
        purged={"r9": "shared_15gram"},
    )
    # Fold 1 tests family E wholly: E is absent from fit (unsupported).
    unsupported = FoldSplit(
        track=2,
        fold=1,
        train=frozenset({"r0", "r1", "r2", "r3"}),
        validation=frozenset({"r4", "r5", "r6", "r7"}),
        test=("r8", "r9"),
        purged={},
    )
    bundle = certify_splits(attrs, [good, unsupported], {2: {"r0", "r8", "r9"}})
    c0, c1 = bundle.certificates
    assert c0.fit_scope_checks["test_families_supported_by_fit"] is True
    assert c0.n_train_before == 9 and c0.n_train == 8
    assert c0.n_purged_by_reason == {"shared_15gram": 1}
    assert c0.fit_scope_checks["purge_accounts_for_removed_rows"] is True
    assert c0.n_families_lost_to_purge == 0 and c0.n_clusters_lost_to_purge == 1
    assert c1.fit_scope_checks["test_families_supported_by_fit"] is False
    assert c1.n_test_families_absent_from_fit == 1
    assert c1.unsupported_test_families == ("E",)
    assert c1.status == "FAIL"
    (partition,) = bundle.partitions
    assert partition.purged_design and partition.n_purged_rows == 1


def test_validation_separation_and_purge_mismatch() -> None:
    attrs = _attrs(with_items=False, with_sequences=False)
    split = FoldSplit(
        track=1,
        fold=0,
        train=frozenset({"r2", "r4", "r6", "r8"}),
        validation=frozenset({"r3", "r0"}),  # shares family B with fit and a test row
        test=("r0", "r1"),
        purged={"r5": "family"},
        train_before=frozenset({"r2", "r4", "r6", "r8", "r5", "r7"}),
    )
    cert = certify_splits(attrs, [split]).certificates[0]
    assert cert.validation_checks["validation_disjoint_from_test_rows"] is False
    assert cert.validation_checks["validation_families_disjoint_from_fit"] is False
    assert cert.validation_checks["validation_families_disjoint_from_test"] is False
    # r7 left training without a purge record.
    assert cert.fit_scope_checks["purge_accounts_for_removed_rows"] is False
    assert cert.status == "FAIL"


def test_repeated_test_rows_and_component_split_diagnostic() -> None:
    attrs = _attrs(with_items=False, with_sequences=False)
    splits = [
        FoldSplit(1, 0, frozenset({"r4", "r5"}), frozenset(), ("r0", "r1", "r2")),
        FoldSplit(1, 1, frozenset({"r6", "r7"}), frozenset(), ("r2", "r3")),
    ]
    bundle = certify_splits(attrs, splits, {1: {"r0", "r1", "r2", "r3"}})
    c0, c1 = bundle.certificates
    assert c0.n_test_rows_repeated == 1 and c1.n_test_rows_repeated == 1
    assert c0.fit_scope_checks["test_partition_exact"] is False
    (diag,) = bundle.component_diagnostics
    # Family B's component (r2, r3) is split across folds 0 and 1.
    assert diag.n_components_split_across_test_folds == 1
    assert not diag.complementary_cv_feasible


def test_digests_and_kgrams() -> None:
    assert membership_digest(["b", "a", "a"]) == membership_digest(["a", "b"])
    assert membership_digest([]) != membership_digest([""])
    assert mapping_digest({"r1": "F"}) != mapping_digest({"r1": "G"})
    assert kgrams("ABCDEFGHIJKLMNOP", 15) == {"ABCDEFGHIJKLMNO", "BCDEFGHIJKLMNOP"}
    assert kgrams("SHORT", 15) == set()
    with pytest.raises(ValueError):
        kgrams("A", 0)
    assert Protocol().kgram_k == 15


def test_certificate_dataclass_has_required_fields() -> None:
    names = [f for f in FoldCertificate.__dataclass_fields__]
    assert tuple(names[: len(CERTIFICATE_FIELDS)]) == CERTIFICATE_FIELDS
