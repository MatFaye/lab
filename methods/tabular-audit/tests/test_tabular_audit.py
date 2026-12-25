"""Test suite for tabular_audit. Run from the project root with ``pytest``."""

from __future__ import annotations

import csv
import io
import json
import math
import os
import random
import statistics
import string
import subprocess
import sys
from collections import defaultdict, deque
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest

import tabular_audit
from tabular_audit import (
    audit_bipartite_connectivity,
    audit_circular_roster,
    audit_cross_source_duplicates,
    audit_data_contract,
    cluster_shared_kgrams,
    kgram_fit_id,
    require_same_kgram_fit,
    summarize_cross_source_duplicates,
    two_level_bootstrap_ci,
)
from tabular_audit.cli import InputError, _parse_table, main

ROOT = Path(__file__).resolve().parents[1]
#: 62 distinct characters, so every substring of it occurs exactly once.
ALPHABET = string.ascii_uppercase + string.ascii_lowercase + string.digits


# --------------------------------------------------------------------------- #
# Helpers and brute-force references
# --------------------------------------------------------------------------- #
def write_table(
    path: Path, header: Sequence[str], rows: Sequence[Sequence[Any]], delimiter: str = ","
) -> Path:
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, delimiter=delimiter)
        writer.writerow(header)
        writer.writerows(rows)
    return path


def run_cli(capsys: pytest.CaptureFixture[str], *argv: str) -> tuple[int, Any, str]:
    code = main(list(argv))
    captured = capsys.readouterr()
    payload = json.loads(captured.out) if code == 0 else None
    return code, payload, captured.err


def bfs_source_components(edges: Sequence[tuple[str, str]]) -> list[set[str]]:
    """Source sets of each connected component, by plain BFS."""
    adjacency: dict[tuple[str, str], set[tuple[str, str]]] = defaultdict(set)
    for s, c in edges:
        adjacency[("S", s)].add(("C", c))
        adjacency[("C", c)].add(("S", s))
    seen: set[tuple[str, str]] = set()
    components: list[set[str]] = []
    for start in adjacency:
        if start in seen:
            continue
        seen.add(start)
        queue, sources = deque([start]), set()
        while queue:
            node = queue.popleft()
            if node[0] == "S":
                sources.add(node[1])
            for nxt in adjacency[node]:
                if nxt not in seen:
                    seen.add(nxt)
                    queue.append(nxt)
        components.append(sources)
    return components


def brute_kgram_partition(items: Sequence[str], k: int) -> set[frozenset[str]]:
    distinct = sorted(set(items))
    grams = {s: {s[i : i + k] for i in range(len(s) - k + 1)} for s in distinct}
    parent = {s: s for s in distinct}

    def find(x: str) -> str:
        while parent[x] != x:
            x = parent[x]
        return x

    for i, a in enumerate(distinct):
        for b in distinct[i + 1 :]:
            if grams[a] & grams[b]:
                parent[find(a)] = find(b)
    groups: dict[str, set[str]] = defaultdict(set)
    for s in distinct:
        groups[find(s)].add(s)
    return {frozenset(g) for g in groups.values()}


def partition_of(mapping: dict[str, str]) -> set[frozenset[str]]:
    groups: dict[str, set[str]] = defaultdict(set)
    for item, label in mapping.items():
        groups[label].add(item)
    return {frozenset(g) for g in groups.values()}


def linear_quantile(sorted_values: Sequence[float], q: float) -> float:
    pos = q * (len(sorted_values) - 1)
    lo = math.floor(pos)
    hi = min(lo + 1, len(sorted_values) - 1)
    return sorted_values[lo] + (sorted_values[hi] - sorted_values[lo]) * (pos - lo)


def naive_two_level(
    base: list[list[float]],
    cur: list[list[float]],
    clusters: list[str],
    paired: bool,
    B: int,
    seed: int,
) -> tuple[float, float]:
    """Per-observation reference for two_level_bootstrap_ci (same RNG call order)."""
    labels = sorted(set(clusters))
    members = [[i for i, c in enumerate(clusters) if c == lab] for lab in labels]
    rng = random.Random(seed)
    n_b, n_c = len(base), len(cur)
    n_s = max(n_b, n_c)

    def mae(errors: list[float], obs: list[int]) -> float:
        return sum(errors[i] for i in obs) / len(obs)

    reps: list[float] = []
    for _ in range(B):
        draw = rng.choices(range(len(labels)), k=len(labels))
        obs = [i for c in draw for i in members[c]]
        if paired or n_b == 1 or n_c == 1:
            seeds = rng.choices(range(n_s), k=n_s) if n_s > 1 else [0]
            cur_m = statistics.fmean(mae(cur[s if n_c > 1 else 0], obs) for s in seeds)
            base_m = statistics.fmean(mae(base[s if n_b > 1 else 0], obs) for s in seeds)
        else:
            cur_seeds = rng.choices(range(n_c), k=n_c)
            base_seeds = rng.choices(range(n_b), k=n_b)
            cur_m = statistics.fmean(mae(cur[s], obs) for s in cur_seeds)
            base_m = statistics.fmean(mae(base[s], obs) for s in base_seeds)
        reps.append(cur_m - base_m)
    reps.sort()
    return linear_quantile(reps, 0.025), linear_quantile(reps, 0.975)


def noisy_errors(
    n_obs: int, n_seeds: int, shift: float, rng: random.Random, clusters: list[str]
) -> list[list[float]]:
    """Absolute errors with a per-cluster effect, per-seed noise and a mean shift."""
    cluster_effect = {c: rng.uniform(0.0, 2.0) for c in sorted(set(clusters))}
    out = []
    for _ in range(n_seeds):
        seed_effect = rng.gauss(0.0, 0.05)
        out.append(
            [
                abs(cluster_effect[clusters[i]] + seed_effect + shift + rng.gauss(0.0, 0.3))
                for i in range(n_obs)
            ]
        )
    return out


# --------------------------------------------------------------------------- #
# 1. audit_bipartite_connectivity
# --------------------------------------------------------------------------- #
def test_bipartite_empty_input() -> None:
    result = audit_bipartite_connectivity([], "source", "cond")
    assert result == {
        "n_obs": 0,
        "n_skipped": 0,
        "n_sources": 0,
        "n_conditions": 0,
        "n_components": 0,
        "largest_comp_sources": 0,
        "largest_comp_obs_pct": 0.0,
        "isolated_sources": 0,
        "isolated_source_ids": [],
        "min_bridging_edges": 0,
        "obs_on_shared_cond_pct": 0.0,
    }


def test_bipartite_fully_connected_chain() -> None:
    rows = [
        {"source": "S1", "cond": "C1"},
        {"source": "S2", "cond": "C1"},
        {"source": "S2", "cond": "C2"},
        {"source": "S3", "cond": "C2"},
    ]
    result = audit_bipartite_connectivity(rows, "source", "cond")
    assert result["n_components"] == 1
    assert result["largest_comp_sources"] == 3
    assert result["largest_comp_obs_pct"] == 100.0
    assert result["isolated_sources"] == 0
    assert result["min_bridging_edges"] == 0
    assert result["obs_on_shared_cond_pct"] == 100.0


def test_bipartite_disconnected_graph_and_empty_keys() -> None:
    rows: list[dict[str, Any]] = [
        {"source": "S1", "cond": "C1"},
        {"source": "S2", "cond": "C1"},
        {"source": "S2", "cond": "C2"},
        {"source": "S3", "cond": "C3"},
        {"source": "S3", "cond": "C4"},
        {"source": " S4 ", "cond": "C5"},  # stripped to "S4"
        {"source": "", "cond": "C1"},
        {"source": "   ", "cond": "C1"},
        {"source": None, "cond": "C1"},
        {"source": "S9", "cond": float("nan")},
        {"cond": "C1"},  # missing key
    ]
    result = audit_bipartite_connectivity(rows, "source", "cond")
    assert result["n_obs"] == 6
    assert result["n_skipped"] == 5
    assert result["n_sources"] == 4
    assert result["n_conditions"] == 5
    assert result["n_components"] == 3
    assert result["largest_comp_sources"] == 2
    assert result["largest_comp_obs_pct"] == pytest.approx(50.0)
    assert result["isolated_sources"] == 2
    assert result["isolated_source_ids"] == ["S3", "S4"]
    assert result["min_bridging_edges"] == 2
    # Only C1 is measured by two sources; it carries 2 of the 6 observations.
    assert result["obs_on_shared_cond_pct"] == pytest.approx(100.0 * 2 / 6)


def test_bipartite_source_and_condition_namespaces_are_separate() -> None:
    rows = [{"s": "A", "c": "X"}, {"s": "X", "c": "Y"}]
    result = audit_bipartite_connectivity(rows, "s", "c")
    assert result["n_components"] == 2  # source "X" is not condition "X"
    assert result["isolated_source_ids"] == ["A", "X"]


@pytest.mark.parametrize("seed", range(5))
def test_bipartite_matches_bfs_on_random_graphs(seed: int) -> None:
    rng = random.Random(seed)
    edges = [(f"S{rng.randrange(25)}", f"C{rng.randrange(40)}") for _ in range(35)]
    result = audit_bipartite_connectivity([{"s": s, "c": c} for s, c in edges], "s", "c")
    components = bfs_source_components(edges)
    assert result["n_components"] == len(components)
    assert result["largest_comp_sources"] == max(len(comp) for comp in components)
    assert result["isolated_source_ids"] == sorted(next(iter(c)) for c in components if len(c) == 1)
    assert result["min_bridging_edges"] == len(components) - 1


# --------------------------------------------------------------------------- #
# 2. audit_cross_source_duplicates
# --------------------------------------------------------------------------- #
DUP_ROWS: list[dict[str, Any]] = [
    # A: six items
    *({"src": "A", "item": f"i{n}", "y": float(n)} for n in range(1, 7)),
    # B: I1..I5 with values equal after rounding to 3 dp, I6 with a different value
    {"src": "B", "item": " I1 ", "y": "1.0001"},
    {"src": "B", "item": "I2", "y": 2.0004},
    {"src": "B", "item": "i3", "y": 3},
    {"src": "B", "item": "I4", "y": "4.0"},
    {"src": "B", "item": "I5", "y": 5.0},
    {"src": "B", "item": "I6", "y": 9.9},
    {"src": "B", "item": "I6", "y": 9.9},  # repeat inside one source counts once
    # C: I1 with a matching value, I2 with a different one
    {"src": "C", "item": "i1", "y": 1.0},
    {"src": "C", "item": "I2", "y": 7.0},
    # D: I3 with non-numeric / non-finite values only
    {"src": "D", "item": "I3", "y": "nan"},
    {"src": "D", "item": "I3", "y": "inf"},
    {"src": "D", "item": "I3", "y": "n/a"},
    # E: nothing shared; F has an empty item and is ignored
    {"src": "E", "item": "Z9", "y": 1.0},
    {"src": "F", "item": "  ", "y": 1.0},
    {"src": "", "item": "I1", "y": 1.0},
]


def test_duplicates_empty_input() -> None:
    assert audit_cross_source_duplicates([], "src", "item", "y") == []
    assert audit_cross_source_duplicates([{"src": "A", "item": "X"}], "src", "item") == []


def test_duplicates_flags_and_sort_order() -> None:
    report = audit_cross_source_duplicates(DUP_ROWS, "src", "item", "y")
    summary = [
        (r["source_a"], r["source_b"], r["shared_items"], r["shared_item_and_value"], r["flag"])
        for r in report
    ]
    assert summary == [
        ("A", "B", 6, 5, "high_risk_family_duplicate"),
        ("A", "C", 2, 1, "shared_item_and_value"),
        ("B", "C", 2, 1, "shared_item_and_value"),
        ("A", "D", 1, 0, "shared_item"),
        ("B", "D", 1, 0, "shared_item"),
    ]
    first = report[0]
    assert (first["n_items_a"], first["n_items_b"]) == (6, 6)
    assert first["overlap_pct_of_smaller"] == 100.0
    assert report[1]["overlap_pct_of_smaller"] == 100.0  # C has 2 items, both shared


def test_duplicates_without_value_column() -> None:
    report = audit_cross_source_duplicates(DUP_ROWS, "src", "item")
    assert {r["flag"] for r in report} == {"shared_item"}
    assert all(r["shared_item_and_value"] == 0 for r in report)
    assert [(r["source_a"], r["source_b"], r["shared_items"]) for r in report] == [
        ("A", "B", 6),
        ("A", "C", 2),
        ("B", "C", 2),
        ("A", "D", 1),
        ("B", "D", 1),
    ]


def test_duplicates_value_rounding_is_three_decimals() -> None:
    rows = [
        {"s": "P", "i": "x", "v": 1.2344},
        {"s": "Q", "i": "x", "v": 1.2341},  # both round to 1.234
        {"s": "P", "i": "y", "v": 1.2344},
        {"s": "Q", "i": "y", "v": 1.2364},  # 1.234 vs 1.236
    ]
    (pair,) = audit_cross_source_duplicates(rows, "s", "i", "v")
    assert pair["shared_items"] == 2
    assert pair["shared_item_and_value"] == 1


def brute_row_pairs(rows: Sequence[dict[str, Any]], key: Any) -> tuple[int, int]:
    """(cross-source row pairs with equal keys, distinct rows in any such pair)."""
    n_pairs = 0
    affected: set[int] = set()
    for i in range(len(rows)):
        for j in range(i + 1, len(rows)):
            ki, kj = key(rows[i]), key(rows[j])
            if ki is not None and ki == kj and rows[i]["s"] != rows[j]["s"]:
                n_pairs += 1
                affected.update((i, j))
    return n_pairs, len(affected)


STRAT_ROWS: list[dict[str, Any]] = [
    # item X: source P x3 (two conditions), Q x3, R x1
    {"s": "P", "i": "x", "c": "c1", "v": 1.0},
    {"s": "P", "i": "x", "c": "c1", "v": 1.0004},
    {"s": "P", "i": "x", "c": "c2", "v": 2.0},
    {"s": "Q", "i": "X ", "c": "c1", "v": 1.0001},
    {"s": "Q", "i": "x", "c": "c1", "v": 5.0},
    {"s": "Q", "i": "x", "c": "c2", "v": 2.0},
    {"s": "R", "i": "x", "c": "c3", "v": 1.0},
    # item Y: only source P (twice): never a cross-source duplicate
    {"s": "P", "i": "y", "c": "c1", "v": 3.0},
    {"s": "P", "i": "y", "c": "c1", "v": 3.0},
    # item Z: P and Q, value missing on Q
    {"s": "P", "i": "z", "c": "c1", "v": 4.0},
    {"s": "Q", "i": "z", "c": "c1", "v": "nan"},
    # skipped rows
    {"s": "", "i": "x", "c": "c1", "v": 1.0},
    {"s": "Q", "i": "x", "c": " ", "v": 1.0},
]


def test_duplicate_summary_separates_items_units_measurements_pairs_and_rows() -> None:
    out = summarize_cross_source_duplicates(STRAT_ROWS, "s", "i", "v", "c")
    assert out["n_rows"] == 13
    item, unit, meas = (out["levels"][k] for k in ("item", "analytical_unit", "measurement"))
    # items: X (P3,Q4 incl. blank-condition row,R1) and Z (P1,Q1)
    assert item["n_shared_keys"] == 2
    assert item["n_affected_source_pairs"] == 3  # P-Q, P-R, Q-R
    assert item["n_cross_source_row_pairs"] == 3 * 4 + 3 * 1 + 4 * 1 + 1 * 1
    assert item["n_affected_rows"] == 3 + 4 + 1 + 2
    assert item["n_rows_skipped"] == 1
    # units: (X,c1) P2 Q2, (X,c2) P1 Q1, (Z,c1) P1 Q1; (X,c3) only R
    assert unit["n_shared_keys"] == 3
    assert unit["n_affected_source_pairs"] == 1
    assert unit["n_cross_source_row_pairs"] == 4 + 1 + 1
    assert unit["n_affected_rows"] == 4 + 2 + 2
    assert unit["n_rows_skipped"] == 2
    # measurements (rounded to 3 dp): (X,c1,1.0) P2 Q1, (X,c2,2.0) P1 Q1
    assert meas["n_shared_keys"] == 2
    assert meas["n_cross_source_row_pairs"] == 2 + 1
    assert meas["n_affected_rows"] == 3 + 2
    assert meas["n_rows_skipped"] == 3  # blank source, blank condition, nan value
    assert set(out["definitions"]) >= {"n_cross_source_row_pairs", "n_affected_rows"}


def test_duplicate_summary_distinguishes_one_item_from_nine_row_pairs() -> None:
    rows = [{"s": s, "i": "AAA"} for s in ("A", "A", "A", "B", "B", "B")]
    level = summarize_cross_source_duplicates(rows, "s", "i")["levels"]["item"]
    assert (
        level["n_shared_keys"],
        level["n_affected_source_pairs"],
        level["n_cross_source_row_pairs"],
        level["n_affected_rows"],
    ) == (1, 1, 9, 6)
    assert set(summarize_cross_source_duplicates(rows, "s", "i")["levels"]) == {"item"}


@pytest.mark.parametrize("seed", range(5))
def test_duplicate_summary_matches_brute_force_row_pairs(seed: int) -> None:
    rng = random.Random(seed)
    rows: list[dict[str, Any]] = [
        {
            "s": rng.choice("PQRS"),
            "i": rng.choice(["a", "b", "c", "d"]),
            "c": rng.choice(["u", "v"]),
            "v": rng.choice([0.0, 0.0004, 1.0]),
        }
        for _ in range(60)
    ]
    out = summarize_cross_source_duplicates(rows, "s", "i", "v", "c")["levels"]
    keys = {
        "item": lambda r: r["i"].upper(),
        "analytical_unit": lambda r: (r["i"].upper(), r["c"]),
        "measurement": lambda r: ((r["i"].upper(), r["c"]), round(r["v"], 3)),
    }
    for level, key in keys.items():
        assert (
            out[level]["n_cross_source_row_pairs"],
            out[level]["n_affected_rows"],
        ) == brute_row_pairs(rows, key)
    sources_of: dict[str, set[str]] = defaultdict(set)
    for r in rows:
        sources_of[r["i"].upper()].add(r["s"])
    assert out["item"]["n_shared_keys"] == sum(len(v) > 1 for v in sources_of.values())
    pairs = audit_cross_source_duplicates(rows, "s", "i")
    assert out["item"]["n_affected_source_pairs"] == len(pairs)


# --------------------------------------------------------------------------- #
# 3. cluster_shared_kgrams
# --------------------------------------------------------------------------- #
def test_kgram_empty_input() -> None:
    assert cluster_shared_kgrams([]) == {}


def test_kgram_labels_are_local_to_one_fit() -> None:
    run_a = ["AAAAA", "CCCCC"]
    run_b = ["CCCCC", "GGGGG"]
    labels_a = cluster_shared_kgrams(run_a, k=3)
    labels_b = cluster_shared_kgrams(run_b, k=3)
    # Same label string, unrelated clusters; same item, different labels.
    assert labels_a["AAAAA"] == labels_b["CCCCC"] == "KG3_00001"
    assert labels_a["CCCCC"] != labels_b["CCCCC"]
    fit_a, fit_b = kgram_fit_id(run_a, k=3), kgram_fit_id(run_b, k=3)
    assert fit_a != fit_b
    assert fit_a == kgram_fit_id(["CCCCC", "AAAAA", "AAAAA"], k=3)  # set, not order
    assert fit_a != kgram_fit_id(run_a, k=4)
    assert require_same_kgram_fit([fit_a, fit_a]) == fit_a
    with pytest.raises(ValueError, match="different fits"):
        require_same_kgram_fit([fit_a, fit_b])
    with pytest.raises(ValueError, match="no k-gram fit ids"):
        require_same_kgram_fit([])
    spaced_a = cluster_shared_kgrams(run_a, k=3, namespace=fit_a)
    spaced_b = cluster_shared_kgrams(run_b, k=3, namespace=fit_b)
    assert spaced_a["AAAAA"] == f"{fit_a}/KG3_00001"
    assert not set(spaced_a.values()) & set(spaced_b.values())
    with pytest.raises(ValueError, match="namespace"):
        cluster_shared_kgrams(run_a, k=3, namespace=" ")


def test_kgram_short_strings_are_singletons() -> None:
    items = ["ACGU", "", "ACGUACGU", "ACGU"]
    mapping = cluster_shared_kgrams(items, k=15)
    assert mapping == {"": "KG15_00001", "ACGU": "KG15_00002", "ACGUACGU": "KG15_00003"}


def test_kgram_one_step_shifted_tiling_chain_is_one_cluster() -> None:
    # Tiles of length k+1 shifted by one share exactly k characters with their
    # neighbour, and fewer than k with anything further away.
    chain = [ALPHABET[i : i + 16] for i in range(10)]
    grams = [{tile[j : j + 15] for j in range(2)} for tile in chain]
    assert all(grams[i] & grams[i + 1] for i in range(9))  # neighbours linked...
    assert not any(grams[i] & grams[i + 2] for i in range(8))  # ...but not skip-one pairs
    mapping = cluster_shared_kgrams(chain, k=15)
    assert set(mapping.values()) == {"KG15_00001"}


def test_kgram_two_step_shift_breaks_the_chain() -> None:
    tiles = [ALPHABET[i : i + 16] for i in range(0, 20, 2)]  # neighbours share k-1 chars
    mapping = cluster_shared_kgrams(tiles, k=15)
    assert len(set(mapping.values())) == len(tiles)


def test_kgram_labels_follow_canonical_root_and_ignore_input_order() -> None:
    lower_chain = [ALPHABET[i : i + 16] for i in range(40, 45)]  # starts with 'o' (lowercase)
    upper_chain = [ALPHABET[i : i + 16] for i in range(0, 5)]  # starts with 'A'
    items = lower_chain + upper_chain + ["SHORT"]
    mapping = cluster_shared_kgrams(items, k=15)
    assert {mapping[s] for s in upper_chain} == {"KG15_00001"}  # root "ABCD..." sorts first
    assert mapping["SHORT"] == "KG15_00002"
    assert {mapping[s] for s in lower_chain} == {"KG15_00003"}
    assert list(mapping) == sorted(mapping)

    shuffled = items[:]
    random.Random(3).shuffle(shuffled)
    assert cluster_shared_kgrams(shuffled + items, k=15) == mapping


@pytest.mark.parametrize("seed", range(5))
def test_kgram_matches_brute_force(seed: int) -> None:
    rng = random.Random(seed)
    items = ["".join(rng.choice("AB") for _ in range(rng.randrange(0, 7))) for _ in range(30)]
    mapping = cluster_shared_kgrams(items, k=4)
    assert partition_of(mapping) == brute_kgram_partition(items, k=4)
    assert all(label.startswith("KG4_") for label in mapping.values())


def test_kgram_rejects_bad_arguments() -> None:
    with pytest.raises(ValueError):
        cluster_shared_kgrams(["ABC"], k=0)
    with pytest.raises(TypeError):
        cluster_shared_kgrams(["ABC", 5], k=2)  # type: ignore[list-item]


# --------------------------------------------------------------------------- #
# 4. audit_circular_roster
# --------------------------------------------------------------------------- #
def test_roster_wrap_around_boundary() -> None:
    result = audit_circular_roster([1], [3180], domain_len=3182)
    assert result["min_circ_dist"] == 3  # min(3179, 3182 - 3179)
    assert result["item_overlap_pct"] == 100.0
    assert result["context_overlap_pct"] == 100.0
    assert audit_circular_roster([3180], [1], domain_len=3182)["min_circ_dist"] == 3


def test_roster_thresholds_are_strict() -> None:
    result = audit_circular_roster(
        [0], [18, 19, 60, 61], domain_len=3182, item_len=19, context_len=61
    )
    assert result["min_circ_dist"] == 18
    assert result["n_item_overlap"] == 1  # only 18 < 19
    assert result["item_overlap_pct"] == 25.0
    assert result["n_context_overlap"] == 3  # 18, 19 and 60 < 61
    assert result["context_overlap_pct"] == 75.0


def test_roster_empty_inputs_and_validation() -> None:
    for train, holdout in (([], [5]), ([5], []), ([], [])):
        result = audit_circular_roster(train, holdout)
        assert result["min_circ_dist"] is None
        assert result["item_overlap_pct"] == 0.0
        assert result["context_overlap_pct"] == 0.0
    with pytest.raises(ValueError):
        audit_circular_roster([1], [2], domain_len=0)


def test_roster_matches_brute_force_including_out_of_range_positions() -> None:
    rng = random.Random(11)
    length = 500
    train = [rng.randrange(-length, 2 * length) for _ in range(40)]
    holdout = [rng.randrange(-length, 2 * length) for _ in range(60)]

    def circ(a: int, b: int) -> int:
        d = abs(a - b) % length
        return min(d, length - d)

    nearest = [min(circ(h, t) for t in train) for h in holdout]
    result = audit_circular_roster(train, holdout, domain_len=length, item_len=7, context_len=21)
    assert result["min_circ_dist"] == min(nearest)
    assert result["n_item_overlap"] == sum(d < 7 for d in nearest)
    assert result["n_context_overlap"] == sum(d < 21 for d in nearest)
    assert result["n_train"] == 40 and result["n_holdout"] == 60


# --------------------------------------------------------------------------- #
# 5. audit_data_contract
# --------------------------------------------------------------------------- #
def test_contract_nan_inf_and_non_numeric_strings() -> None:
    cells: list[Any] = [
        "10",
        " 20.5 ",
        "NaN",
        "inf",
        "-Infinity",
        float("nan"),
        "abc",
        True,
        "",
        None,
        "150",
        "-5",
        50,
    ]
    rows: list[dict[str, Any]] = [{"y": v} for v in cells] + [{}]
    result = audit_data_contract(rows, "y", lo=0.0, hi=100.0)
    assert result["n_rows"] == 14
    assert result["n_missing"] == 3  # "", None, absent key
    assert result["n_non_finite"] == 4  # "NaN", "inf", "-Infinity", float nan
    assert result["n_non_numeric"] == 2  # "abc", True
    assert result["n_numeric"] == 5
    assert result["n_out_of_bounds"] == 2
    assert (result["n_below_lo"], result["n_above_hi"]) == (1, 1)
    assert result["in_bounds_pct"] == pytest.approx(60.0)
    assert result["raw_mean"] == pytest.approx(45.1)
    assert result["raw_median"] == 20.5
    assert (result["raw_min"], result["raw_max"]) == (-5.0, 150.0)
    assert result["clean_mean"] == pytest.approx((10 + 20.5 + 50) / 3)
    assert result["clean_median"] == 20.5
    json.dumps(result, allow_nan=False)  # strict JSON, no NaN leaks


def test_contract_empty_input_and_bounds_inclusive() -> None:
    empty = audit_data_contract([], "y")
    assert empty["n_numeric"] == 0
    assert empty["in_bounds_pct"] is None
    for key in ("raw_mean", "raw_median", "raw_min", "raw_max", "clean_mean", "clean_median"):
        assert empty[key] is None

    edges = audit_data_contract([{"y": 0}, {"y": 100}, {"y": 100.0001}], "y")
    assert edges["n_out_of_bounds"] == 1
    assert edges["clean_median"] == 50.0

    one_sided = audit_data_contract([{"y": -1e9}, {"y": 3}], "y", lo=-math.inf, hi=5)
    assert one_sided["n_out_of_bounds"] == 0


def test_contract_extreme_values_do_not_overflow() -> None:
    result = audit_data_contract([{"y": 1e308}, {"y": 1e308}], "y", lo=-math.inf, hi=math.inf)
    assert result["raw_mean"] == 1e308
    assert result["raw_median"] == 1e308
    with pytest.raises(ValueError):
        audit_data_contract([], "y", lo=5, hi=1)


# --------------------------------------------------------------------------- #
# 6. two_level_bootstrap_ci
# --------------------------------------------------------------------------- #
CLUSTERS = [f"g{i % 12}" for i in range(96)]


def test_bootstrap_single_seed_vs_single_seed_resamples_clusters_only() -> None:
    rng = random.Random(1)
    base = noisy_errors(96, 1, 0.0, rng, CLUSTERS)
    cur = noisy_errors(96, 1, -0.2, rng, CLUSTERS)
    result = two_level_bootstrap_ci(base, cur, CLUSTERS, B=400, seed=5)
    assert result["mode"] == "clusters_only"
    assert (result["n_seeds"], result["n_clusters"], result["n_obs"]) == (1, 12, 96)
    assert result["delta"] == pytest.approx(statistics.fmean(cur[0]) - statistics.fmean(base[0]))
    assert result["ci_lo"] <= result["ci_hi"]
    assert result == two_level_bootstrap_ci(base, cur, CLUSTERS, B=400, seed=5)  # reproducible


def test_bootstrap_deterministic_baseline_broadcast_vs_multi_seed() -> None:
    base = [[2.0] * 96]
    shifts = [0.9, 1.0, 1.1]
    cur = [[2.0 - s] * 96 for s in shifts]
    result = two_level_bootstrap_ci(base, cur, CLUSTERS, B=500, seed=9)
    assert result["mode"] == "broadcast_base"
    assert (result["n_seeds"], result["n_seeds_base"], result["n_seeds_cur"]) == (3, 1, 3)
    assert result["delta"] == pytest.approx(-1.0)
    # Only cur's seeds vary, so every replicate is minus a mean of drawn shifts.
    assert -1.1 - 1e-9 <= result["ci_lo"] <= result["ci_hi"] <= -0.9 + 1e-9
    assert result["excludes_zero"] is True


def test_bootstrap_paired_identical_models_give_zero() -> None:
    rng = random.Random(2)
    errors = noisy_errors(96, 4, 0.0, rng, CLUSTERS)
    result = two_level_bootstrap_ci(errors, [e[:] for e in errors], CLUSTERS, B=200)
    assert result["mode"] == "paired_seeds"
    assert result["delta"] == 0.0
    assert result["ci_lo"] == result["ci_hi"] == 0.0
    assert result["excludes_zero"] is False


@pytest.mark.parametrize("clusters", [["g"] * 6, ["a", "a", "a", "b", "b", "b"]])
def test_bootstrap_reordered_identical_errors_give_exact_zero(clusters: list[str]) -> None:
    # Naive accumulation gives delta = -5.55e-17 and a CI excluding zero.
    base = [[0.1, 0.2, 0.3] * 2]
    cur = [[0.3, 0.2, 0.1] * 2]
    result = two_level_bootstrap_ci(base, cur, clusters, B=200, seed=3)
    assert result["delta"] == 0.0
    assert result["ci_lo"] == result["ci_hi"] == 0.0
    assert result["excludes_zero"] is False


def test_bootstrap_multi_seed_permuted_within_cluster_gives_exact_zero() -> None:
    rng = random.Random(11)
    base = [[rng.random() for _ in range(96)] for _ in range(3)]
    order = sorted(range(96), key=lambda i: (CLUSTERS[i], rng.random()))
    # Reorder within each cluster only, so every (seed, cluster) multiset is unchanged.
    by_cluster: dict[str, list[int]] = defaultdict(list)
    for i in order:
        by_cluster[CLUSTERS[i]].append(i)
    cur = [[0.0] * 96 for _ in base]
    for members in by_cluster.values():
        shuffled = members[:]
        rng.shuffle(shuffled)
        for s, b in enumerate(base):
            for dst, src in zip(members, shuffled, strict=True):
                cur[s][dst] = b[src]
    for paired in (True, False):
        result = two_level_bootstrap_ci(base, cur, CLUSTERS, paired=paired, B=200)
        assert result["delta"] == 0.0
        assert result["excludes_zero"] is False
    paired_result = two_level_bootstrap_ci(base, cur, CLUSTERS, paired=True, B=200)
    assert paired_result["ci_lo"] == paired_result["ci_hi"] == 0.0


def test_bootstrap_constant_improvement_is_exact() -> None:
    rng = random.Random(4)
    base = noisy_errors(96, 3, 1.5, rng, CLUSTERS)
    cur = [[e - 1.0 for e in seed_errors] for seed_errors in base]
    result = two_level_bootstrap_ci(base, cur, CLUSTERS, B=300)
    assert result["delta"] == pytest.approx(-1.0)
    assert result["ci_lo"] == pytest.approx(-1.0)
    assert result["ci_hi"] == pytest.approx(-1.0)
    assert result["excludes_zero"] is True


@pytest.mark.parametrize(
    ("n_base", "n_cur", "paired"),
    [(1, 1, True), (1, 4, True), (4, 1, False), (3, 3, True), (3, 3, False), (2, 5, False)],
)
def test_bootstrap_matches_per_observation_reference(n_base: int, n_cur: int, paired: bool) -> None:
    rng = random.Random(100 + n_base * 10 + n_cur)
    clusters = [f"c{rng.randrange(9)}" for _ in range(70)]
    base = noisy_errors(70, n_base, 0.1, rng, clusters)
    cur = noisy_errors(70, n_cur, 0.0, rng, clusters)
    result = two_level_bootstrap_ci(base, cur, clusters, paired=paired, B=150, seed=21)
    ref_lo, ref_hi = naive_two_level(base, cur, clusters, paired, B=150, seed=21)
    assert result["ci_lo"] == pytest.approx(ref_lo, rel=1e-9, abs=1e-12)
    assert result["ci_hi"] == pytest.approx(ref_hi, rel=1e-9, abs=1e-12)
    expected_delta = statistics.fmean(map(statistics.fmean, cur)) - statistics.fmean(
        map(statistics.fmean, base)
    )
    assert result["delta"] == pytest.approx(expected_delta)


def test_bootstrap_invariant_to_row_order() -> None:
    rng = random.Random(6)
    base = noisy_errors(96, 3, 0.0, rng, CLUSTERS)
    cur = noisy_errors(96, 3, -0.1, rng, CLUSTERS)
    order = list(range(96))
    random.Random(7).shuffle(order)
    shuffled = two_level_bootstrap_ci(
        [[b[i] for i in order] for b in base],
        [[c[i] for i in order] for c in cur],
        [CLUSTERS[i] for i in order],
        B=300,
    )
    original = two_level_bootstrap_ci(base, cur, CLUSTERS, B=300)
    for key in ("delta", "ci_lo", "ci_hi"):
        assert shuffled[key] == pytest.approx(original[key], rel=1e-12, abs=1e-12)


def test_bootstrap_validation_errors() -> None:
    ok = [[1.0, 2.0]]
    with pytest.raises(ValueError, match="empty"):
        two_level_bootstrap_ci([[]], [[]], [])
    with pytest.raises(ValueError):
        two_level_bootstrap_ci([], ok, ["a", "b"])
    with pytest.raises(ValueError, match="values but cluster_ids"):
        two_level_bootstrap_ci([[1.0]], ok, ["a", "b"])
    with pytest.raises(ValueError, match="non-finite"):
        two_level_bootstrap_ci([[1.0, math.nan]], ok, ["a", "b"])
    with pytest.raises(ValueError, match="B must be"):
        two_level_bootstrap_ci(ok, ok, ["a", "b"], B=0)
    with pytest.raises(ValueError, match="paired=True"):
        two_level_bootstrap_ci([[1.0, 2.0]] * 2, [[1.0, 2.0]] * 3, ["a", "b"], paired=True)
    unpaired = two_level_bootstrap_ci(
        [[1.0, 2.0]] * 2, [[1.0, 2.0]] * 3, ["a", "b"], paired=False, B=50
    )
    assert unpaired["mode"] == "independent_seeds"
    assert unpaired["n_seeds"] == 3


# --------------------------------------------------------------------------- #
# CLI smoke tests
# --------------------------------------------------------------------------- #
@pytest.fixture()
def dataset(tmp_path: Path) -> Path:
    rows = [
        ["labA", "assay1", "ACGUACGUACGUACGUAC", "12.5"],
        ["labB", "assay1", " acguacguacguacguac ", "12.5001"],
        ["labB", "assay2", "UUUUGGGGCCCCAAAAUU", "150"],
        ["labC", "assay3", "GGGGGGGGGGGGGGGGGG", "nan"],
        ["labC", "assay3", "", "abc"],
    ]
    return write_table(tmp_path / "data.csv", ["lab", "assay", "seq", "y"], rows)


def test_cli_bipartite(dataset: Path, capsys: pytest.CaptureFixture[str]) -> None:
    code, out, _ = run_cli(
        capsys, "bipartite", str(dataset), "--source-col", "lab", "--cond-col", "assay"
    )
    assert code == 0
    assert out["n_components"] == 2
    assert out["isolated_source_ids"] == ["labC"]


def test_cli_duplicates(dataset: Path, capsys: pytest.CaptureFixture[str]) -> None:
    code, out, _ = run_cli(
        capsys,
        "duplicates",
        str(dataset),
        "--source-col",
        "lab",
        "--item-col",
        "seq",
        "--val-col",
        "y",
    )
    assert code == 0
    assert out["n_overlapping_pairs"] == 1
    assert out["flag_counts"] == {
        "high_risk_family_duplicate": 0,
        "shared_item_and_value": 1,
        "shared_item": 0,
    }
    assert out["pairs"][0]["source_a"] == "labA"
    levels = out["stratified"]["levels"]
    assert set(levels) == {"item", "measurement"}
    assert levels["item"]["n_cross_source_row_pairs"] == 1
    assert levels["measurement"]["n_affected_rows"] == 2


def test_cli_duplicates_with_condition_level(
    dataset: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code, out, _ = run_cli(
        capsys,
        "duplicates",
        str(dataset),
        "--source-col",
        "lab",
        "--item-col",
        "seq",
        "--cond-col",
        "assay",
    )
    assert code == 0
    unit = out["stratified"]["levels"]["analytical_unit"]
    assert (unit["n_shared_keys"], unit["n_cross_source_row_pairs"]) == (1, 1)


def test_duplicate_normalized_headers_are_rejected_before_parsing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    for header in ("y,y\n1,2\n", "y, y\n1,2\n", "\ufeffy,y \n1,2\n", "a,b,a\n1,2,3\n"):
        with pytest.raises(InputError, match="duplicate column name"):
            _parse_table(io.StringIO(header), "t.csv", [], ",")
    assert issubclass(InputError, ValueError)
    path = tmp_path / "dup.csv"
    path.write_text("lab, lab\nA,B\n", encoding="utf-8")
    code, _, err = run_cli(capsys, "contract", str(path), "--val-col", "lab")
    assert code == 2 and "duplicate column name(s) 'lab'" in err


def test_cli_kgram_cluster(dataset: Path, capsys: pytest.CaptureFixture[str]) -> None:
    code, out, _ = run_cli(capsys, "kgram-cluster", str(dataset), "--item-col", "seq", "-k", "15")
    assert code == 0
    assert out["n_items"] == 3  # the two ACGU rows normalise to one item; blank skipped
    assert out["n_clusters"] == 3
    assert out["mapping"]["ACGUACGUACGUACGUAC"] == "KG15_00001"
    assert out["fit_id"] == kgram_fit_id(out["mapping"], k=15)
    assert "local to this fit" in out["label_scope"]
    code, spaced, _ = run_cli(
        capsys, "kgram-cluster", str(dataset), "--item-col", "seq", "-k", "15", "--namespaced"
    )
    assert code == 0
    assert spaced["mapping"]["ACGUACGUACGUACGUAC"] == f"{out['fit_id']}/KG15_00001"


def test_cli_contract_with_output_file(
    dataset: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    target = tmp_path / "report.json"
    code = main(
        ["contract", str(dataset), "--val-col", "y", "--lo", "0", "--hi", "100", "-o", str(target)]
    )
    assert code == 0
    assert capsys.readouterr().out == ""
    out = json.loads(target.read_text(encoding="utf-8"))
    assert (
        out["n_numeric"],
        out["n_out_of_bounds"],
        out["n_non_finite"],
        out["n_non_numeric"],
    ) == (3, 1, 1, 1)


def test_cli_tsv_header_only_and_compact_output(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = write_table(tmp_path / "empty.tsv", ["y"], [], delimiter="\t")
    code = main(["contract", str(path), "--val-col", "y", "--indent", "0"])
    text = capsys.readouterr().out
    assert code == 0
    assert text.count("\n") == 1  # one line
    assert json.loads(text)["raw_mean"] is None


def test_cli_reports_input_errors(
    dataset: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code, _, err = run_cli(capsys, "contract", str(dataset), "--val-col", "nope")
    assert code == 2 and "missing column(s) 'nope'" in err
    code, _, err = run_cli(capsys, "contract", str(tmp_path / "absent.csv"), "--val-col", "y")
    assert code == 2 and "no such file" in err
    code, _, err = run_cli(
        capsys, "contract", str(dataset), "--val-col", "y", "--lo", "5", "--hi", "1"
    )
    assert code == 2 and "lo <= hi" in err
    with pytest.raises(SystemExit) as exc_info:
        main(["kgram-cluster", str(dataset), "--item-col", "seq", "-k", "0"])
    assert exc_info.value.code == 2


def test_cli_module_entrypoint_and_stdin(dataset: Path) -> None:
    env = {**os.environ, "PYTHONPATH": str(ROOT) + os.pathsep + os.environ.get("PYTHONPATH", "")}
    version = subprocess.run(
        [sys.executable, "-m", "tabular_audit", "--version"],
        capture_output=True,
        text=True,
        env=env,
        check=True,
    )
    assert version.stdout.strip() == f"tabular-audit {tabular_audit.__version__}"
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "tabular_audit",
            "bipartite",
            "-",
            "--source-col",
            "lab",
            "--cond-col",
            "assay",
        ],
        input=dataset.read_text(encoding="utf-8"),
        capture_output=True,
        text=True,
        env=env,
        check=True,
    )
    assert json.loads(proc.stdout)["n_sources"] == 3
