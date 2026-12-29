"""Audit the public Arm C numerical extract, split manifest, and optional OOF archive.

Default checks verify the 135 aggregate seed-level MAEs, Table 1, Table S21,
and Figure 2A/B directly against manuscript/main.tex.
- `--verify-splits` audits the outer 5-fold roster, zero cross-fold families,
  and exact dual-strand 15-mer minimum purge (P_min = 34,685 / 124,556) from
  `arm_c_splits_manifest.csv.gz` and checks the desensitized raw-input manifest.
- `--oof FILE` (or env `ARM_C_OOF_PATH`) replays all 1,401,255 row-level
  predictions from the companion Zenodo Dataset archive.

Scope note: outer test assignments and P_min are directly recorded from the
225 executed fold exports; inner train/validation memberships were not saved
row-by-row and must be labeled 'reconstructed' if regenerated from code.
"""

import argparse
import csv
import gzip
import hashlib
import json
import math
import os
from collections import defaultdict
from itertools import combinations, groupby
from pathlib import Path
from statistics import mean, stdev

SUMMARY = Path(__file__).with_name("arm_c_summary.json")
SPLITS_MANIFEST = Path(__file__).with_name("arm_c_splits_manifest.csv.gz")
RAW_MANIFEST = Path(__file__).with_name("arm_c_raw_input_sha256.json")
SUMMARY_HASH = "612c8dd50d8681da16eb615a65155f40da145db7861424c80d3446bbb641a113"
SPLITS_HASH = "525cfce875ffd6fa763ec9bc6606cbe1898f92944e73baafd7e40f7fba31021a"
WEIGHTS = ("equal_family", "equal_row", "equal_cluster")
T8 = 2.7515236  # 0.9875 quantile, two-sided 97.5% marginal intervals


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as raw:
        for chunk in iter(lambda: raw.read(1048576), b""):
            digest.update(chunk)
    return digest.hexdigest()


def close(actual, expected, label, tolerance=0.00015):
    # Two four-decimal means and their separately rounded difference can
    # contribute up to three half-units of rounding error.
    require(abs(actual - expected) <= tolerance + 1e-12,
            f"{label}: {actual:g} differs from {expected:g} by more than {tolerance}")


def load_summary():
    data = json.loads(SUMMARY.read_text(encoding="utf-8"))
    digest = hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()
    require(digest == SUMMARY_HASH, "Arm C numerical extract has changed")
    return data


def summarize(models):
    """Count strict reversals once per pair and locate changes in the top sets."""
    orders = {}
    for w in WEIGHTS:
        scores = {m: v[w] for m, v in models.items()}
        require(len(set(scores.values())) == len(models), f"Tied endpoint under {w}")
        orders[w] = sorted(models, key=scores.get)

    reversing, knots = [], {0.0, 1.0}
    for a, b in combinations(sorted(models), 2):
        delta = [models[a][w] - models[b][w] for w in WEIGHTS]
        if min(delta) < 0 < max(delta):
            reversing.append(f"{a}-{b}")
        family, _, cluster = delta
        if family * cluster < 0:
            knots.add(family / (family - cluster))

    # Pairwise order is constant on each open interval between crossings.
    # Comparing sets avoids calling a swap inside a shortlist a new shortlist.
    knots = sorted(knots)
    path = []
    for left, right in zip(knots, knots[1:]):
        t = (left + right) / 2
        path.append(sorted(models, key=lambda m: (1 - t) * models[m]["equal_family"]
                           + t * models[m]["equal_cluster"]))

    def changes(k):
        return [x for x, a, b in zip(knots[1:-1], path, path[1:])
                if set(a[:k]) != set(b[:k])]

    return dict(orders=orders, reversal_count=len(reversing), reversing_pairs=reversing,
                shortlist_crossings=changes(2), winner_crossings=changes(1))


def decision(lo, hi):
    if hi < -0.50:
        return "MATERIAL_SUPERIORITY"
    if lo > 0.50:
        return "MATERIAL_INFERIORITY"
    if lo >= -0.50 and hi <= 0.50:
        return "PRACTICAL_EQUIVALENCE"
    return "INCONCLUSIVE"


def check_intervals(deltas, reported, label, tolerance=0.00015):
    require(len(deltas) == 9, f"{label}: expected nine paired seed differences")
    mu, sd = mean(deltas), stdev(deltas)
    half = T8 * sd / math.sqrt(len(deltas))
    for key, value in (("mean_delta_pp", mu), ("lo", mu - half), ("hi", mu + half),
                       ("sd_pp", sd)):
        if key in reported:
            close(value, reported[key], f"{label} {key}", tolerance)


def check_summary(data):
    models = data["models"]
    # Preserve precision through the last operation. The first shortlist
    # crossing rounds differently if the four-decimal display values are used.
    aggregates = data["seed_mae"]
    for m, scores in aggregates.items():
        for w in WEIGHTS:
            require(len(scores[w]) == data["panel"]["n_seeds"], f"{m} {w}: seed count")
            value = mean(scores[w])
            close(value, data["path_means"][m][w], f"{m} {w} path mean", 1e-10)
            close(value, models[m][w], f"{m} {w} displayed mean", 0.00005)
        close(stdev(scores["equal_family"]), models[m]["equal_family_sd"], f"{m} SD", 0.00005)
    result = summarize(data["path_means"])
    expected = ["B4 M3 B3 M1 M2", "B4 B3 M3 M2 M1", "B3 M1 M2 B4 M3"]
    for w, order in zip(WEIGHTS, expected):
        require(result["orders"][w] == order.split(), f"Unexpected order under {w}")
        print(f"{w:16} {order}")
    require(result["reversal_count"] == 7, "Expected seven distinct reversing pairs")
    print("7/10 distinct reversing pairs:", ", ".join(result["reversing_pairs"]))
    for key, targets in (("shortlist_crossings", [8.2, 79.8]), ("winner_crossings", [21.2])):
        values = result[key]
        require([round(100 * t, 1) for t in values] == targets, f"Unexpected {key}")
        print(f"{key}: " + ", ".join(f"{t:.1%}" for t in values))
    for pair, specs in data["contrasts"].items():
        a, b = pair.split("_minus_")
        for w, report in specs.items():
            label = f"{pair} {w}"
            delta = report["mean_delta_pp"]
            close(models[a][w] - models[b][w], delta, label)
            lo, hi = report["lo"], report["hi"]
            require(lo < hi and decision(lo, hi) == report["decision"], label)
            close((lo + hi) / 2, delta, label, 0.0001)
        for w in WEIGHTS:
            diffs = [x - y for x, y in zip(aggregates[a][w], aggregates[b][w])]
            check_intervals(diffs, specs[w], f"{pair} {w}", 0.00005)
            if w == "equal_family":
                for delta, target in zip(diffs, specs[w]["per_seed_deltas"], strict=True):
                    close(delta, target, f"{pair} paired difference", 0.00005)
    print("25 paired means, interval midpoints and margin decisions consistent.")
    print("15 MAEs, 45 equal-family differences and 15 paired intervals recomputed "
          "from 135 seed-level MAEs (97.5% marginal t8, fixed benchmark).")
    return result


def verify_splits(data):
    """Audit outer 5-fold family isolation and exact dual-strand 15-mer P_min."""
    require(SPLITS_MANIFEST.exists(), f"Missing {SPLITS_MANIFEST}")
    require(sha256_file(SPLITS_MANIFEST) == SPLITS_HASH, "arm_c_splits_manifest.csv.gz digest mismatch")

    rows = []
    fam_folds = defaultdict(set)
    fam_counts = defaultdict(int)
    clusters = set()
    fold_sizes = defaultdict(int)
    test_clusters = defaultdict(set)

    with gzip.open(SPLITS_MANIFEST, "rt", encoding="utf-8", newline="") as handle:
        for i, row in enumerate(csv.DictReader(handle)):
            require(int(row["row_idx"]) == i, f"Row index mismatch at {i}")
            f = int(row["outer_fold"])
            require(0 <= f <= 4, f"Unexpected outer_fold {f}")
            fam = row["family_id"]
            clu = row["cluster_id"]
            rows.append((row["row_id"], fam, clu, f,
                         tuple(int(row[f"purged_in_dev_fold_{k}"]) for k in range(5))))
            fam_folds[fam].add(f)
            fam_counts[fam] += 1
            clusters.add(clu)
            fold_sizes[f] += 1
            test_clusters[f].add(clu)

    panel = data["panel"]
    require((len(rows), len(fam_counts), len(clusters)) ==
            (panel["n_rows"], panel["n_families"], panel["n_clusters"]), "Split manifest roster size mismatch")
    cross_fold_fams = sum(1 for fs in fam_folds.values() if len(fs) > 1)
    require(cross_fold_fams == 0, f"Found {cross_fold_fams} families spanning multiple outer folds")
    singletons = [fam for fam, cnt in fam_counts.items() if cnt == 1]
    require(singletons == ["FAM48_11"], f"Unexpected singletons: {singletons}")

    p_min_per_fold = []
    dev_slots = 0
    for f in range(5):
        purge_f = 0
        for _, _, clu, rf, flags in rows:
            is_dev = (rf != f)
            expected_flag = 1 if (is_dev and clu in test_clusters[f]) else 0
            require(flags[f] == expected_flag, f"Purge flag mismatch in fold {f}")
            if is_dev:
                dev_slots += 1
                purge_f += expected_flag
        p_min_per_fold.append(purge_f)

    total_p_min = sum(p_min_per_fold)
    require((total_p_min, dev_slots) == (34685, 124556),
            f"P_min mismatch: got {total_p_min}/{dev_slots}, expected 34685/124556")

    require(RAW_MANIFEST.exists(), f"Missing {RAW_MANIFEST}")
    raw_meta = json.loads(RAW_MANIFEST.read_text(encoding="utf-8"))
    require(raw_meta["n_files"] == 13 and len(raw_meta["files"]) == 13, "Raw input manifest count")
    for item in raw_meta["files"]:
        require(len(item["sha256"]) == 64 and ":" not in item["relative_path"], "Sanitized raw manifest check")

    print("\nArm C — Outer Split & Purge Certificate")
    print(f"  Splits manifest SHA-256           PASS")
    print(f"  Canonical roster                  {len(rows):,} rows | {len(fam_counts)} families | {len(clusters):,} clusters")
    print(f"  Outer 5-fold test sizes           {[fold_sizes[k] for k in range(5)]}")
    print(f"  Cross-fold families               0 (PASS)")
    print(f"  Singleton family leverage         FAM48_11 ({len(rows)/len(fam_counts):.2f}x Equal-Family vs Equal-Row)")
    print(f"  Outer-test-derived P_min          {total_p_min:,} / {dev_slots:,} dev row-fold slots (per-fold {p_min_per_fold})")
    print(f"  Raw input SHA-256 manifest        13 files recorded (desensitized)")
    print("  Scope note: outer test assignments are directly certified from executed fold exports; P_min is derived")
    print("  from those outer test rosters and matches the execution report, whereas actual inner train/val")
    print("  memberships were not archived row-by-row (any regenerated table must be labeled 'reconstructed').")
    return rows


def replay_oof(path, data, split_rows=None):
    """Check the named export in its original model, seed, row-index order."""
    panel, models = data["panel"], data["models"]
    require(sha256_file(path) == panel["oof_sha256"], "Arm C OOF digest mismatch")
    reference, scores = [], defaultdict(dict)
    total_oof_rows = 0
    with gzip.open(path, "rt", encoding="utf-8", newline="") as source:
        blocks = groupby(csv.DictReader(source), lambda r: (r["model"], int(r["seed"])))
        for (name, seed), rows in blocks:
            m = name.split("_")[0]
            require(name == models[m]["name"] and seed not in scores[m], "Unexpected block")
            families, clusters, errors = defaultdict(list), defaultdict(list), []
            for i, r in enumerate(rows):
                total_oof_rows += 1
                require(int(r["row_idx"]) == i and r["arm"] == "arm_c_canonical", "Panel mismatch")
                key = (r["row_id"], r["family_id"], r["cluster_id"], r["y_true"])
                if not reference or i == len(reference):
                    reference.append(key)
                require(key == reference[i], f"Roster mismatch at row {i}")
                if split_rows is not None:
                    sr = split_rows[i]
                    require((r["row_id"], r["family_id"], r["cluster_id"]) == (sr[0], sr[1], sr[2]),
                            f"OOF vs splits manifest mismatch at row {i}")
                error = abs(float(r["y_true"]) - float(r["y_pred"]))
                errors.append(error)
                families[r["family_id"]].append(error)
                clusters[r["cluster_id"]].append(error)
            require((len(errors), len(families), len(clusters)) ==
                    (panel["n_rows"], panel["n_families"], panel["n_clusters"]), "Panel size")
            require(sum(len(v) == 1 for v in families.values()) == 1, "Expected one singleton")
            scores[m][seed] = {"equal_family": mean(map(mean, families.values())),
                               "lofo_no_singleton": mean(mean(v) for v in families.values() if len(v) > 1),
                               "equal_row": mean(errors),
                               "equal_cluster": mean(map(mean, clusters.values()))}
    seeds = sorted(scores["B3"])
    require(len(seeds) == panel["n_seeds"], "Unexpected seed count")
    replay_weights = WEIGHTS + ("lofo_no_singleton",)
    observed = {}
    for m in models:
        require(sorted(scores[m]) == seeds, f"{m}: seed mismatch")
        observed[m] = {}
        for w in replay_weights:
            values = [scores[m][s][w] for s in seeds]
            if w in WEIGHTS:
                for value, target in zip(values, data["seed_mae"][m][w], strict=True):
                    close(value, target, f"{m} {w} seed MAE", 5e-11)
            observed[m][w] = mean(values)
            close(observed[m][w], models[m][w], f"{m} {w}", 0.00005)
    # Use the means computed from the export before rounding the MAEs for print.
    path_result, rounded = summarize(observed), summarize(data["path_means"])
    require(path_result["orders"] == rounded["orders"], "OOF ranking mismatch")
    for key in ("shortlist_crossings", "winner_crossings"):
        values = path_result[key]
        for actual, target in zip(values, rounded[key], strict=True):
            close(actual, target, key, 1e-9)
    for pair, specs in data["contrasts"].items():
        a, b = pair.split("_minus_")
        for w in replay_weights:
            differences = [scores[a][s][w] - scores[b][s][w] for s in seeds]
            check_intervals(differences, specs[w], f"{pair} {w}", 0.00005)

    c_short = path_result["shortlist_crossings"]
    c_win = path_result["winner_crossings"]
    print("\nArm C — Rebuilt benchmark replay")
    print(f"  Input SHA-256                     PASS")
    print(f"  Evaluation records                {panel['n_rows']:,}")
    print(f"  Patent families                   {panel['n_families']}")
    print(f"  Sequence clusters                 {panel['n_clusters']:,}")
    print(f"  Models                            {len(models)}")
    print(f"  Seeds                             {len(seeds)}")
    print(f"  Outer folds                       5")
    print(f"  OOF predictions                   {total_oof_rows:,}")
    print(f"  Equal-Family winner               {path_result['orders']['equal_family'][0]}")
    print(f"  Equal-Row winner                  {path_result['orders']['equal_row'][0]}")
    print(f"  Equal-Cluster winner              {path_result['orders']['equal_cluster'][0]}")
    print(f"  Distinct reversing pairs          {path_result['reversal_count']}/10")
    print(f"  First shortlist change            {c_short[0]*100:.1f}%")
    print(f"  Winner change                     {c_win[0]*100:.1f}%")
    print(f"  Second shortlist change           {c_short[1]*100:.1f}%")
    print(f"  Paired contrasts                  25/25 (20 row-level + 5 EB summary)")
    print(f"  Table 1                           PASS")
    print(f"  Table S21                         PASS")
    print(f"  Figure 2                          PASS")
    return observed


def verify_displays(tex, data):
    """Check Table 1, S21, and both panels of Figure 2 in the TeX source."""
    import re
    root = SUMMARY.parents[1]
    sap = root / "stage5_eval/unblinded_out/sap_eval_crosscheck/sap_report.json"
    original = json.loads(sap.read_text())["report"]["confirmatory"]["analyses"]
    locked = {x["contrast"]["comparator"][:2]: x["contrast"]["interval"] for x in original}
    contrasts = data["contrasts"]

    def rows(label):
        block = tex.split(r"\label{tab:" + label + "}", 1)[1].split(r"\end{tabular", 1)[0]
        return [re.split(r"\s*&\s*", s.strip()) for s in block.splitlines() if "&" in s][1:]

    def triple(values):
        mu, lo, hi = values
        return f"${mu:+.4f}\\ [ {lo:+.4f}, {hi:+.4f} ]$"

    decision_rows = rows("decisions")
    for (name, first, second), code in zip(decision_rows[:-1], ["B4", "M3"], strict=True):
        before = locked[code]
        after = contrasts["M1_minus_" + code]["equal_family"]
        require(name == "M1 $-$ " + code and before["region"] == "MATERIAL_INFERIORITY"
                and after["decision"] == "INCONCLUSIVE", f"Table 1 decision for {code}")
        require(first == triple([before[k] for k in ("mean_difference", "lower", "upper")])
                and second == triple([after[k] for k in ("mean_delta_pp", "lo", "hi")]) + r" \\",
                f"Table 1 difference or limits for {code}")
    require(decision_rows[-1][1:] == ["Material inferiority of M1", r"Inconclusive \\"],
            "Unexpected Table 1 decision labels")
    for row, model in zip(rows("rebuilt"), sorted(data["models"]), strict=True):
        values = [f"{data['models'][model][k]:.4f}" for k in (*WEIGHTS, "lofo_no_singleton")]
        require(row[0] == model and row[1:-1] == values[:-1] and row[-1] == values[-1] + r" \\",
                f"Table S21 scores for {model}")

    chart = tex.split(r"\label{fig:path}", 1)[0].rsplit(r"\begin{tikzpicture}", 1)[1]
    scores = data["path_means"]
    stats = summarize(scores)
    left, right = stats["shortlist_crossings"]
    swap, = stats["winner_crossings"]
    bounds = [0, left, swap, right, 1]

    def fmt(t):
        return str(t) if t in (0, 1) else f"{t:.6f}"

    for t in bounds[1:-1]:
        require(f"{fmt(t)}/{100*t:.1f}" in chart, "Incorrect Figure 2A tick")
    orders = []
    for a, b in zip(bounds, bounds[1:]):
        t = (a + b) / 2
        orders.append(sorted(scores, key=lambda m: (1-t)*scores[m]["equal_family"]
                             + t*scores[m]["equal_cluster"])[:2])
    for rank, y in enumerate(("1.44", "2.34")):
        start = 0
        for end in range(1, len(orders)+1):
            if end == len(orders) or orders[start][rank] != orders[end][rank]:
                require(f"{fmt(bounds[start])}/{fmt(bounds[end])}/{y}/{orders[start][rank]}/" in chart,
                        "Figure 2A rank segment disagrees with mean losses")
                start = end
    for y, w in zip(("4.95", "5.79", "6.63"), WEIGHTS, strict=True):
        record = contrasts["B3_minus_B4"][w]
        lo, mu, hi = (record[k] for k in ("lo", "mean_delta_pp", "hi"))
        require(record["decision"] == "INCONCLUSIVE" and f"{y}/{lo:.4f}/{mu:.4f}/{hi:.4f}" in chart,
                f"Figure 2B interval for {w}")
        require(f"(11.79,{y})" + "{$" + rf"{mu:+.3f}\ [{lo:+.3f},{hi:+.3f}]" + "$}" in chart,
                f"Figure 2B text for {w}")
    print("Table 1 (12 values), Table S21 (20 values), Figure 2A/B and decision labels verified.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--oof", type=Path, help="Original arm_c_oof_predictions.csv.gz (or set ARM_C_OOF_PATH)")
    parser.add_argument("--verify-splits", action="store_true",
                        help="Verify outer 5-fold family isolation and P_min=34,685 from arm_c_splits_manifest.csv.gz")
    args = parser.parse_args()
    data = load_summary()
    check_summary(data)
    verify_displays((SUMMARY.parents[1] / "manuscript/main.tex").read_text(encoding="utf-8"), data)

    split_rows = None
    if args.verify_splits or args.oof or os.environ.get("ARM_C_OOF_PATH"):
        split_rows = verify_splits(data)

    oof_path = args.oof or (Path(os.environ["ARM_C_OOF_PATH"]) if os.environ.get("ARM_C_OOF_PATH") else None)
    if oof_path:
        replay_oof(oof_path, data, split_rows=split_rows)
    elif not args.verify_splits:
        print("Summary only. Pass --oof /path/to/arm_c_oof_predictions.csv.gz (from companion Zenodo Dataset) for row-level replay.")


if __name__ == "__main__":
    main()
