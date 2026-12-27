"""Independent CPU checks on MatFaye/lab d9db2e4. No training. See README.md."""

from pathlib import Path
import argparse
import csv
import hashlib
import json
import random
import sys
from collections import Counter
from itertools import combinations
import numpy as np
import pandas as pd
from scipy.stats import t

parser = argparse.ArgumentParser()
parser.add_argument("repo", type=Path, help="Root directory of lab")
parser.add_argument("out", type=Path, help="Output directory outside lab")
parser.add_argument("--bulk", type=Path, help="Optional full CMsiRNA_data_update.tsv")
args = parser.parse_args()
if not __debug__:
    parser.error("Run without -O so data checks are enabled.")
root = args.repo.resolve() / "methods/multi-source-regression"
u = root / "stage5_eval/unblinded_out"
v = root / "stage5_eval/v120_out"
out = args.out.resolve()
if out.is_relative_to(args.repo.resolve()):
    raise ValueError("Choose output outside the checkout")
if out.exists() and any(out.iterdir()):
    parser.error("Choose an empty directory so results from different runs cannot mix.")
out.mkdir(exist_ok=True, parents=True)
sys.dont_write_bytecode = True
sys.path.insert(0, str(root / "stage5_top_tier"))
import train_cmsirnadb_modgnn_protocol as p
import run_top_tier_4080_extensions as e
import run_ae2_posthoc_sensitivity_4080 as fix


def digest(data):
    return hashlib.sha256(data).hexdigest()


a5 = json.loads((v / "ae2_a5_provenance_audit.json").read_text())
summary = json.loads((v / "ae2_posthoc_v127_summary.json").read_text())
oof = v / "ae2_posthoc_oof_predictions.csv.gz"
assert (
    digest(oof.read_bytes())
    == summary["oof_archive"]["sha256"]
    == "80a5356ccd12e1d85648eff02fa87612b812fe9e224e344176390f0d16c75083"
)
n = 31138
tracks = ["s5_leave_family", "s5_within_family_target"]
idx = ["row_idx", "row_id", "family_id", "cluster_id"]
roster = pd.read_csv(u / "stage5_split_rosters.csv.gz")
test = (
    roster[(roster.track == tracks[0]) & (roster.outer_role == "test")]
    .sort_values("row_idx")
    .reset_index(drop=True)
)
assert (
    len(test) == n
    and test.row_id.is_unique
    and np.array_equal(test.row_idx, np.arange(n))
)
assert digest("\n".join(test.row_id).encode()) == a5["roster_id_order_sha256"]
locked = pd.concat(
    [
        g[(g.track == tracks[0]) & (g.model == "B3_MLP_SeqMod") & (g.seed == 101)]
        for g in pd.read_csv(u / "stage5_oof_predictions.csv.gz", chunksize=150000)
    ]
)
locked = locked.sort_values("row_idx").reset_index(drop=True)
assert locked[idx + ["fold"]].equals(test[idx + ["fold"]])
records = [
    dict(id=r.row_id, source_family_id=r.family_id, kmer15_cluster=r.cluster_id)
    for r in test.itertuples()
]


def fit_count(rows, seed, f):
    sizes = Counter(records[i]["kmer15_cluster"] for i in rows)
    keys = sorted(sizes)
    random.Random(seed * 1009 + f * 37).shuffle(keys)
    return sum(sizes[g] for g in keys[max(1, round(0.15 * len(keys))) :])


counts = []
for f, orig, purge, overlap, te in e.make_unpurged_and_matched_leave_family_folds(
    records
):
    assert set(te) == set(test[test.fold == f].row_idx)
    dev = roster[
        (roster.track == tracks[0])
        & (roster.fold == f)
        & (roster.outer_role == "dev_train_val")
    ]
    assert set(purge) == set(dev.row_idx)
    for seed in p.FRESH_PRIME_SEEDS:
        mat = e.build_matched_removal_train(purge, overlap, seed, f)
        assert len(mat) == len(purge)
        m, b = fit_count(mat, seed, f), fit_count(purge, seed, f)
        counts.append([f, seed, len(mat), m, b, m - b])
pd.DataFrame(
    counts,
    columns=[
        "fold",
        "seed",
        "outer_dev_each",
        "in_tr_matched",
        "in_tr_purged",
        "difference",
    ],
).to_csv(out / "gate2_counts.csv", index=False)


def shared(strings, folds):
    """Return test IDs sharing same-strand 15-mers and exact strings with outer development."""
    words = [
        {s[i : i + 15] for i in range(len(s) - 14) if "N" not in s[i : i + 15]}
        for s in strings
    ]
    matches, ident = set(), set()
    for _, dev, held in folds:
        km = set().union(*(words[i] for i in dev))
        exact = {
            strings[i] for i in dev if len(strings[i]) >= 15 and "N" not in strings[i]
        }
        matches.update(i for i in held if words[i] & km)
        ident.update(i for i in held if strings[i] in exact)
    return matches, ident


def graph(g, width):
    """Compare active nodes and typed inter-strand edges in strand-local coordinates."""
    nodes, mask, edges = g[:3]
    live = [row for row, on in zip(nodes, mask) if on]
    cross = {
        (rel, divmod(i, width), divmod(j, width)) for rel, i, j in edges if rel >= 2
    }
    return live, cross


subsets = {"all": set()}
if args.bulk:
    # Reconstruct the archived Windows file as a verified prefix of the full export.
    data = args.bulk.read_bytes()
    assert (
        digest(data)
        == "dfddf5c7829a036029a59e822dc4faa73cded9c8ec6aafe1a74361c43831722b"
    )
    win = a5["cache_dir_files"][0]
    prefix = data[: win["size_bytes"]]
    assert digest(prefix) == win["sha256"]
    part = prefix.split(b"\n")[-1].split(b"\t")
    assert part[0].decode() == a5["missing_windows_id_query"] and len(part) == 17
    raw = {}
    with args.bulk.open(encoding="utf-8-sig", newline="") as h:
        for r in csv.DictReader(h, delimiter="\t"):
            raw.setdefault(r["ID"].strip(), r)
    full, _ = p.build_clean_s5_mod_dataset(list(raw.values()))
    by_id = {r["id"]: r for r in full}
    assert len(full) == 31139 and set(by_id) - set(test.row_id) == {
        a5["missing_windows_id_query"]
    }
    for r in locked.itertuples():
        x = by_id[r.row_id]
        assert (x["source_family_id"], x["kmer15_cluster"], x["y"]) == (
            r.family_id,
            r.cluster_id,
            r.y_true,
        )
    seq = {
        k: [[], []] for k in ["full_clean", "cap25_only", "locked_parser", "v2_parser"]
    }
    changed = []
    for r in test.itertuples():
        x, src = by_id[r.row_id], raw[r.row_id]
        parsed = []
        for i, side in enumerate(["Antisense", "Sense"]):
            s, mod = (
                src[side + "_seqence"],
                src["Modification_Types_" + side + "_strand"],
            )
            q = fix.parse_strand_chemistry_v2(s, mod, p.clean_seq)
            parsed.append(q)
            seq["full_clean"][i].append(p.clean_seq(s))
            seq["cap25_only"][i].append(p.clean_seq(s)[:25])
            seq["locked_parser"][i].append(
                "".join(c["base"] for c in x[["as_chem", "ss_chem"][i]])
            )
            seq["v2_parser"][i].append("".join(c["base"] for c in q))
        n0, e0 = graph(p.build_duplex_graph_arrays(x["as_chem"], x["ss_chem"]), 25)
        n1, e1 = graph(
            fix.build_duplex_graph_arrays_v2(*parsed, p.is_wc_pair, p.is_wobble_pair),
            27,
        )
        changed.append([r.family_id, 1, n0 != n1, e0 != e1, n0 != n1 or e0 != e1])
    change = (
        pd.DataFrame(
            changed,
            columns=[
                "family",
                "rows",
                "changed_nodes",
                "changed_cross_edges",
                "either",
            ],
        )
        .groupby("family")
        .sum()
    )
    change.to_csv(out / "families.csv")
    overlap_rows = []
    for track in tracks:
        fs = [
            (
                f,
                g[g.outer_role == "dev_train_val"].row_idx.tolist(),
                g[g.outer_role == "test"].row_idx.tolist(),
            )
            for f, g in roster[roster.track == track].groupby("fold")
        ]
        for label, (guide, passenger) in seq.items():
            G, Ge = shared(guide, fs)
            P, Pe = shared(passenger, fs)
            overlap_rows.append(
                [n, track, label, len(G), len(Ge), len(P), len(Pe), len(G | P)]
            )
            if label == "v2_parser" and track == tracks[0]:
                subsets.update(no_v2_guide=G, no_v2_either=G | P)
        fs = p.make_zero_leak_folds(full, track)
        G, Ge = shared([r["antisense"] for r in full], fs)
        P, Pe = shared([p.clean_seq(raw[r["id"]]["Sense_seqence"]) for r in full], fs)
        overlap_rows.append(
            [
                len(full),
                track,
                "full_clean_repartitioned",
                len(G),
                len(Ge),
                len(P),
                len(Pe),
                len(G | P),
            ]
        )
    pd.DataFrame(
        overlap_rows,
        columns=[
            "n",
            "track",
            "definition",
            "guide",
            "guide_exact",
            "passenger",
            "passenger_exact",
            "either",
        ],
    ).to_csv(out / "overlap.csv", index=False)
    print(
        "Prefix matched. Changed families:",
        (change.either > 0).sum(),
        "T1 v2 overlap on either strand:",
        len(subsets["no_v2_either"]),
    )

keys = ["equal_family", "equal_row", "equal_cluster"]
arms = {"arm_a_repr_fix_locked_y": "A", "arm_b_repr_fix_ukey_mean_y": "B"}
ys = {}
metrics = []
# Keep one arm/model/seed block in memory. Restrictions change scoring only.
for block in pd.read_csv(oof, chunksize=n):
    assert (
        len(block) == n and len(block[["arm", "model", "seed"]].drop_duplicates()) == 1
    )
    assert block[idx].reset_index(drop=True).equals(test[idx])
    arm, model, seed = block.iloc[0][["arm", "model", "seed"]]
    assert np.isfinite(block[["y_true", "y_pred"]]).all().all()
    assert np.array_equal(
        ys.setdefault(arms[arm], block.y_true.values), block.y_true.values
    )
    block["err"] = (block.y_pred - block.y_true).abs()
    for panel, exclude in subsets.items():
        b = block[~block.row_idx.isin(exclude)]
        ef = b.groupby("family_id").err.mean()
        ec = b.groupby("cluster_id").err.mean()
        metrics.append(
            [
                panel,
                arms[arm],
                model,
                seed,
                len(b),
                len(ef),
                len(ec),
                ef.mean(),
                b.err.mean(),
                ec.mean(),
            ]
        )
assert (
    np.array_equal(ys["A"], locked.y_true.values)
    and np.count_nonzero(ys["A"] != ys["B"]) == 1316
)
df = pd.DataFrame(
    metrics, columns=["panel", "arm", "model", "seed", "N", "G", "C"] + keys
)
assert not df.duplicated(["panel", "arm", "model", "seed"]).any() and len(
    df
) == 81 * len(subsets)
df.to_csv(out / "seed_mae.csv", index=False)
ranks = []
contrasts = []
for (panel, arm), g in df.groupby(["panel", "arm"]):
    js = summary["arms"][next(k for k, vv in arms.items() if vv == arm)]
    assert len(js["models"]) == g.model.nunique() == (5 if arm == "A" else 4)
    for key in keys:
        wide = g.pivot(index="seed", columns="model", values=key)
        assert (
            sorted(wide.index) == sorted(p.FRESH_PRIME_SEEDS)
            and wide.notna().all().all()
        )
        order = wide.mean().sort_values()
        if panel == "all":
            assert list(order.index) == js["rankings"][key + "_mae_mean"]
        for rank, (m, avg) in enumerate(order.items(), 1):
            if panel == "all":
                assert round(avg, 4) == js["models"][m][key + "_mae_mean"]
                assert round(wide[m].std(), 4) == js["models"][m][key + "_mae_sd"]
            ranks.append([panel, arm, key, m, avg, rank])
        for a, b in combinations(sorted(wide.columns), 2):
            if a[:2] != "B3" and "M1" not in (a[:2], b[:2]):
                continue
            if b[:2] == "M1" and a[:2] != "B3":
                a, b = b, a
            d = wide[a] - wide[b]
            mu = d.mean()
            hw = t.ppf(0.9875, 8) * d.std() / 3
            contrasts.append(
                [
                    panel,
                    arm,
                    key,
                    a[:2] + "-" + b[:2],
                    mu,
                    mu - hw,
                    mu + hw,
                    (d < 0).sum(),
                ]
            )
pd.DataFrame(
    ranks, columns=["panel", "arm", "weight", "model", "mean_mae_pp", "rank_of_mean"]
).to_csv(out / "ranks.csv", index=False)
pd.DataFrame(
    contrasts,
    columns=[
        "panel",
        "arm",
        "weight",
        "contrast",
        "delta_pp",
        "lo_97p5",
        "hi_97p5",
        "negative_seeds",
    ],
).to_csv(out / "paired.csv", index=False)
print("All 81 model-arm-seed blocks aligned. 27 means, SDs and ranks match JSON.")

# Drop only the rounded-inhibition matching rule. Keep locked OOF and their original folds.
if args.bulk:
    from collections import defaultdict

    titles, guides = defaultdict(set), defaultdict(set)
    uf = p.UnionFind()
    pid_family = {}
    for r in test.itertuples():
        x = by_id[r.row_id]
        pid = x["patent_id"]
        pid_family[pid] = r.family_id
        uf.find(pid)
        guides[x["antisense"]].add(pid)
        title = (raw[r.row_id].get("Title") or "").strip()
        if len(title) >= 8:
            titles[title].add(pid)
    pairs = Counter(
        pair for g in guides.values() for pair in combinations(sorted(g), 2)
    )
    for pair, k in pairs.items():
        if k >= 5:
            uf.union(*pair)
    for g in titles.values():
        for a, b in combinations(sorted(g), 2):
            uf.union(a, b)
    codes = {
        key: f"noY_{j:02d}"
        for j, key in enumerate(sorted(set(uf.find(pat) for pat in pid_family)), 1)
    }
    group = {pat: codes[uf.find(pat)] for pat in pid_family}
    assert len(codes) == 48
    mapping = pd.DataFrame(
        [[k, pid_family[k], group[k]] for k in sorted(group)],
        columns=["patent", "locked", "no_y"],
    )
    mapping.to_csv(out / "no_y_crosswalk.csv", index=False)
    print(
        "Split families:",
        list(mapping.groupby("locked").no_y.nunique().loc[lambda x: x > 1].index),
    )
    by_idx = [group[by_id[r.row_id]["patent_id"]] for r in test.itertuples()]
    inputs = []
    for g in pd.read_csv(u / "stage5_oof_predictions.csv.gz", chunksize=150000):
        d = g[
            (g.track == tracks[0]) & g.model.str.startswith(("M1_", "M3_", "B4_"))
        ].copy()
        if len(d):
            d["no_y"] = np.take(by_idx, d.row_idx)
            d["err"] = (d.y_pred - d.y_true).abs()
            inputs.append(d[["seed", "model", "no_y", "err"]])
    scores = (
        pd.concat(inputs)
        .groupby(["seed", "model", "no_y"])
        .err.mean()
        .groupby(level=["seed", "model"])
        .mean()
        .unstack()
    )
    scores.columns = [c[:2] for c in scores.columns]
    results = []
    for other in ["B4", "M3"]:
        d = scores.M1 - scores[other]
        hw = t.ppf(0.9875, 8) * d.std() / 3
        results.append(["M1-" + other, d.mean(), d.mean() - hw, d.mean() + hw, *d])
    pd.DataFrame(
        results, columns=["contrast", "mean", "lo_97p5", "hi_97p5", *scores.index]
    ).to_csv(out / "no_y_replay.csv", index=False)
    print("48 families, contrast/mean/interval:", [r[:4] for r in results])


# Compare every generated panel to the published reference, allowing floating point noise.
for path in sorted(out.glob("*.csv")):
    observed = pd.read_csv(path)
    ref = pd.read_csv(Path(__file__).with_name(path.name))
    if not args.bulk and "panel" in ref.columns:
        ref = ref[ref.panel == "all"].reset_index(drop=True)
    pd.testing.assert_frame_equal(observed, ref, rtol=1e-10, atol=1e-10)
    print("PASS", path.name, len(observed))
