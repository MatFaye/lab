"""Audit Track 2 family support after holding out inner validation clusters.

The unit excluded is a (family, outer fold, seed), shared across the five
models. Test rows from other folds or seeds of the same family remain eligible.
"""
from __future__ import annotations

import random
from collections import defaultdict
from dataclasses import dataclass

import numpy as np

from export_stage5_oof_and_certificates import MODELS_NEURAL, SEEDS_DEFAULT, sha256_str

T1 = "s5_leave_family"
T2 = "s5_within_family_target"


@dataclass(frozen=True)
class Row:
    row_id: str
    family: str
    cluster: str
    y: float
    fold: int


def unavailable(cert, reason):
    """Aggregate counts cannot identify the rows that must be excluded."""
    return {
        "status": "unavailable",
        "reason": reason,
        "fold_max_missing_fit_families": {
            str(f["fold"]): f["n_test_families_absent_from_fit_max_over_seeds"]
            for f in cert["folds"]
        },
        "excluded_family_fold_seed": None,
        "coverage_by_seed": None,
    }


def require(condition, message):
    if not condition:
        raise ValueError(message)


def support(cert, roster: dict[int, Row], seeds=SEEDS_DEFAULT, *, replay=False):
    """Check the unpurged Track 2 partition against the roster in the OOF file."""
    folds = cert["folds"]
    require(cert["exact_roster_partition"] and len(folds) == 5
            and {f["fold"] for f in folds} == set(range(5)), "Incomplete Track 2 partition")
    require(set(roster) == set(range(cert["g_fc_census"]["n_rows"])), "Incorrect roster indices")
    rows = [roster[i] for i in range(len(roster))]
    require(len({r.row_id for r in rows}) == len(rows), "Duplicate row IDs")
    ids = {
        "roster_id": sha256_str(",".join(r.row_id for r in rows)),
        "family_map_id": sha256_str(",".join(f"{r.row_id}:{r.family}" for r in rows)),
        "cluster_map_id": sha256_str(",".join(f"{r.row_id}:{r.cluster}" for r in rows)),
    }
    require({r.fold for r in rows} == set(range(5)), "Invalid OOF fold IDs")
    has_roles = ["inner_splits" in f for f in folds]
    require(all(has_roles) or not any(has_roles), "Incomplete seed-specific splits")
    if not any(has_roles) and not replay:
        return unavailable(cert, "No seed-specific fitting memberships. Counts alone are insufficient.")
    sources = {f.get("inner_split_source") for f in folds}
    if all(has_roles):
        require(len(sources) == 1 and sources <= {"training_manifest", "deterministic_protocol_replay"},
                "Missing or inconsistent inner split provenance")

    excluded, cells = [], []
    for f in folds:
        fold = f["fold"]
        test = [i for i, r in enumerate(rows) if r.fold == fold]
        dev = [i for i, r in enumerate(rows) if r.fold != fold]
        require(all(f[k] == v for k, v in ids.items()), "OOF roster or mappings differ from certificate")
        for key, indices in (("test_id", test), ("train_id", dev)):
            require(f[key] == sha256_str(",".join(map(str, indices))), f"Track 2 {key} mismatch")
        require(f["n_train_dev"] == len(dev) and f["n_test"] == len(test)
                and sum(f["n_purged_by_reason"].values()) == 0, "Expected unpurged Track 2")
        dev_clusters = {rows[i].cluster for i in dev}
        test_families = {rows[i].family for i in test}
        require(dev_clusters.isdisjoint(rows[i].cluster for i in test), "Test cluster in development")
        require(len(test_families - {rows[i].family for i in dev}) == f["n_test_families_absent_from_dev"],
                "Development support mismatch")
        splits = {s["seed"]: s for s in f.get("inner_splits", [])}
        if all(has_roles):
            require(len(f["inner_splits"]) == len(seeds) and set(splits) == set(seeds),
                    "Missing or duplicate inner split seed")
        val_sizes, missing_counts = [], []
        for seed in seeds:
            if splits:
                split = splits[seed]
                val = set(split["validation_clusters"])
                require(len(val) == len(split["validation_clusters"]) and val < dev_clusters,
                        "Invalid validation cluster list")
            else:
                # Same sorting, RNG and rounding as the launch protocol.
                ordered = sorted(dev_clusters)
                random.Random(seed * 1009 + fold * 37).shuffle(ordered)
                val = set(ordered[:max(1, round(.15 * len(ordered)))])
            require(len(val) == max(1, round(.15 * len(dev_clusters))), "Validation size mismatch")
            fit = [i for i in dev if rows[i].cluster not in val]
            missing = sorted(test_families - {rows[i].family for i in fit})
            n_val = len(dev) - len(fit)
            if splits:
                require(split["n_fit"] == len(fit) and split["n_validation"] == n_val
                        and sorted(split["absent_in_fit_families"]) == missing,
                        "Inconsistent fitting membership")
            missing_counts.append(len(missing))
            val_sizes.append(n_val)
            excluded.extend((fam, fold, seed) for fam in missing)
            cells.append({"fold": fold, "seed": seed, "n_fit": len(fit), "n_validation": n_val,
                          "n_test": len(test), "absent_in_fit_families": missing})
        require([min(val_sizes), max(val_sizes)] == f["n_validation_range"]
                and max(missing_counts) == f["n_test_families_absent_from_fit_max_over_seeds"],
                "Reconstructed validation or fitting support contradicts certificate")
    result = unavailable(cert, "")
    del result["reason"]
    result.update(status="available",
                  source=next(iter(sources)) if all(has_roles) else "deterministic_protocol_replay",
                  excluded_family_fold_seed=sorted(excluded), cells=cells)
    return result


def scores(data, roster, audit, seeds=SEEDS_DEFAULT, models=MODELS_NEURAL):
    """Score the same retained row/seed pairs on both tracks.

    Within each seed, recompute all denominators after exclusion. Do not
    change either set of trained models or average over the seeds first.
    """
    eligible = audit["status"] == "available"
    if eligible:
        excluded = set(map(tuple, audit["excluded_family_fold_seed"]))
        coverage = {}
        for seed in seeds:
            rows = [r for r in roster.values() if (r.family, r.fold, seed) not in excluded]
            coverage[str(seed)] = {"retained_rows": len(rows), "excluded_rows": len(roster) - len(rows),
                                   "retained_families": len({r.family for r in rows})}
        audit["coverage_by_seed"] = coverage
        if not all(c["retained_rows"] for c in coverage.values()):
            eligible = False
            audit.update(status="unavailable", reason="At least one seed has no eligible rows.")

    def summarize(track, model, seed, filtered):
        by_family = defaultdict(lambda: defaultdict(list))
        for family, records in data[track][model][seed].items():
            for cluster, err, idx in records:
                if filtered and (family, roster[idx].fold, seed) in excluded:
                    continue
                by_family[family][cluster].append(err)
        hier = [np.mean([np.mean(v) for v in cell.values()]) for cell in by_family.values()]
        macro = [np.mean([e for values in cell.values() for e in values]) for cell in by_family.values()]
        return float(np.mean(hier)), float(np.mean(macro))

    def stats(x):
        return [float(np.mean(x)), float(np.std(x, ddof=1))] if x else None

    table = {}
    for model in models:
        full, supported, macro1, macro2 = [], [], [], []
        for seed in seeds:
            full.append(summarize(T2, model, seed, False)[0])
            if eligible:
                hier, macro = summarize(T2, model, seed, True)
                supported.append(hier)
                macro2.append(macro)
                macro1.append(summarize(T1, model, seed, True)[1])
        table[model] = {"t2_full45_hier": stats(full), "t2_supported_hier": stats(supported),
                        "t1_supported_macro": stats(macro1), "t2_supported_macro": stats(macro2)}
    if eligible:
        audit["n_families_supported_everywhere"] = len({r.family for r in roster.values()}
                                                       - {fam for fam, _, _ in excluded})
        audit["n_excluded_row_seed_pairs"] = sum(c["excluded_rows"] for c in coverage.values())
    return table


def markdown(audit, table):
    lines = ["## 3. Track 2 fitting support after inner validation", ""]
    if audit["status"] == "unavailable":
        lines.append("**Support-restricted results unavailable.** " + audit["reason"])
    else:
        lines.append(f"Membership source `{audit['source']}`. "
                     "Remove test rows only in family–fold–seed combinations with no fitting rows. "
                     "Use the identical retained row–seed pairs for the two macro columns.")
    lines.append("Maximum test families absent from fitting by fold (0–4): "
                 + ", ".join(str(audit["fold_max_missing_fit_families"][str(f)]) for f in range(5)) + ".")
    if audit.get("degree_exclusions"):
        lines.append("Single-cluster families absent even before inner validation: " +
                     ", ".join(f"`{f}`" for f in audit["degree_exclusions"]) +
                     ". Additional validation-only losses cannot be located from fold maxima.")
    if audit["coverage_by_seed"]:
        lines += ["", "| Seed | Retained rows | Excluded rows | Retained families |", "|---|---:|---:|---:|"]
        for seed, c in audit["coverage_by_seed"].items():
            lines.append(f"| {seed} | {c['retained_rows']} | {c['excluded_rows']} | {c['retained_families']} |")
    lines += ["", "MAE in pp, mean ± seed SD. Hierarchical MAE weights families, then clusters within "
              "families, then rows within each cell. Macro MAE weights families, then rows.", "",
              "| Model | T2 Full (hier) | T2 Supported (hier) | T1 Common (macro) | T2 Common (macro) |",
              "|---|---:|---:|---:|---:|"]
    for model, values in table.items():
        cells = ["NA" if v is None else f"{v[0]:.4f} ± {v[1]:.4f}" for v in values.values()]
        lines.append(f"| `{model}` | " + " | ".join(cells) + " |")
    return lines
