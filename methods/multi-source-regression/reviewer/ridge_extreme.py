"""Post hoc fixed-fold Ridge sensitivity using the public B1 features.

Pass the complete public bulk file. All three fits use the same S0 patent folds,
the same feature map and the same in-range test IDs. The historical S0/S2 audit
used a different feature helper and balanced the patent folds afresh for S2.
No raw records, predictions or local paths are written.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "stage5_top_tier"))
import train_cmsirnadb_modgnn_protocol as public

SHA = "dfddf5c7829a036029a59e822dc4faa73cded9c8ec6aafe1a74361c43831722b"
REFERENCE = ROOT / "stage5_eval/cmsirnadb_s0_vs_s2_common_support.json"
RESULT = Path(__file__).with_name("ridge_extreme.json")


def read_rows(path):
    if hashlib.sha256(path.read_bytes()).hexdigest() != SHA:
        raise ValueError("Expected the full 69,550,545-byte CMsiRNAdb bulk release")
    kept = {}
    with path.open(encoding="utf-8-sig", errors="replace") as stream:
        for row in csv.DictReader(stream, delimiter="\t"):
            rid = (row.get("ID") or "").strip()
            if rid:
                kept.setdefault(rid, row)
    return kept


def patent_folds(patents):
    # Same size-first assignment and alphabetical tie-break as Exp 2, part 2c.
    counts = Counter(patents)
    load = [0] * 5
    assignment = {}
    for p in sorted(counts, key=lambda k: (-counts[k], k)):
        fold = load.index(min(load))
        assignment[p] = fold
        load[fold] += counts[p]
    return np.array([assignment[p] for p in patents])


def features(row):
    # Extend B1 to the unfiltered export. Dose channels are zero when a
    # positive molar dose cannot be parsed. An extra indicator distinguishes
    # these rows from a genuine log10 dose of zero (1 nM).
    _, nm, molar = public.norm_conc_nm(row.get("Concentration") or "")
    log_dose = math.log10(nm) if molar else 0.0
    seq, _ = public.extract_tabular_features(row, [], [], log_dose)
    return seq + [float(not molar)]


def audit(path):
    ref = json.loads(REFERENCE.read_text(encoding="utf-8"))
    rows = read_rows(path)
    ids = list(rows)
    patents = [row["patent_ID"].strip() for row in rows.values()]
    y = np.array([public.parse_float(row["Inhibition"]) for row in rows.values()], dtype=float)
    clean = (y >= 0) & (y <= 100)
    extreme = ref["top5_negative_outliers"][0]
    extreme_i = ids.index(extreme["id"])
    if (len(ids) != ref["n_s0_evaluated"] or not all(patents) or not np.isfinite(y).all()
            or clean.sum() != ref["n_common_retained_s2_support"]
            or y.min() != y[extreme_i] or y[extreme_i] != extreme["y"]
            or patents[extreme_i] != extreme["patent_id"]):
        raise ValueError("Input roster, outcome support or extreme ID has changed")
    folds = patent_folds(patents)
    x = np.array([features(row) for row in rows.values()])
    threshold = ref["full_support_metrics"]["S0_medae_pp"]
    keep = {"raw": np.ones(len(ids), dtype=bool),
            "omit_one": np.arange(len(ids)) != extreme_i, "in_range": clean}
    details = []
    errors = {key: np.full(len(ids), np.nan) for key in keep}
    for f, historical in enumerate(ref["s0_per_fold_contamination"]):
        tr = folds != f
        te = ~tr & clean
        if (historical["fold"] != f or tr.sum() != historical["n_train"]
                or y[tr].min() != historical["train_y_min"]
                or te.sum() != historical["retained_s2_test_n"]):
            raise ValueError(f"Historical S0 fold {f} support mismatch")
        counts = {}
        for key, mask in keep.items():
            use = tr & mask
            counts[key] = int(use.sum())
            predictions = public.fit_predict_ridge(x[use], y[use], x[te], lam=25.0)
            errors[key][te] = np.abs(predictions - y[te])
        if not tr[extreme_i] and not np.array_equal(errors["raw"][te], errors["omit_one"][te]):
            raise ValueError("Omission changed predictions in the unaffected fold")
        details.append(dict(fold=f, n_test=int(te.sum()), n_train=counts))
    scores = {}
    for key, values in errors.items():
        if not np.array_equal(np.isfinite(values), clean):
            raise ValueError("Scored rows differ between policies")
        e = values[clean]
        scores[key] = dict(medae_pp=round(float(np.median(e)), 6),
                           count_gt_threshold=int((e > threshold).sum()),
                           pct_gt_threshold=round(100 * float((e > threshold).mean()), 6))
    roster = "\n".join(f"{rid}\t{fold}" for rid, fold in sorted(zip(ids, folds)))
    return dict(bulk_sha256=SHA, id_fold_sha256=hashlib.sha256(roster.encode()).hexdigest(),
                n_ids=len(ids), n_common=int(clean.sum()), n_patents=len(set(patents)),
                extreme_id=extreme["id"], extreme_test_fold=int(folds[extreme_i]),
                n_features=x.shape[1], missing_molar=int(x[:, -1].sum()),
                ridge_lambda=25, threshold_pp=threshold, folds=details, scores=scores)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bulk", type=Path)
    parser.add_argument("--check", action="store_true", help="Compare to the committed aggregate")
    args = parser.parse_args()
    result = audit(args.bulk)
    if args.check and result != json.loads(RESULT.read_text(encoding="utf-8")):
        raise SystemExit("Result differs from the archived post hoc sensitivity")
    print(json.dumps(result, indent=2, allow_nan=False))
