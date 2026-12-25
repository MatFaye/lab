"""Regression tests: small fixtures exercise missing support, never manuscript results."""
import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import export_stage5_oof_and_certificates as exporter
from run_post_unblinding_diagnostics import load_oof
from track2_support import T1, T2, scores, support


class SupportTest(unittest.TestCase):
    seeds = [101, 103]
    models = ["example"]

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "oof.csv"
        # B's second cluster goes into validation in fold 0 for seed 101 only.
        # C is always absent from fitting in its sole test fold. A is supported.
        families = ["B", "A", "A", "A", "A", "C", "A", "B"]
        self.rows = []
        records = []
        for i, family in enumerate(families):
            records.append(dict(id=str(i), source_family_id=family, kmer15_cluster=str(i), antisense=str(i)))
            for track in (T1, T2):
                for seed in self.seeds:
                    err = [10, 1, 1, 1, 1, 70, 1, 2][i]
                    self.rows.append({"track": track, "model": "example", "fold": (i + (track == T1)) % 5,
                                      "seed": seed, "row_idx": i, "row_id": str(i), "family_id": family,
                                      "cluster_id": str(i), "y_true": 0, "y_pred": err * (2 if track == T1 else 1)})
        self.write()
        self.data, self.roster = load_oof(self.path, self.seeds, self.models)
        folds = [(f, [i for i in range(8) if i % 5 != f], [i for i in range(8) if i % 5 == f])
                 for f in range(5)]
        with patch.object(exporter, "compute_g_fc_census", return_value={"n_rows": 8, "components": []}):
            self.cert = exporter.build_split_certificates(type("Protocol", (), {"UnionFind": None}), records, T2, folds, self.seeds)

    def write(self):
        with self.path.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(self.rows[0]))
            w.writeheader()
            w.writerows(self.rows)

    def legacy(self):
        for fold in self.cert["folds"]:
            del fold["inner_splits"], fold["inner_split_source"]

    def test_exclude_only_missing_fold_seed_pairs_and_align_tracks(self):
        audit = support(self.cert, self.roster, self.seeds)
        self.assertEqual(audit["excluded_family_fold_seed"], [("B", 0, 101), ("C", 0, 101), ("C", 0, 103)])
        row = scores(self.data, self.roster, audit, self.seeds, self.models)["example"]
        self.assertEqual(audit["coverage_by_seed"]["101"]["retained_rows"], 6)
        self.assertEqual(audit["coverage_by_seed"]["103"]["retained_rows"], 7)
        self.assertAlmostEqual(row["t2_full45_hier"][0], (1 + 6 + 70) / 3)
        self.assertAlmostEqual(row["t2_supported_hier"][0], (1.5 + 3.5) / 2)
        self.assertAlmostEqual(row["t2_supported_macro"][0], 2.5)
        self.assertAlmostEqual(row["t1_supported_macro"][0], 5.0)

    def test_counts_only_are_not_proof(self):
        self.legacy()
        audit = support(self.cert, self.roster, self.seeds)
        row = scores(self.data, self.roster, audit, self.seeds, self.models)["example"]
        self.assertEqual(audit["status"], "unavailable")
        self.assertIsNone(audit["excluded_family_fold_seed"])
        self.assertIsNone(row["t2_supported_hier"])
        self.assertIsNone(row["t1_supported_macro"])
        self.assertIsNone(row["t2_supported_macro"])

    def test_explicit_replay_matches_exporter(self):
        manifest = support(self.cert, self.roster, self.seeds)
        self.legacy()
        self.assertEqual(manifest, support(self.cert, self.roster, self.seeds, replay=True))

    def test_missing_seed_rejected(self):
        self.cert["folds"][0]["inner_splits"].pop()
        with self.assertRaisesRegex(ValueError, "seed"):
            support(self.cert, self.roster, self.seeds, replay=True)

    def test_replay_mismatch_rejected(self):
        self.legacy()
        self.cert["folds"][0]["n_test_families_absent_from_fit_max_over_seeds"] = 0
        with self.assertRaisesRegex(ValueError, "contradicts"):
            support(self.cert, self.roster, self.seeds, replay=True)

    def test_bad_prediction_pairing_rejected(self):
        self.rows[-1]["family_id"] = "wrong"
        self.write()
        with self.assertRaisesRegex(ValueError, "metadata"):
            load_oof(self.path, self.seeds, self.models)

    def test_incomplete_oof_rejected(self):
        self.rows.pop()
        self.write()
        with self.assertRaisesRegex(ValueError, "Missing neural"):
            load_oof(self.path, self.seeds, self.models)

    def test_duplicated_oof_rejected(self):
        self.rows.append(self.rows[-1])
        self.write()
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            load_oof(self.path, self.seeds, self.models)

    def test_outer_assignment_mismatch_rejected(self):
        path = self.path.with_name("bad_roster.csv")
        path.write_text("track,fold,row_idx,row_id,family_id,cluster_id,outer_role\n"
                        f"{T2},0,0,0,B,0,dev_train_val\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Split assignment"):
            load_oof(self.path, self.seeds, self.models, split_csv=path)

    def test_archived_replay_excludes_missing_fitting_families(self):
        directory = Path(__file__).parent / "unblinded_out"
        diag = json.loads((directory / "diagnostics_summary.json").read_text())
        audit = diag["track2_support"]
        self.assertEqual(audit["status"], "available")
        self.assertEqual(audit["source"], "deterministic_protocol_replay")
        self.assertEqual(len(audit["excluded_family_fold_seed"]), 41)
        self.assertEqual(audit["n_families_supported_everywhere"], 37)
        self.assertEqual(audit["n_excluded_row_seed_pairs"], 2169)
        self.assertEqual(list(diag["track2_support"]["fold_max_missing_fit_families"].values()), [0, 2, 2, 1, 4])
        self.assertTrue(all(v["t2_supported_hier"] != v["t2_full45_hier"] for v in diag["track2_three_population"].values()))


if __name__ == "__main__":
    unittest.main()
