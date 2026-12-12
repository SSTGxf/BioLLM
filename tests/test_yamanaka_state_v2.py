import csv
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import yamanaka_state_v2 as v


class ResearchEngineTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.input = self.root / "toy.csv"
        v.fixture(self.input)

    def tearDown(self):
        self.tmp.cleanup()

    def audit(self):
        return {"input_sha256": v.digest(self.input), "seed": 42,
                "holdout_study": None, **{k: True for k in v.AUDIT_FIELDS},
                **{k: "synthetic test only" for k in (
                    "source_reference", "qc_notes", "confounder_notes",
                    "evaluation_plan")}}

    def test_split_and_study_holdout(self):
        data, splits, report = v.preflight(self.input, holdout="toy_b", synthetic=True)
        _, _, donor, study, _, _ = data
        train, cal, test = map(set, splits)
        self.assertFalse(train & cal or train & test or cal & test)
        self.assertEqual(test, set(donor[study == "toy_b"]))
        self.assertEqual(sum(report["split_counts"].values()), 90)

    def test_audit_is_mandatory_and_locked(self):
        with self.assertRaises(ValueError):
            v.preflight(self.input)
        audit = self.audit()
        v.preflight(self.input, audit=audit)
        with self.assertRaises(ValueError):
            v.preflight(self.input, seed=43, audit=audit)
        audit["donor_overlap_checked"] = False
        with self.assertRaises(ValueError):
            v.preflight(self.input, audit=audit)
        audit = self.audit()
        with self.input.open("a") as f:
            f.write("\n")
        with self.assertRaises(ValueError):
            v.preflight(self.input, audit=audit)

    def test_duplicate_and_malformed_input(self):
        rows = list(csv.reader(self.input.read_text().splitlines()))
        for bad in (rows + [rows[1]], rows + [rows[1] + ["extra"]],
                    [rows[0], rows[1][:-1]]):
            path = self.root / "bad.csv"
            with path.open("w", newline="") as f:
                csv.writer(f).writerows(bad)
            with self.assertRaises(ValueError):
                v.strict_table(path)
        rows[1][-1] = "nan"
        with path.open("w", newline="") as f:
            csv.writer(f).writerows(rows)
        with self.assertRaises(ValueError):
            v.strict_table(path)

    def test_train_only_feature_selection(self):
        x = np.array([[0., 2., 1.], [1., 2., 0.], [2., 2., 1.],
                      [3., 2., 0.]])
        y = np.arange(4.)
        sel = v.SelectGenes(k=1).fit(x, y)
        self.assertEqual(sel.indices_.tolist(), [0])
        sel.transform(np.array([[999., 0., -100.]]))
        self.assertEqual(sel.indices_.tolist(), [0])

    def test_donor_permutation_keeps_cell_labels_aligned(self):
        donor = np.array(["a", "a", "b", "b", "c", "c"])
        age = np.array([20., 20., 50., 50., 70., 70.])
        p = v.permute_donor_ages(donor, age, 4)
        self.assertTrue(np.array_equal(p[::2], p[1::2]))
        self.assertEqual(sorted(p), sorted(age))

    def test_conformal_small_cohort(self):
        self.assertIsNone(v.conformal([1, 2, 3]))
        self.assertEqual(v.conformal(list(range(1, 10))), 9)

    def test_training_reproducibility_checkpoint_and_control(self):
        a = v.run(self.input, self.root / "a", synthetic=True, permutations=1)
        b = v.run(self.input, self.root / "b", synthetic=True, permutations=1)
        self.assertEqual(a["selection"], b["selection"])
        self.assertAlmostEqual(a["test_donor_macro_mae"], b["test_donor_macro_mae"], places=9)
        self.assertLess(a["test_donor_macro_mae"], .5 * a["test_donor_macro_baseline_mae"])
        self.assertEqual(a["test_rows_total"], a["test_rows_scored"])
        self.assertTrue(a["checkpoint_reload_verified"])
        self.assertEqual(v.verify(self.root / "a", self.input)["status"], "verified")
        # A separate interpreter must be able to restore the checkpoint.
        cmd = [sys.executable, str(ROOT / "src" / "yamanaka_state_v2.py"),
               "verify", "--run", str(self.root / "a"), "--input", str(self.input)]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
        self.assertEqual(json.loads(proc.stdout)["status"], "verified")
        with self.assertRaises(FileExistsError):
            v.run(self.input, self.root / "a", synthetic=True)
        neg = self.root / "negative.csv"
        v.fixture(neg, shuffled=True)
        r = v.run(neg, self.root / "neg", synthetic=True, permutations=0)
        # Engineering fixture tolerance, not a universal biological threshold.
        self.assertGreater(r["test_donor_macro_mae"], .75 * r["test_donor_macro_baseline_mae"])
        self.assertGreater(r["test_donor_macro_mae"], a["test_donor_macro_mae"])
        ckpt = self.root / "a" / "models.joblib"
        with ckpt.open("ab") as f:
            f.write(b"tampered")
        with self.assertRaises(ValueError):
            v.verify(self.root / "a", self.input)

    def test_outer_test_outcomes_cannot_change_selection(self):
        _, (_, _, test), _ = v.preflight(self.input, synthetic=True)
        rows = list(csv.reader(self.input.read_text().splitlines()))
        for row in rows[1:]:
            if row[0] in set(test):
                row[2] = str(110 - float(row[2]))
        altered = self.root / "altered.csv"
        with altered.open("w", newline="") as f:
            csv.writer(f).writerows(rows)
        a = v.run(self.input, self.root / "orig", synthetic=True, permutations=0)
        b = v.run(altered, self.root / "changed", synthetic=True, permutations=0)
        self.assertEqual(a["selection"], b["selection"])
        self.assertNotEqual(a["test_donor_macro_mae"], b["test_donor_macro_mae"])


if __name__ == "__main__":
    unittest.main()
