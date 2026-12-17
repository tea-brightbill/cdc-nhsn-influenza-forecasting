import csv
from datetime import date
import io
from pathlib import Path
import tempfile
import unittest

from src.demo import ROOT, WEEK, load_fixture, render, saturday, score


class SyntheticDemoTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fixture = load_fixture(ROOT / "data" / "synthetic_weekly.csv")
        cls.origin = date(2026, 3, 7)

    def test_known_grid_and_numbers(self):
        rows = list(csv.DictReader(io.StringIO(render(ROOT / "config/sample.json").decode())))
        self.assertEqual(len(rows), 12)
        for row in rows:
            self.assertEqual(row["split"], "SYNTHETIC")
            self.assertEqual((row["planned"], row["matched"]), ("6", "6"))
            offset = 0 if row["model"] == "persistence" else 1.5
            steps = int(row["lag"]) + int(row["horizon"]) + offset
            self.assertAlmostEqual(float(row["mae"]), 2.5 * steps, places=6)
            self.assertAlmostEqual(float(row["rmse"]), (6.5 ** 0.5) * steps, places=5)
            self.assertAlmostEqual(float(row["bias"]), -2.5 * steps, places=6)

    def test_missing_lag_removes_case_from_both_models(self):
        fixture = dict(self.fixture)
        del fixture["SYN-A", self.origin - 2 * WEEK]
        rows = score(fixture, [self.origin], [1], [1])
        self.assertEqual([(r[4], r[5]) for r in rows], [(2, 1), (2, 1)])

    def test_between_cutoff_and_origin_is_not_used(self):
        fixture = dict(self.fixture)
        fixture["SYN-A", self.origin] = 999999
        self.assertEqual(score(fixture, [self.origin], [1], [1]),
                         score(self.fixture, [self.origin], [1], [1]))

    def test_empty_support_has_blank_metrics(self):
        rows = score({}, [self.origin], [1], [1])
        self.assertTrue(all(row[4:] == (2, 0, "", "", "") for row in rows))

    def test_reject_duplicate_or_real_geography(self):
        cases = [
            "SYN-A,2026-01-03,1\nSYN-A,2026-01-03,2\n",
            "CA,2026-01-03,1\n",
        ]
        for contents in cases:
            with self.subTest(contents=contents), tempfile.TemporaryDirectory() as temp:
                p = Path(temp) / "fixture.csv"
                p.write_text("jurisdiction,week_end,admissions\n" + contents)
                with self.assertRaises(ValueError):
                    load_fixture(p)

    def test_reject_non_saturday(self):
        with self.assertRaises(ValueError):
            saturday("2026-01-04")


if __name__ == "__main__":
    unittest.main()
