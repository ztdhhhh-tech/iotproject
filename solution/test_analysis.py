"""Regression tests for the capacity and supplementary-run checks. No model needed."""
import json
import tempfile
import unittest
from pathlib import Path

from analyze import experiment_size, paired_rows, read_run


class AnalysisTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.ref = {"summary": {"largest": 0}, "sha256": "test"}
        self.write_budget(200)

    def write_budget(self, n):
        (self.root / "on-2S.json").write_text(
            json.dumps({"summary": {"budget": n}}), encoding="utf-8")

    def test_size_with_and_without_probe(self):
        self.assertEqual(experiment_size(self.root, self.ref), 100)
        self.assertEqual(experiment_size(self.root, self.ref, 100), 100)
        with self.assertRaisesRegex(ValueError, "expected S"):
            experiment_size(self.root, self.ref, 120)
        self.ref["summary"]["largest"] = 100
        self.assertEqual(experiment_size(self.root, self.ref), 100)
        self.ref["summary"]["largest"] = 101
        with self.assertRaisesRegex(ValueError, "calibration"):
            experiment_size(self.root, self.ref)

    def test_invalid_budget(self):
        for budget in (0, -2, 201, 200.0, True):
            with self.subTest(budget=budget):
                self.write_budget(budget)
                with self.assertRaisesRegex(ValueError, "positive even"):
                    experiment_size(self.root, self.ref)

    def test_bad_4s_budget(self):
        row = {"summary": {"verified": True, "budget": 402, "peak": 1},
               "sha256": "test", "records": {}}
        (self.root / "off-4S.json").write_text(json.dumps(row), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "budget off-4S"):
            read_run(self.root, self.ref, "off", 4)

    def test_reverse_optional_but_not_partial(self):
        self.assertEqual(paired_rows(self.root, self.ref, 100, {}), [])
        (self.root / "reverse").mkdir()
        with self.assertRaisesRegex(ValueError, "incomplete reverse pair"):
            paired_rows(self.root, self.ref, 100, {})

    def test_reverse_cannot_redefine_size(self):
        reverse = self.root / "reverse"
        reverse.mkdir()
        row = {"summary": {"verified": True, "budget": 202, "peak": 1},
               "sha256": "test", "records": {}}
        (reverse / "on-2S.json").write_text(json.dumps(row), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "budget on-2S"):
            read_run(reverse, self.ref, "on", 2,
                     size=experiment_size(self.root, self.ref))


if __name__ == "__main__":
    unittest.main()
