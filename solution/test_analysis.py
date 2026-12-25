"""Regression tests for the capacity and supplementary-run checks. No model needed."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from analyze import check_rollback, check_safety, experiment_size, paired_rows, read_run, skip_v4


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

    def test_v4_skip_is_explicit(self):
        marker = self.root / "skip-v4.txt"
        self.assertEqual(skip_v4(self.root), "")
        marker.touch()
        with self.assertRaisesRegex(ValueError, "reason"):
            skip_v4(self.root)
        marker.write_text("unsafe backend\n", encoding="utf-8")
        self.assertEqual(skip_v4(self.root), "unsafe backend")
        (self.root / "v4-4S.json").touch()
        with self.assertRaisesRegex(ValueError, "conflicts"):
            skip_v4(self.root)

    def test_failed_probe_disallows_unverified_batch(self):
        m = dict(safety="auto", backend_state="serial", probe_calls=1, probe_failures=1,
                 probe_widths=1, probe_reason="state", probe_ns=12, probe_peak=120,
                 safety_bytes=60, scalar_batches=2, scalar_rejections=1, batches=2,
                 recovery_steps=0, batch_errors=0)
        check_safety(m, "on", "test")
        check_safety({}, "v4", "test")
        with self.assertRaisesRegex(ValueError, "unverified batch"):
            check_safety(dict(m, scalar_batches=1), "on", "test")
        with self.assertRaisesRegex(ValueError, "original V4"):
            check_safety(m, "v4", "test")
        with self.assertRaisesRegex(ValueError, "V5 control"):
            check_safety(m, "recheck", "test")
        with self.assertRaisesRegex(ValueError, "forced serial"):
            check_safety(dict(m, safety="serial"), "serial", "test")
        with self.assertRaisesRegex(ValueError, "probe accounting"):
            check_safety(dict(m, probe_widths=3), "on", "test")
        ready = dict(m, probe_failures=0, backend_state="ready", scalar_batches=0,
                     scalar_rejections=0, probe_reason="passed")
        with self.assertRaisesRegex(ValueError, "missing qualification"):
            check_safety(ready, "on", "test")
        with self.assertRaisesRegex(ValueError, "serial fallback reopened"):
            check_safety(dict(ready, probe_widths=2), "on", "test", previous="serial")

    def test_scalar_retry_includes_guard_and_safety_bytes(self):
        m = dict(buffer_allocs=1, buffer_hits=1, scalar_batches=2, batches=3,
                 batch_errors=1, restores=1, terminal_rejects=0, scalar_rejections=1,
                 mismatches=2, recovery_outputs=1, recovery_steps=3, replay_tokens=2, guard_restore_ns=10,
                 recovery_feed_ns=8, recovery_ns=18, buffer_bytes=64, prefix_bytes=40,
                 table_bytes=30, gain_bytes=10, safety_bytes=20, retained=164)
        check_rollback(m, "test")
        with self.assertRaisesRegex(ValueError, "recovery steps"):
            check_rollback(dict(m, recovery_steps=1), "test")
        for field in ("safety_bytes", "scalar_rejections", "batch_errors"):
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "rollback"):
                check_rollback(dict(m, **{field: 0}), "test")

    def test_median_of_three_ratios_per_capacity(self):
        # The median of ratios differs from the ratio of medians here.
        def run(t):
            return dict(total_s=t, decode_ms=1, peak_bytes=10, safety="auto",
                        backend_state="ready", probe_failures=0, batch_errors=0,
                        scalar_batches=0, batch_verifications=1)

        def read(folder, ref, mode, k, *, size):
            self.assertIs(ref, self.ref)
            self.assertEqual(size, 100)
            off, on = (8, 2) if folder.name == "reverse" else (3, 6)
            return run(off if mode == "off" else on)

        standard = {"off": run(10), "on": run(5)}
        for folder in ("reverse", "pair-3"):
            sub = self.root / folder
            sub.mkdir()
            for k in (2, 4):
                for mode in ("on", "off"):
                    for tail in (".json", "-phases.json"):
                        (sub / f"{mode}-{k}S{tail}").touch()
        with patch("analyze.read_run", side_effect=read), \
                patch("analyze.aggregate", side_effect=lambda seq, name: seq):
            for k in (2, 4):
                pairs = paired_rows(self.root, self.ref, 100, standard, k)
                self.assertEqual([r["order"] for r in pairs], ["off-on", "on-off", "off-on"])
                self.assertEqual([r["off_over_on"] for r in pairs], [2, 4, 0.5])
                self.assertEqual({r["median_off_over_on"] for r in pairs}, {2})
                self.assertEqual({r["budget"] for r in pairs}, {f"{k}S"})


if __name__ == "__main__":
    unittest.main()
