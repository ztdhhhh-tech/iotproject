"""Regression tests for the capacity and supplementary-run checks. No model needed."""
import contextlib
import hashlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from analyze import V6_COUNTS, check_rollback, check_safety, experiment_size, paired_rows, read_run, skip_v5
from check_portability import audit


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

    def test_v5_skip_is_explicit(self):
        marker = self.root / "skip-v5.txt"
        self.assertEqual(skip_v5(self.root), "")
        marker.touch()
        with self.assertRaisesRegex(ValueError, "reason"):
            skip_v5(self.root)
        marker.write_text("unsafe backend\n", encoding="utf-8")
        self.assertEqual(skip_v5(self.root), "unsafe backend")
        (self.root / "v5-4S.json").touch()
        with self.assertRaisesRegex(ValueError, "conflicts"):
            skip_v5(self.root)

    @staticmethod
    def sample():
        m = dict(safety="auto", backend_state="serial", probe_calls=1, probe_failures=1,
                 probe_widths=1, probe_reason="state", probe_ns=12, probe_peak=120,
                 safety_bytes=60, scalar_batches=2, scalar_rejections=1, batches=2,
                 recovery_steps=0, batch_errors=0, branch_mode="full", plain=0,
                 scalar_feed_ns=100, tail_ns=0)
        m.update(dict.fromkeys(V6_COUNTS, 0))
        return m

    def test_failed_probe_disallows_unverified_batch(self):
        m = self.sample()
        check_safety(m, "on", "test")
        with self.assertRaisesRegex(ValueError, "unverified batch"):
            check_safety(dict(m, scalar_batches=1, terminal_batches=1), "on", "test")
        with self.assertRaisesRegex(ValueError, "original V5"):
            check_safety(m, "v5", "test")
        with self.assertRaisesRegex(ValueError, "safety mode"):
            check_safety(m, "audit", "test")
        with self.assertRaisesRegex(ValueError, "forced serial"):
            check_safety(dict(m, safety="serial"), "serial", "test")
        with self.assertRaisesRegex(ValueError, "probe accounting"):
            check_safety(dict(m, probe_widths=3), "on", "test")
        with self.assertRaisesRegex(ValueError, "serial fallback reopened"):
            check_safety(m, "on", "test", previous="serial")

    def test_v5_requires_both_widths_and_legacy_metrics(self):
        drop = V6_COUNTS + ("branch_mode", "plain")
        v5 = {k: v for k, v in self.sample().items() if k not in drop}
        ready = dict(v5, probe_failures=0, backend_state="ready", probe_reason="passed")
        check_safety(v5, "v5", "test")
        with self.assertRaisesRegex(ValueError, "missing V5 qualification"):
            check_safety(ready, "v5", "test")
        check_safety(dict(ready, probe_widths=2), "v5", "test")
        with self.assertRaisesRegex(ValueError, "incorrect V6 control"):
            check_safety(v5, "on", "test")

    def test_v6_terminal_and_audit_accounting(self):
        ready = dict(self.sample(), probe_failures=0, backend_state="ready",
                     probe_reason="passed", probe_calls=2, probe_widths=2,
                     probe_passes=2, scalar_rejections=0)
        check_safety(ready, "on", "test")
        check_safety(dict(ready, safety="audit"), "audit", "test")
        check_safety(dict(ready, branch_mode="half"), "half", "test")
        for name in ("plain2", "plainvar"):
            check_safety(dict(ready, plain=1), name, "test")
            with self.assertRaisesRegex(ValueError, "incorrect V6 control"):
                check_safety(ready, name, "test")
        completed = dict(ready, terminal_batches=1, batches=3)
        check_safety(completed, "on", "test")
        with self.assertRaisesRegex(ValueError, "terminal accounting"):
            check_safety(dict(ready, terminal_batches=2, batches=4), "on", "test")
        with self.assertRaisesRegex(ValueError, "unexpected terminal batch"):
            check_safety(dict(completed, safety="audit"), "audit", "test")
        with self.assertRaisesRegex(ValueError, "missing decode qualification"):
            check_safety(dict(completed, probe_passes=0), "on", "test")

    def test_portability_coverage_enforcement(self):
        raw = b"scope fixture"
        (self.root / "input.jsonl").write_bytes(raw)
        ref = {"sha256": hashlib.sha256(raw).hexdigest(), "summary": {"n": 3, "budget": 0}}
        (self.root / "reference.json").write_text(json.dumps(ref), encoding="utf-8")
        none = dict(self.sample(), id=0, tokens=12, budget="2S", proposed=0, accepted=0,
                    rejected=0, peak=150, reused=0, backend_state="pending", batches=0,
                    scalar_batches=0, scalar_rejections=0, probe_calls=0, probe_widths=0,
                    probe_failures=0, probe_reason="")
        hit = dict(none, id=1, proposed=2, accepted=2, batches=1, scalar_batches=1,
                   probe_calls=1, probe_widths=1, probe_failures=1, probe_reason="state",
                   backend_state="serial")
        def run(folder, ref, mode, k, *, size):
            return [none, hit] if k == 2 else [none]
        warnings = io.StringIO()
        with patch("check_portability.trace", return_value=raw), \
                patch("check_portability.read_run", side_effect=run), \
                contextlib.redirect_stderr(warnings), contextlib.redirect_stdout(io.StringIO()):
            audit(self.root, 100)
            self.assertIn("INCONCLUSIVE: 4S", warnings.getvalue())
            for kw in (dict(require_drafts=True), dict(require_probe=True),
                       dict(expect_state="serial")):
                with self.subTest(options=kw), self.assertRaisesRegex(ValueError, "4S"):
                    audit(self.root, 100, **kw)
            with patch("check_portability.read_run", return_value=[none, hit]):
                audit(self.root, 100, require_drafts=True, require_probe=True, expect_state="serial")
                with self.assertRaisesRegex(ValueError, "expected ready"):
                    audit(self.root, 100, expect_state="ready")

    def test_v6_rollback_disallows_continuation(self):
        m = dict(terminal_batches=1, scalar_rejections=1, mismatches=1, recovery_outputs=0,
                 scalar_feed_calls=4, serial_steps=2, generated=10, tail_calls=1, tail_retries=0,
                 witness_missing=0, witness_checked=1, witness_rejected=0, witness_matched=1,
                 recovery_steps=0, replay_tokens=0, restores=0, terminal_rejects=0,
                 guard_restore_ns=10, recovery_feed_ns=8, recovery_ns=18,
                 buffer_bytes=64, prefix_bytes=40, table_bytes=30, gain_bytes=10,
                 safety_bytes=20, retained=164)
        check_rollback(m, "test")
        for field in ("restores", "recovery_steps", "terminal_rejects", "recovery_outputs",
                      "replay_tokens", "guard_restore_ns", "mismatches", "safety_bytes"):
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "rollback"):
                check_rollback(dict(m, **{field: m[field] + 1}), "test")

        for field in ("serial_steps", "scalar_feed_calls", "generated"):
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "decode steps"):
                check_rollback(dict(m, **{field: m[field] + 1}), "test")
        for field in ("tail_calls", "tail_retries", "witness_checked", "witness_matched", "witness_rejected"):
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "witness accounting"):
                check_rollback(dict(m, **{field: m[field] + 1}), "test")
        retry = dict(m, terminal_batches=0, scalar_feed_calls=7, tail_retries=1,
                     witness_rejected=1, witness_matched=0)
        check_rollback(retry, "test")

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
                        scalar_batches=0, batch_verifications=1, probe_ms=.1, probe_calls=1,
                        probe_passes=1, probe_skips=0, terminal_batches=1,
                        late_switch=0, fork_switch=0, tail_retries=0,
                        witness_missing=0, witness_checked=1, witness_rejected=0, witness_matched=1)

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
