"""Run from the repo root with python3 -B solution/test_v5.py. No model required."""
import os
import unittest
from unittest.mock import patch

from test_v3 import MemoryCPU
from policy import Baseline
from runtime import Request, Session
from solution.impl import Implementation, Policy


PREFIX = "P" * 64
SUFFIX = "qrstu"


class FaultCPU(MemoryCPU):
    """A batch can return the right predictions but corrupt subsequent decoding."""

    def __init__(self, fault=None, width=2):
        super().__init__()
        self.fault, self.width = fault, width
        self.restore_fault = False
        self.end = len(PREFIX) + len(SUFFIX)
        self.change = None
        self.probes, self.batches, self.feeds, self.prefills = [], [], [], []

    def save_into(self, block):
        # Fully initialize the snapshot, even when the destination is reused.
        block[:] = bytes(len(block))
        super().save_into(block)

    def restore(self, block, pos):
        if self.restore_fault or (pos >= self.end and self.fault in ("guard", "both")):
            self.restore_fault = False
            self.state = [0] * pos
            raise RuntimeError("failed to restore the snapshot")
        super().restore(block, pos)

    def expected(self, pos):
        # Change one answer on a later turn to reject a real history draft.
        return 253 if pos - self.end + 1 == self.change else pos % 180 + 1

    def feed(self, ids, pos):
        if pos >= self.end:
            self.feeds.append((pos, tuple(ids)))
            if any(t != self.expected(pos + j) for j, t in enumerate(ids)):
                # Feeding even one rejected token poisons all future predictions.
                self.state[0] = 0
        else:
            self.prefills.append((pos, tuple(ids)))
        super().feed(ids, pos)
        if self.state[0] != ord("P"):
            return 254
        return self.expected(len(self.state))

    def predict_many(self, ids, pos):
        calls = self.probes if pos < self.end else self.batches
        calls.append((pos, tuple(ids)))
        predictions = super().predict_many(ids, pos)
        if len(ids) == self.width:
            if self.fault == "state":
                self.state[0] ^= 1
            elif self.fault == "first":
                return (252,) + predictions[1:]
            elif self.fault == "last":
                return predictions[:-1] + (252,)
            elif self.fault == "restore":
                self.restore_fault = True
            elif self.fault == "error" or (self.fault in ("decode", "both") and pos >= self.end):
                self.state[0] ^= 1
                raise RuntimeError("backend failed after advancing the sequence")
            elif self.fault == "length" and pos >= self.end:
                return predictions[:-1]
            elif self.fault == "invalid" and pos >= self.end:
                return predictions[:-1] + (-1,)
        return predictions


class SafetyTests(unittest.TestCase):
    def run_turns(self, cpu, mode="auto", budget=2**20, suffixes=(SUFFIX,) * 3,
                  change=None, before=None):
        settings = dict(F10_MODE="variable", F10_OPT="full", F10_DISABLE="none",
                        F10_ABLATE="none", F10_SAFETY=mode)
        with patch.dict(os.environ, **settings):
            session = Implementation(cpu, Policy(budget, 2))
            reference = Session(FaultCPU(), Baseline(0, 2))
            records = []
            for i, suffix in enumerate(suffixes):
                if before is not None:
                    before(i, cpu)
                cpu.end = reference.cpu.end = len(PREFIX) + len(suffix)
                cpu.change = reference.cpu.change = change if i == 1 else None
                req = Request(i, 1, i + 1, 12, PREFIX, suffix)
                actual, expected = [], []
                reference.infer(req, expected.append)
                hit = session.infer(req, actual.append)
                self.assertEqual(actual, expected, (mode, i, cpu.fault, cpu.width))
                self.assertFalse(cpu.state)
                self.assertEqual(hit, len(PREFIX) if i and session.blocks else 0)
                m = session.metrics
                self.assertEqual(m["safety"], mode)
                self.assertEqual(m["retained"], session.used)
                self.assertEqual(session.used, sum(m[field] for field in (
                    "prefix_bytes", "table_bytes", "gain_bytes", "buffer_bytes", "safety_bytes")))
                self.assertLessEqual(session.used, session.peak)
                self.assertLessEqual(session.peak, budget)
                self.assertEqual(m["proposed"], m["accepted"] + m["rejected"])
                self.assertEqual(m["mismatches"], m["restores"] + m["terminal_rejects"]
                                 + m["scalar_rejections"])
                records.append(m)
            # Includes the feeding of accepted tokens and any correction on rejection.
            self.assertTrue(all(len(ids) == 1 for _, ids in cpu.feeds), cpu.feeds)
            self.assertEqual(len(cpu.batches), sum(
                m["batches"] - m["scalar_batches"] + m["batch_errors"] for m in records))
            return records

    def test_state_fault_really_changes_the_next_step(self):
        broken, serial = FaultCPU("state"), FaultCPU()
        ids = (3, 4)
        for cpu in (broken, serial):
            cpu.feed(cpu.encode(PREFIX, True), 0)
        pos = len(PREFIX)
        self.assertEqual(broken.predict_many(ids, pos),
                         tuple(serial.feed([t], pos + j) for j, t in enumerate(ids)))
        self.assertNotEqual(broken.save(broken.size()), serial.save(serial.size()))
        self.assertNotEqual(broken.feed([5], pos + 2), serial.feed([5], pos + 2))

    def test_auto_checks_both_widths_once_and_uses_real_batches(self):
        cpu = FaultCPU()
        rows = self.run_turns(cpu)
        self.assertEqual(cpu.probes, [(len(PREFIX), tuple(map(ord, SUFFIX[:n]))) for n in (2, 3)])
        self.assertEqual(sum(m["probe_calls"] for m in rows), 1)
        self.assertEqual(sum(m["probe_widths"] for m in rows), 2)
        self.assertEqual(sum(m["probe_failures"] for m in rows), 0)
        self.assertEqual(rows[-1]["backend_state"], "ready")
        self.assertTrue(cpu.batches)
        self.assertGreater(sum(m["accepted"] for m in rows), 0)
        self.assertFalse(any(m["scalar_batches"] for m in rows))

    def test_failure_at_either_width_latches_scalar_before_decode(self):
        for fault in ("state", "first", "last", "error"):
            for width in (2, 3):
                with self.subTest(fault=fault, width=width):
                    cpu = FaultCPU(fault, width)
                    rows = self.run_turns(cpu)
                    self.assertEqual([len(ids) for _, ids in cpu.probes], list(range(2, width + 1)))
                    self.assertEqual(sum(m["probe_calls"] for m in rows), 1)
                    self.assertEqual(sum(m["probe_failures"] for m in rows), 1)
                    reason = next(m["probe_reason"] for m in rows if m["probe_failures"])
                    kind = "state" if fault == "state" else "prediction"
                    self.assertEqual(reason, "backend-error" if fault == "error" else f"{kind}-{width}")
                    self.assertEqual(rows[-1]["backend_state"], "serial")
                    self.assertFalse(cpu.batches)
                    self.assertGreater(sum(m["scalar_batches"] for m in rows), 0)

    def test_dirty_decode_exception_retries_the_same_candidate_serially(self):
        for fault in ("decode", "length", "invalid", "both"):
            with self.subTest(fault=fault):
                cpu = FaultCPU(fault, width=3)
                rows = self.run_turns(cpu)
                self.assertEqual(sum(m["probe_failures"] for m in rows), 0)
                self.assertEqual(sum(m["batch_errors"] for m in rows), 1)
                self.assertEqual(len(cpu.batches), 1)
                self.assertEqual(rows[-1]["backend_state"], "serial")
                self.assertEqual(rows[1]["probe_reason"],
                                 "guard-restore-error" if fault == "both" else "batch-error")

    def test_guard_restore_failure_replays_confirmed_history_at_original_boundary(self):
        for change in (5, 6):
            with self.subTest(change=change):
                cpu = FaultCPU("guard", width=3)
                rows = self.run_turns(cpu, change=change)
                self.assertEqual(rows[1]["probe_reason"], "guard-restore-error")
                self.assertEqual(rows[1]["restores"], 1)
                self.assertEqual(rows[2]["backend_state"], "serial")
                self.assertEqual(len(cpu.batches), 1)
                self.assertEqual(cpu.prefills[-3:-1], [
                    (0, tuple(map(ord, PREFIX))), (len(PREFIX), tuple(map(ord, SUFFIX)))])

    def test_restore_exception_rebuilds_the_prefix(self):
        cpu = FaultCPU("restore", width=3)
        rows = self.run_turns(cpu)
        self.assertIn("restore-error", [m["probe_reason"] for m in rows])
        self.assertFalse(cpu.batches)
        self.assertEqual(rows[-1]["backend_state"], "serial")

    def test_serial_never_uses_batch_api(self):
        cpu = FaultCPU("error")
        rows = self.run_turns(cpu, "serial")
        self.assertFalse(cpu.probes or cpu.batches)
        self.assertTrue(all(m["backend_state"] == "serial" and not m["probe_calls"] for m in rows))
        self.assertGreater(sum(m["scalar_batches"] for m in rows), 0)

    def test_recheck_detects_a_later_backend_change(self):
        def fail_late(turn, cpu):
            if turn == 2:
                cpu.fault = "state"

        cpu = FaultCPU(width=3)
        rows = self.run_turns(cpu, "recheck", before=fail_late)
        self.assertEqual(rows[1]["backend_state"], "ready")
        self.assertEqual(rows[2]["backend_state"], "serial")
        self.assertEqual(rows[2]["probe_failures"], 1)
        self.assertEqual(rows[2]["scalar_batches"], rows[2]["batches"])
        self.assertEqual([m["probe_calls"] for m in rows[1:]], [1, 1])

    def test_no_cache_or_no_probe_space(self):
        for budget in (0, 31000, 80000):
            with self.subTest(budget=budget):
                cpu = FaultCPU("state")
                rows = self.run_turns(cpu, budget=budget)
                self.assertFalse(cpu.batches)
                self.assertNotEqual(rows[-1]["backend_state"], "ready")
                if budget == 0:
                    self.assertFalse(cpu.probes)
                    self.assertTrue(all(m["retained"] == 0 for m in rows))
                elif budget == 80000:
                    self.assertIn("space", [m["probe_reason"] for m in rows])
                    self.assertTrue(all(m["prefix_bytes"] == len(PREFIX) * 1000 for m in rows))

    def test_short_suffix_does_not_enable_unchecked_batches(self):
        cpu = FaultCPU()
        rows = self.run_turns(cpu, suffixes=("qr", "qr", SUFFIX))
        self.assertFalse(any(m["probe_calls"] for m in rows[:2]))
        self.assertEqual(rows[1]["batches"], rows[1]["scalar_batches"])
        self.assertEqual(rows[2]["backend_state"], "ready")

    def test_reject_first_or_second_without_multitoken_replay(self):
        # The first repeated turn proposes two candidates after four matching tokens.
        for mode in ("auto", "serial"):
            for output_index in (5, 6):
                with self.subTest(mode=mode, output_index=output_index):
                    cpu = FaultCPU()
                    m = self.run_turns(cpu, mode, suffixes=(SUFFIX, SUFFIX), change=output_index)[1]
                    self.assertEqual(m["mismatches"], 1)
                    if mode == "auto":
                        self.assertEqual(m["restores"], 1)
                        self.assertGreaterEqual(m["recovery_steps"], output_index - 4)
                    else:
                        self.assertEqual(m["scalar_rejections"], 1)
                        self.assertEqual((m["restores"], m["recovery_steps"]), (0, 0))


if __name__ == "__main__":
    unittest.main()
