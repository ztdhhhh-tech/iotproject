"""V5 fault fixtures and regressions adapted to the V6 decode-time checks."""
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


class Scenario:
    def run_turns(self, cpu, mode="auto", budget=2**20, suffixes=(SUFFIX,)*3, limit=12,
                  change=None, before=None, disable="none", reference_cpu=None):
        settings = dict(F10_MODE="variable", F10_OPT="full", F10_DISABLE=disable,
                        F10_ABLATE="none", F10_SAFETY=mode, F10_BRANCH="full", F10_PLAIN="0")
        with patch.dict(os.environ, **settings):
            session = Implementation(cpu, Policy(budget, 2))
            reference = Session(reference_cpu or FaultCPU(), Baseline(0, 2))
            records = []
            for i, suffix in enumerate(suffixes):
                if before is not None:
                    before(i, cpu)
                cpu.end = reference.cpu.end = len(PREFIX) + len(suffix)
                cpu.change = reference.cpu.change = change if i == 1 else None
                req = Request(i, 1, i + 1, limit, PREFIX, suffix)
                actual, expected = [], []
                reference.infer(req, expected.append)
                calls = len(cpu.batches)
                hit = session.infer(req, actual.append)
                self.assertEqual(actual, expected, (mode, i, cpu.fault, cpu.width))
                self.assertFalse(cpu.state)
                self.assertFalse(cpu.probes, "no V6 probe is allowed during prefill")
                self.assertIn(hit, (0, len(PREFIX)))
                m = session.metrics
                self.assertEqual(m["safety"], mode)
                self.assertEqual(m["retained"], session.used)
                self.assertEqual(session.used, sum(m[field] for field in (
                    "prefix_bytes", "table_bytes", "gain_bytes", "buffer_bytes", "safety_bytes")))
                self.assertEqual(m["prefix_bytes"], sum(map(len, session.blocks.values())))
                self.assertEqual(set(session.blocks), set(session.policy.sizes))
                self.assertLessEqual(session.used, session.peak)
                self.assertLessEqual(session.peak, budget)
                self.assertEqual(m["proposed"], m["accepted"] + m["rejected"])
                self.assertEqual(m["mismatches"] + m["discarded"], m["rejected"])
                self.assertEqual(m["mismatches"], m["scalar_rejections"])
                self.assertEqual(m["batches"], m["terminal_batches"] + m["scalar_batches"])
                self.assertEqual(m["witness_checked"], m["witness_matched"] + m["witness_rejected"])
                self.assertEqual(m["witness_matched"], m["terminal_batches"])
                self.assertEqual(m["witness_rejected"], m["tail_retries"])
                self.assertEqual(m["generated"], len(actual))
                self.assertEqual(1 + m["accepted"] + m["mismatches"] +
                                 m["serial_steps"] + m["bonuses"], len(actual))
                self.assertLessEqual(m["terminal_batches"], 1)
                self.assertEqual(m["recovery_outputs"], 0)
                if m["terminal_batches"]:
                    pos, ids = cpu.batches[-1]
                    self.assertEqual(pos + len(ids), cpu.end + limit - 1)
                records.append(dict(m, hit=hit, calls=cpu.batches[calls:]))
            self.assertTrue(all(len(ids) == 1 for _, ids in cpu.feeds), cpu.feeds)
            return records


class SafetyTests(Scenario, unittest.TestCase):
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

    def test_auto_waits_for_a_real_candidate(self):
        cpu = FaultCPU()
        rows = self.run_turns(cpu)
        self.assertEqual([r["hit"] for r in rows], [0, len(PREFIX), len(PREFIX)])
        self.assertFalse(rows[0]["calls"])
        self.assertEqual(rows[0]["probe_calls"], 0)
        self.assertEqual(rows[0]["probe_ns"], 0)
        self.assertEqual(sum(m["probe_calls"] for m in rows), 1)
        self.assertEqual(sum(m["probe_passes"] for m in rows), 1)
        self.assertEqual(sum(m["probe_failures"] for m in rows), 0)
        self.assertEqual(rows[-1]["backend_state"], "ready")
        pos, ids = rows[1]["calls"][0]
        self.assertEqual(pos, cpu.end + 3)
        self.assertEqual(ids, tuple(cpu.expected(pos + i) for i in range(3)))
        self.assertGreater(rows[1]["accepted"], 0)
        self.assertGreater(rows[1]["scalar_batches"], 0)

    def test_prediction_or_state_mismatch_disables_batching(self):
        for fault in ("state", "first", "last"):
            with self.subTest(fault=fault):
                cpu = FaultCPU(fault, 3)
                rows = self.run_turns(cpu)
                self.assertEqual(len(cpu.batches), 1)
                self.assertEqual(rows[1]["probe_failures"], 1)
                self.assertEqual(rows[1]["probe_passes"], 0)
                self.assertTrue(rows[1]["probe_reason"])
                self.assertEqual(rows[-1]["backend_state"], "serial")
                self.assertFalse(rows[-1]["calls"])
                self.assertTrue(all(m["scalar_batches"] == m["batches"] for m in rows))
                self.assertGreater(sum(m["accepted"] for m in rows), 0)

    def test_dirty_decode_exception_or_malformed_predictions(self):
        for fault in ("decode", "error", "length", "invalid", "both"):
            with self.subTest(fault=fault):
                cpu = FaultCPU(fault, 3)
                rows = self.run_turns(cpu)
                self.assertEqual(len(cpu.batches), 1)
                self.assertEqual(rows[-1]["backend_state"], "serial")
                self.assertEqual(rows[1]["batch_errors"], 1)
                self.assertEqual(rows[1]["guard_restore_errors"], int(fault == "both"))
                self.assertFalse(rows[-1]["calls"])

    def test_restore_exception_rebuilds_at_original_boundary(self):
        for fault in ("restore", "guard"):
            for change in (None, 5, 6):
                with self.subTest(fault=fault, change=change):
                    cpu = FaultCPU(fault, 3)
                    rows = self.run_turns(cpu, change=change, suffixes=(SUFFIX,)*2)
                    self.assertEqual(rows[1]["guard_restore_errors"], 1)
                    self.assertEqual(rows[1]["backend_state"], "serial")
                    self.assertEqual(cpu.prefills[-2:], [
                        (0, tuple(map(ord, PREFIX))), (len(PREFIX), tuple(map(ord, SUFFIX)))])

    def test_serial_never_uses_batch_api(self):
        cpu = FaultCPU("error", 3)
        rows = self.run_turns(cpu, "serial")
        self.assertFalse(cpu.probes or cpu.batches)
        self.assertTrue(all(m["backend_state"] == "serial" and not m["probe_calls"] for m in rows))
        self.assertTrue(all(m["buffer_bytes"] == 0 for m in rows))
        self.assertGreater(sum(m["scalar_batches"] for m in rows), 0)

    def test_audit_detects_a_later_state_change(self):
        def fail_late(turn, cpu):
            if turn == 2:
                cpu.fault = "state"

        cpu = FaultCPU(width=3)
        rows = self.run_turns(cpu, "audit", before=fail_late)
        self.assertGreater(rows[1]["probe_passes"], 0)
        self.assertEqual(rows[2]["backend_state"], "serial")
        self.assertEqual(rows[2]["probe_failures"], 1)
        self.assertTrue(all(not m["terminal_batches"] for m in rows))

    def test_no_cache_or_no_probe_space(self):
        for budget in (0, 31000, 80000):
            with self.subTest(budget=budget):
                cpu = FaultCPU("state", 3)
                rows = self.run_turns(cpu, budget=budget)
                self.assertFalse(cpu.batches)
                self.assertNotEqual(rows[-1]["backend_state"], "ready")
                if budget == 0:
                    self.assertTrue(all(m["retained"] == 0 for m in rows))
                elif budget == 80000:
                    self.assertTrue(all(m["prefix_bytes"] == len(PREFIX) * 1000 for m in rows))
                    self.assertGreater(sum(m["probe_skips"] for m in rows), 0)

    def test_short_suffix_cannot_bypass_qualification(self):
        cpu = FaultCPU("state", 3)
        rows = self.run_turns(cpu, suffixes=("q",)*3)
        self.assertEqual(rows[1]["backend_state"], "serial")
        self.assertEqual(rows[1]["probe_failures"], 1)
        self.assertFalse(rows[2]["calls"])

    def test_reject_first_or_second_without_multitoken_replay(self):
        # Repeating one turn makes a real two-token draft after the fourth output.
        for mode in ("auto", "serial", "audit"):
            for output_index in (5, 6):
                with self.subTest(mode=mode, output_index=output_index):
                    cpu = FaultCPU()
                    m = self.run_turns(cpu, mode, suffixes=(SUFFIX, SUFFIX), change=output_index)[1]
                    self.assertEqual(m["mismatches"], 1)
                    self.assertEqual(m["scalar_rejections"], 1)
                    self.assertEqual(m["rejected"], 7 - output_index)
                    self.assertEqual(m["recovery_steps"], 0)


if __name__ == "__main__":
    unittest.main()
