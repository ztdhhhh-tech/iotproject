"""Decode-state and prefix regression tests. Run python3 -B solution/test_v6.py."""
import os
import unittest
from unittest.mock import patch

from test_v3 import MemoryCPU
from test_v5 import FaultCPU, PREFIX, SUFFIX, Scenario
from policy import Baseline
from runtime import Request, Session
from solution.impl import Implementation, Policy


class SilentDecodeDrift(FaultCPU):
    """The V5 counterexample. Prefill and the immediate logits are always correct."""

    def predict_many(self, ids, pos):
        predictions = super().predict_many(ids, pos)
        if pos >= self.end and len(ids) == 3:
            self.state[0] ^= 1
        return predictions


class LateDrift(FaultCPU):
    """The first real measurement passes; subsequent batch states silently drift."""

    def predict_many(self, ids, pos):
        predictions = super().predict_many(ids, pos)
        if len(self.batches) > 1:
            self.state[0] ^= 1
        return predictions


class RestoreOffline(FaultCPU):
    def restore(self, block, pos):
        self.state = [0] * pos
        raise RuntimeError("persistent snapshot restore failure")


class GuardWriteOffline(FaultCPU):
    def save_into(self, block):
        if len(self.state) >= self.end:
            block[0] = 0
            raise RuntimeError("cannot write decoder guard")
        super().save_into(block)


class PrefixWriteOffline(FaultCPU):
    def save_into(self, block):
        if len(self.state) < self.end:
            block[0] = 0
            raise RuntimeError("cannot serialize prefix")
        super().save_into(block)


class DirtyWrite(FaultCPU):
    """Fail on a particular decoder snapshot and leave invalid live state."""
    def __init__(self, when):
        super().__init__()
        self.when, self.attempts = when, 0

    def save_into(self, block):
        if len(self.state) >= self.end:
            self.attempts += 1
            if self.attempts == self.when:
                self.state[0] ^= 1
                block[0] = 0
                raise RuntimeError("fault during serialization")
        super().save_into(block)


class StopOnChange(FaultCPU):
    def eog(self, token):
        return token == 253


class LiveDecodeTests(Scenario, unittest.TestCase):
    def test_v5_silent_decode_drift_never_reaches_output(self):
        for mode in ("auto", "audit", "serial"):
            with self.subTest(mode=mode):
                cpu = SilentDecodeDrift()
                rows = self.run_turns(cpu, mode)
                self.assertEqual(rows[1]["generated"], 12)
                self.assertEqual(rows[1]["probe_failures"], int(mode != "serial"))
                self.assertEqual(rows[1]["batch_errors"], 0)
                self.assertEqual(rows[2]["backend_state"], "serial")
                self.assertFalse(rows[2]["calls"])

    def test_no_continuation_after_trusting_a_late_batch(self):
        cpu = LateDrift()
        rows = self.run_turns(cpu, disable="gain", suffixes=(SUFFIX,)*4)
        self.assertEqual(sum(r["probe_passes"] for r in rows), 1)
        fast = sum(r["terminal_batches"] for r in rows)
        self.assertGreater(fast, 0, "the late fault did not fire")
        self.assertEqual(len(cpu.batches), fast+1)
        for pos, ids in cpu.batches[1:]:
            self.assertEqual(len(ids), 3)
            self.assertEqual(pos + len(ids), cpu.end + 11)

    def test_tail_first_and_second_rejection_are_reverified(self):
        for change in (10, 11):
            with self.subTest(change=change):
                cpu = FaultCPU()
                # The first live comparison runs before the final three positions.
                rows = self.run_turns(cpu, disable="gain", change=change, suffixes=(SUFFIX,)*2)
                m = rows[1]
                self.assertEqual(m["tail_retries"], 1)
                self.assertEqual(m["scalar_rejections"], 1)
                self.assertEqual(m["rejected"], 12 - change)
                self.assertEqual(m["terminal_batches"], 0)
                self.assertEqual(m["calls"][-1][0], cpu.end + 8)

    def test_eog_on_rejection_never_emits_later_logits(self):
        for change in (5, 6, 10, 11):
            with self.subTest(change=change):
                rows = self.run_turns(StopOnChange(), reference_cpu=StopOnChange(),
                                      disable="gain", change=change)
                self.assertEqual(rows[1]["generated"], change)
                self.assertEqual(rows[1]["scalar_rejections"], 1)
                self.assertEqual(rows[2]["generated"], 12)

    def test_restore_offline_never_counts_replayed_prefix_as_a_hit(self):
        for mode in ("auto", "audit", "serial"):
            with self.subTest(mode=mode):
                cpu = RestoreOffline()
                rows = self.run_turns(cpu, mode)
                self.assertEqual(rows[1]["prefix_restore_errors"], 1)
                self.assertEqual([row["hit"] for row in rows], [0, 0, 0])
                self.assertEqual(sum(pos == 0 for pos, _ in cpu.prefills), 3)

    def test_partial_guard_writes_do_not_commit_a_batch(self):
        for mode in ("auto", "audit"):
            with self.subTest(mode=mode):
                cpu = GuardWriteOffline()
                rows = self.run_turns(cpu, mode)
                self.assertGreater(rows[1]["guard_save_errors"], 0)
                self.assertFalse(cpu.batches)
                self.assertGreater(rows[1]["accepted"], 0)
                self.assertEqual([m["hit"] for m in rows], [0, len(PREFIX), len(PREFIX)])

    def test_dirty_initial_guard_rebuilds_before_verification(self):
        cpu = DirtyWrite(1)
        rows = self.run_turns(cpu, suffixes=(SUFFIX,)*2)
        self.assertEqual(rows[1]["guard_save_errors"], 1)
        self.assertEqual(rows[1]["backend_state"], "serial")
        self.assertFalse(cpu.batches)
        self.assertEqual(cpu.prefills[-2:], [
            (0, tuple(map(ord, PREFIX))), (len(PREFIX), tuple(map(ord, SUFFIX)))])

    def test_dirty_post_and_comparison_writes_do_not_poison_the_tail(self):
        # Write 2 captures the speculative state. Write 3 captures the serial
        # state, when some verified tokens have already been emitted.
        for when in (2, 3):
            with self.subTest(when=when):
                cpu = DirtyWrite(when)
                rows = self.run_turns(cpu, suffixes=(SUFFIX,)*2)
                self.assertEqual(cpu.attempts, when)
                self.assertEqual(len(cpu.batches), 1)
                self.assertEqual(rows[1]["guard_save_errors"], 1)
                self.assertEqual(rows[1]["backend_state"], "serial")
                self.assertEqual(rows[1]["probe_passes"], 0)

    def test_partial_prefix_writes_are_not_retained(self):
        cpu = PrefixWriteOffline()
        rows = self.run_turns(cpu)
        self.assertTrue(all(r["prefix_save_errors"] == 1 for r in rows))
        self.assertTrue(all(r["prefix_bytes"] == 0 and r["hit"] == 0 for r in rows))
        # On a failed save, clear and rebuild the original prefix before using the suffix.
        head = (0, tuple(map(ord, PREFIX)))
        tail = (len(PREFIX), tuple(map(ord, SUFFIX)))
        self.assertEqual(cpu.prefills, [head, head, tail]*3)

    def test_no_candidate_no_probe_even_with_a_long_suffix(self):
        cpu = FaultCPU("error", 3)
        rows = self.run_turns(cpu, suffixes=(SUFFIX*4,)*2, limit=1)
        self.assertFalse(cpu.batches)
        self.assertTrue(all(r["probe_ns"] == r["probe_calls"] == r["proposed"] == 0
                            for r in rows))

    def test_width_two_is_never_silently_qualified_by_width_three(self):
        # A limit of three leaves room for only one draft and a bonus.
        cpu = FaultCPU("state", 2)
        rows = self.run_turns(cpu, "audit", limit=3, disable="gain")
        self.assertEqual([len(ids) for _, ids in cpu.batches], [2])
        self.assertEqual(rows[-1]["probe_failures"], 1)
        self.assertEqual(rows[-1]["backend_state"], "serial")
        cpu = FaultCPU("state", 2)
        rows = self.run_turns(cpu, "auto", limit=3, disable="gain")
        self.assertFalse(cpu.batches)
        self.assertGreater(rows[-1]["accepted"], 0)

    def test_late_terminal_error_in_first_or_bonus_row_is_replayed(self):
        # The third turn is the first with the injected error. In the "last"
        # case both draft IDs still agree with the model's immediate outputs.
        for fault in ("first", "last"):
            with self.subTest(fault=fault):
                def fail_later(turn, cpu):
                    if turn == 2:
                        cpu.fault = fault
                rows = self.run_turns(FaultCPU(width=3), before=fail_later, disable="gain")
                self.assertGreater(rows[1]["probe_passes"], 0)
                self.assertEqual(rows[2]["tail_retries"], 1)
                self.assertEqual(rows[2]["terminal_batches"], 0)
                self.assertEqual(rows[2]["witness_rejected"], 1)
                self.assertEqual(rows[2]["backend_state"], "serial")
                self.assertEqual(rows[2]["generated"], 12)


class LateForkTests(unittest.TestCase):
    def simulate(self, other, branch="full"):
        settings = dict(F10_MODE="variable", F10_OPT="full", F10_PLAIN="0",
                        F10_DISABLE="none", F10_ABLATE="none", F10_SAFETY="auto",
                        F10_BRANCH=branch)
        with patch.dict(os.environ, **settings):
            s = Implementation(MemoryCPU(), Policy(200000, 2))
        ref = Session(MemoryCPU(), Baseline(0, 2))
        first = "P"*75
        rows = []
        for i, key in enumerate((first, first, other, first, other, first)):
            if i == 2:
                # Isolate the branch decision from the live probe's space check.
                # Two 75 kB prefixes fit in 200 kB; a retained 90 kB guard cannot
                # coexist with both. Use the real, charged pool for this pressure.
                self.assertTrue(s.buffer.acquire(s, 90000, s.metrics))
                self.assertGreater(s.used + 75000, s.budget)
            req = Request(i, 1, i+1, 8, key, "T"*15)
            actual, expected = [], []
            ref.infer(req, expected.append)
            used = s.infer(req, actual.append)
            self.assertEqual(actual, expected)
            self.assertLessEqual(s.used, s.peak)
            self.assertLessEqual(s.peak, s.budget)
            self.assertEqual(s.used, s.aux_bytes + s.buffer.charge + sum(s.policy.sizes.values()))
            rows.append(dict(s.metrics, hit=used))
        return rows

    def test_late_fork_releases_the_pool_before_evicting_prefix(self):
        rows = self.simulate("P"*74 + "Q")
        self.assertEqual([m["hit"] for m in rows], [0, 75, 0, 75, 75, 75])
        self.assertEqual(rows[2]["late_switch"], 1)
        self.assertEqual(rows[2]["prefix_reclaims"], 1)
        self.assertEqual(rows[2]["prefix_bytes"], 150000)
        self.assertEqual(rows[2]["guard_evictions"], 0)

    def test_half_only_control_misses_the_last_token_fork(self):
        rows = self.simulate("P"*74 + "Q", "half")
        self.assertEqual(rows[2]["late_switch"], 0)
        self.assertEqual(rows[2]["prefix_bytes"], 75000)
        self.assertEqual(rows[3]["hit"], 0)

    def test_append_and_truncation_are_not_forks(self):
        for size in (74, 76):
            with self.subTest(size=size):
                row = self.simulate("P"*size)[2]
                self.assertEqual(row["late_switch"], 0)
                self.assertEqual(row["fork_switch"], 0)
                self.assertEqual(row["protected"], 0)


if __name__ == "__main__":
    unittest.main()
