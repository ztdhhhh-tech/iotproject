"""Run from repo root: python3 -B solution/test_f10.py"""
import os
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "framework"), str(ROOT)]
from solution.impl import Implementation, Policy
from solution.transitions import TTL, WAYS, key_of


class ToyCPU:
    """A branch-sensitive state: replaying a rejected ID produces bad predictions."""
    def __init__(self, answer, size=64):
        self.answer = answer
        self.state = []
        self.n = size

    def feed(self, ids, pos):
        assert pos == 10 + len(self.state)
        self.state.extend(ids)
        if self.state != self.answer[:len(self.state)]:
            return 255
        return 0 if ids[-1] == 0 else self.answer[len(self.state)]

    def predict_many(self, ids, pos):
        assert 1 <= len(ids) <= 3
        return [self.feed([x], pos+i) for i, x in enumerate(ids)]

    def eog(self, tok):
        return tok == 0

    def size(self):
        return self.n

    def save(self, n):
        block = bytearray(n)
        self.save_into(block)
        return block

    def save_into(self, block):
        assert len(block) == self.size()
        block[:] = bytes(self.state).ljust(len(block), b"\0")

    def restore(self, block, pos):
        assert len(block) == self.size()
        self.state = list(block[:pos-10])

    def clear(self):
        self.state.clear()


def session(answer=(), budget=2**20, opt="full", **kw):
    with patch.dict(os.environ, F10_MODE="variable", F10_OPT=opt, F10_DISABLE="none",
                    F10_ABLATE="none", F10_SAFETY="auto", F10_BRANCH="full", F10_PLAIN="0"):
        return Implementation(ToyCPU(list(answer), **kw), Policy(budget, 2))


def evaluate(answer, history, limit=None, **kw):
    s = session(answer, **kw)
    for _ in range(2):
        s.table.learn(history)
    before = s.table.round
    out = []

    def emit(tok):
        assert before == s.table.round  # no update during the current request
        out.append(tok)

    s.metrics = {}
    s.decode(SimpleNamespace(limit=limit or len(answer)), answer[0], 10, emit)
    assert out == answer, (out, answer)
    assert s.used == s.aux_bytes + s.buffer.charge and s.peak <= s.budget
    m = s.metrics
    assert m["accepted"] + m["rejected"] == m["proposed"]
    assert m["mismatches"] + m["discarded"] == m["rejected"]
    if answer[-1] != 0:
        assert s.cpu.state == answer[:-1]
    assert m["accepted"] + m["mismatches"] + m["bonuses"] + m["serial_steps"] + m["recovery_outputs"] + 1 == len(answer)
    assert m["terminal_batches"] + m["scalar_batches"] == m["batches"]
    assert m["scalar_rejections"] == m["mismatches"]
    return s


class Tests(unittest.TestCase):
    def test_reject_first_and_middle(self):
        for i in (0, 1):
            truth = [1, 2, 3, 4, 5, 6, 7]
            wrong = truth.copy()
            wrong[i+1] = 91
            s = evaluate(truth, wrong)
            self.assertEqual(s.metrics["replay_tokens"], 0)
            self.assertEqual(s.metrics["rejected"], 2-i)
            self.assertEqual(s.metrics["discarded"], 1-i)
            self.assertEqual(s.metrics["mismatches"], 1)
            # A rejected proposal cannot increase the old vote count.
            k = key_of([truth[i]], 1)
            self.assertIsNone(s.table.best(k))  # 2 vs 1, below 80%

    def test_all_accepted_and_limit(self):
        answer = [1, 2, 3, 4, 5, 6]
        s = evaluate(answer, answer + [7])
        self.assertEqual((s.metrics["accepted"], s.metrics["bonuses"]), (3, 2))
        self.assertEqual(s.metrics["accepted"], s.metrics["proposed"])
        self.assertEqual(s.metrics["rejected"], 0)
        self.assertEqual(s.metrics["replay_tokens"], 0)
        self.assertEqual(evaluate([1], answer).metrics["batches"], 0)

    def test_eog(self):
        evaluate([0], [0], limit=9)
        evaluate([1, 2, 0], [1, 2, 0], limit=9)
        evaluate([1, 0], [1, 2, 3, 4, 5], limit=9)
        evaluate([1, 2, 3, 0], [1, 2, 0], limit=8)

    def test_backoff_and_boundaries(self):
        t = session().table
        t.learn([1, 2, 3])
        self.assertEqual(t.draft([1, 2], 1, 0, bool), ([], []))
        t.learn([4, 2, 3])
        self.assertEqual(t.draft([1, 2], 1, 0, bool), ([3], [1]))
        self.assertEqual(t.draft([1, 2], 1, 2, bool), ([], []))
        t.learn([1, 2, 3])
        self.assertEqual(t.draft([1, 2], 1, 0, bool), ([3], [2]))
        for _ in range(TTL):
            t.learn([7])
        self.assertEqual(t.live, 0)

    def test_collision_and_expiry(self):
        t = session(budget=20000).table
        self.assertEqual(t.buckets, 1)
        for n in range(WAYS+1):
            t.learn([n, 20])
        self.assertEqual(t.live, WAYS)
        t.learn([WAYS, 20])
        self.assertEqual(t.best(key_of([WAYS], 1)), 20)
        self.assertIsNone(t.best(key_of([0], 1)))

    def test_budget_fallback(self):
        answer = [1, 2, 3, 4, 5]
        self.assertEqual(evaluate(answer, answer, budget=0).metrics["proposed"], 0)
        s = evaluate(answer, answer, size=2**20)
        self.assertGreater(s.metrics["probe_skips"] + s.metrics["budget_skips"], 0)
        self.assertEqual(s.metrics["terminal_batches"], 0)
        self.assertEqual(s.metrics["accepted"], s.metrics["proposed"])


    def test_guard_pool_grows_and_reuses(self):
        s = session()
        m = dict(buffer_hits=0, buffer_allocs=0, allocated_bytes=0,
                 buffer_drops=0, guard_evictions=0)
        t = s.aux_bytes
        self.assertTrue(s.buffer.acquire(s, 128, m))
        first = s.buffer.data
        self.assertTrue(s.buffer.acquire(s, 130, m))
        self.assertIs(first, s.buffer.data)
        del first
        self.assertTrue(s.buffer.acquire(s, 2048, m))
        self.assertEqual((m["buffer_hits"], m["buffer_allocs"], m["buffer_drops"]), (1, 2, 1))
        self.assertEqual(s.used, t + sys.getsizeof(s.buffer.data))
        s.buffer.release(s)
        self.assertEqual(s.used, t)

    def test_prefix_can_reclaim_guard(self):
        s = session(size=80)
        s.metrics = {}
        m = dict(buffer_hits=0, buffer_allocs=0, allocated_bytes=0,
                 buffer_drops=0, guard_evictions=0)
        self.assertTrue(s.buffer.acquire(s, 400000, m))
        s.cpu.n = 750000
        s.save_cache(None, (1, 2))
        self.assertEqual(s.buffer.charge, 0)
        self.assertEqual(s.metrics["prefix_reclaims"], 1)
        self.assertEqual(s.used, s.aux_bytes + len(s.blocks[(1, 2)]))
        self.assertFalse(s.buffer.acquire(s, 400000, m))
        self.assertIn((1, 2), s.blocks)

    def test_gate_uses_only_evidence(self):
        t = session().table
        for _ in range(2):
            t.learn([7, 2, 3, 4])
            t.learn([8, 2, 3, 5])
        self.assertEqual(t.risk([7, 2, 3], 4, 3), "unconfirmed")
        t.learn([7, 2, 3, 4])
        self.assertIsNone(t.risk([7, 2, 3], 4, 3))
        self.assertEqual(t.risk([5, 6], 7, 1), "weak_first")
        self.assertIsNone(t.risk([6], 7, 1))

    def test_no_terminal_replay(self):
        s = evaluate([1, 0], [1, 2, 3], limit=6)
        self.assertEqual((s.metrics["scalar_rejections"], s.metrics["restores"]), (1, 0))
        self.assertEqual(s.metrics["generated"], 2)

    def test_modes_and_serial_rejection(self):
        for mode in ("full", "pool", "legacy"):
            # Leave three outputs for the terminal window, so the 9 is the
            # second tested draft, rather than a skipped slot before a bonus.
            s = evaluate([1, 2, 3, 4, 5, 6, 7], [1, 2, 9, 4, 5, 6, 7], opt=mode)
            self.assertEqual(s.metrics["mismatches"], 1)
            self.assertEqual(s.metrics["scalar_rejections"], 1)
            self.assertEqual(s.metrics["recovery_outputs"], 0)
            self.assertEqual(s.metrics["restores"], 0)
            self.assertEqual(s.metrics["replay_tokens"], 0)
            self.assertEqual(s.metrics["buffer_bytes"] == 0, mode == "legacy")

    def test_history_fuzz_and_empty_budget(self):
        import random
        rng = random.Random(129)
        for _ in range(80):
            size = rng.randrange(3, 22)
            truth = [rng.randint(1, 9) for _ in range(size)]
            history = truth.copy()
            history[rng.randrange(1, size)] = rng.randint(1, 9)
            if rng.randrange(4) == 0:
                truth[-1] = 0
            for mode in ("full", "pool", "legacy"):
                evaluate(truth, history, budget=rng.choice([0, 18000, 2**20]), opt=mode)


if __name__ == "__main__":
    unittest.main()
