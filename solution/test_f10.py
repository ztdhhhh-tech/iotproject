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
        assert self.n == n
        return list(self.state)

    def restore(self, block, pos):
        assert len(block) + 10 == pos
        self.state = list(block)

    def clear(self):
        self.state.clear()


def session(answer=(), budget=2**20, **kw):
    with patch.dict(os.environ, F10_MODE="variable"):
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
    assert s.used == s.table.bytes and s.peak <= s.budget
    m = s.metrics
    assert m["accepted"] + m["rejected"] == m["proposed"]
    assert m["mismatches"] + m["discarded"] == m["rejected"]
    assert s.cpu.state == answer[:-1] or (answer[-1] == 0 and s.cpu.state == answer)
    return s


class Tests(unittest.TestCase):
    def test_reject_first_and_middle(self):
        for i in (0, 1):
            truth = [1, 2, 3, 4, 5, 6, 7]
            wrong = truth.copy()
            wrong[i+1] = 91
            s = evaluate(truth, wrong)
            self.assertEqual(s.metrics["replay_tokens"], 1+i)
            self.assertEqual(s.metrics["mismatches"], 1)
            # A rejected proposal cannot increase the old vote count.
            k = key_of([truth[i]], 1)
            self.assertIsNone(s.table.best(k))  # 2 vs 1, below 80%

    def test_all_accepted_and_limit(self):
        answer = [1, 2, 3, 4, 5, 6]
        s = evaluate(answer, answer + [7])
        self.assertEqual((s.metrics["accepted"], s.metrics["bonuses"]), (3, 2))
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
        self.assertGreater(s.metrics["budget_skips"], 0)
        self.assertEqual(s.metrics["batches"], 0)


if __name__ == "__main__":
    unittest.main()
