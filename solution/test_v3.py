"""V3 compatibility tests (both V4 changes disabled). Run python3 -B solution/test_v3.py."""
import os
import sys
import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "framework"), str(ROOT)]
from runtime import Request, Session
from solution.impl import Implementation, Policy
from solution.transitions import TTL


class MemoryCPU:
    """One synthetic state token costs 1,000 bytes."""
    def __init__(self):
        self.clear()

    def clear(self):
        self.state = []

    def encode(self, text, bos):
        return tuple(map(ord, text))

    def size(self):
        return len(self.state)*1000

    def threads(self, gen, pre):
        pass

    def eog(self, token):
        return False

    def save_into(self, block):
        assert len(block) == self.size()
        block[:len(self.state)] = bytes(self.state)

    def save(self, n):
        block = bytearray(n)
        self.save_into(block)
        return block

    def restore(self, block, pos):
        assert len(block) == pos*1000
        self.state = list(block[:pos])

    def feed(self, ids, pos):
        assert len(self.state) == pos
        self.state.extend(ids)
        return (len(self.state) % 11)+1

    def predict_many(self, ids, pos):
        assert len(ids) <= 3
        return tuple(self.feed([x], pos+j) for j, x in enumerate(ids))


def make(disabled="none", budget=2**21, ablate="both"):
    with patch.dict(os.environ, F10_MODE="variable", F10_OPT="full", F10_DISABLE=disabled, F10_ABLATE=ablate):
        return Implementation(MemoryCPU(), Policy(budget, 2))


def simulate(letters, disabled, budget=200000, ablate="both"):
    s = make(disabled, budget, ablate)
    ref = Session(MemoryCPU(), Policy(0, 2))
    hits, records = [], []
    for i, key in enumerate(letters):
        req = Request(i, 1, i+1, 8, key*75, "D"*15)
        out, expected = [], []
        hits.append(s.infer(req, out.append))
        ref.infer(req, expected.append)
        assert out == expected and s.used <= s.peak <= s.budget
        records.append(s.metrics)
    return hits, records


class V3Tests(unittest.TestCase):
    def test_window_and_stale_tail(self):
        t = make().table
        t.learn([1, 2, 3, 4])
        self.assertEqual(t.votes(2, 2), {3: 1})
        self.assertEqual(t.votes(1, 2), {})
        for _ in range(TTL):
            t.learn([8, 9])
        self.assertEqual(t.votes(2, 2), {})
        self.assertEqual(t.votes(1, 8), {9: TTL})
        self.assertEqual(t.votes(64, 8), {})

    def test_positional_veto(self):
        for flag, want in (("none", []), ("position", [3])):
            t = make(flag).table
            t.learn([9, 1, 2, 3])
            t.learn([8, 1, 2, 3])
            d, _, _, _ = t.propose([1, 2], 1, 0, lambda _: False, 1, Counter())
            self.assertEqual(d, want)

    def test_position_extension_and_fixed_order(self):
        t = make().table
        for a in [1, 2]:
            t.learn([a, 7, 8])
        m = Counter()
        self.assertEqual(t.propose([3, 7], 1, 0, bool, 1, m)[0], [8])
        self.assertEqual(m["extensions"], 1)
        self.assertEqual(t.propose([3, 7], 1, 2, bool, 1, m)[0], [])

    def test_recent_evidence_stops_at_ticket_boundary(self):
        t = make().table
        t.learn([3, 4, 5, 6, 7, 8])
        self.assertEqual(t.recent_pair([3, 4, 5, 6], 2, lambda _: False), [7, 8])
        self.assertEqual(t.recent_pair([3, 4, 5, 6], 1, lambda _: False), [])
        t.learn([9, 4, 5, 6, 99])
        self.assertEqual(t.recent_pair([3, 4, 5, 6], 3, lambda _: False), [])

    def test_return_protected(self):
        for pattern in ("AAABAA", "AAABBA", "ABABAB"):
            hits, records = simulate(pattern, "none")
            self.assertEqual(sum(hits), 300)
            self.assertTrue(any(r["protected"] for r in records))
        # Even without the V3 protection window, V6 refuses to evict a
        # prefix to allocate a speculative operation's second snapshot.
        hits, rows = simulate("AAABAA", "protect")
        self.assertEqual(sum(hits), 300)
        self.assertFalse(any(r["protected"] for r in rows))
        self.assertTrue(any(r["probe_skips"] for r in rows))
        self.assertFalse(any(r["guard_evictions"] for r in rows))

    def test_no_false_protection_or_overcommit(self):
        hits, records = simulate("AABBCC", "none")
        self.assertEqual(sum(hits), 225)
        self.assertFalse(any(r["protected"] for r in records))
        for flag in ("none", "position", "gain", "protect", "all"):
            simulate("AAABBA", flag, 100000)
        self.assertEqual(make(budget=0).aux_bytes, 0)

    def test_costs_can_shorten_or_skip(self):
        g = make().gain
        choose = lambda: g.choose("base", [4, 5], False, lambda _: False)[0]
        self.assertEqual(choose(), 2)
        m = Counter(serial_ns=1000, serial_steps=1, verify2_calls=1, verify2_ns=3400)
        g.finish([], [], m)
        self.assertEqual(choose(), 1)
        m.update(verify1_calls=1, verify1_ns=2600)
        g.finish([], [], m)
        self.assertEqual(choose(), 0)
        self.assertEqual(make("gain").gain.choose("base", [4, 5], False, bool)[0], 2)

    def test_censored_feedback(self):
        g = make().gain
        choose = lambda: g.choose("recent", [4, 5], False, lambda _: False)[0]
        m = Counter()
        self.assertEqual(choose(), 0)
        g.finish([3], [(0, [4, 5], "recent", 0)], m)
        self.assertEqual((m["shadow_checked"], m["shadow_hits"]), (1, 0))
        for _ in range(12):
            g.finish([4, 5], [(0, [4, 5], "recent", 0)], m)
        self.assertEqual(choose(), 2)
        self.assertEqual(m["shadow_hits"], 24)
        self.assertEqual(m["accepted"], 0)


if __name__ == "__main__":
    unittest.main()
