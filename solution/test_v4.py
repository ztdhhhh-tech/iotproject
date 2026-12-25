"""F10 V4 regression tests. No external data or model required."""
import unittest
from collections import Counter
from test_v3 import simulate, make
from solution.gain import AdaptiveBenefit
from runtime import Request


class FourthVersion(unittest.TestCase):
    def test_first_switch_and_negative_control(self):
        for seq in ("AABABA", "AABBAA", "AAABBA", "ABABAB"):
            with self.subTest(seq=seq):
                hits, records = simulate(seq, "none", ablate="none")
                self.assertEqual(sum(hits), 300)
                self.assertTrue(any(r["protected"] for r in records))
        first, records = simulate("AABABA", "none", ablate="none")
        self.assertEqual(first, [0, 75, 0, 75, 75, 75])
        self.assertEqual(records[2]["early_switch"], 1)
        self.assertEqual(records[2]["guard_evictions"], 0)
        self.assertEqual(records[3]["revisit"], 1)
        # The prior policy cannot recover an evicted prefix in the same round.
        s = make("none", 200000, "cache")
        for i, key in enumerate("AAB"):
            s.infer(Request(i, 1, i+1, 8, key*75, "D"*15), lambda _: None)
        self.assertEqual(s.metrics["early_switch"], 0)

    def test_space_and_cooldown(self):
        hits, records = simulate("AABBCC", "none", ablate="none")
        self.assertEqual(sum(hits), 225)
        self.assertEqual([r["grace"] for r in records], [0, 0, 1, 1, 0, 0])
        _, records = simulate("AABABA", "none", budget=100000, ablate="none")
        self.assertFalse(any(r["early_switch"] for r in records))
        for b in (0, 800, 5000, 65000, 150000, 300000):
            for flag in ("none","cache","decision","both"):
                simulate("AABABA", "none", budget=b, ablate=flag)

    def test_growth_is_not_a_divergent_switch(self):
        s = make("none", 200000, "none")
        for i,key in enumerate(["A"*75,"A"*75,"A"*75+"B"*5]):
            s.infer(Request(i, 1, i+1, 8, key,"D"*15),lambda _: None)
        self.assertEqual(s.metrics["early_switch"],0)
        self.assertFalse(s.metrics["protected"])

    def test_cold_probe_and_feedback(self):
        g = make(ablate="none").gain
        self.assertIsInstance(g, AdaptiveBenefit)
        choose = lambda probe: g.choose("recent", [2,3], False, lambda _: False, probe=probe)[0]
        self.assertEqual(choose(True),2)
        self.assertEqual(choose(False),1)  # 2 - 1.65 - .07 - 1.65/6 = +.005
        m = Counter()
        g.finish([1,7],[(1,[2,3],"recent",2)],m)
        self.assertEqual(choose(True),0)
        # Positive evidence from skipped candidates must re-open the gate.
        for _ in range(9):
            g.finish([1,2,3],[(1,[2,3],"recent",0)],m)
        self.assertEqual(choose(True),2)
        self.assertEqual(m["accepted"],0)
        self.assertEqual(g.choose("base",[0],False,lambda x:x==0,probe=True)[0],0)

    def test_overlapping_shadow_and_fragile(self):
        s = make(ablate="none")
        g = s.gain
        m = Counter()
        g.finish([1,2,3,4],[(1,[2,3],"recent",0),(2,[3,4],"recent",0)],m)
        self.assertEqual(m["shadow_checked"],3)
        self.assertEqual(m["shadow_hits"],3)
        self.assertEqual(g.choose("fragile",[4],False,lambda _:False,probe=True)[0],0)
        s.table.learn([1,2,3])
        s.table.learn([9,2,8])
        self.assertEqual(g.classify(s.table,[2],[3],[1],"aligned"),"fragile")
        self.assertEqual(g.classify(s.table,[1,2],[3],[2],"aligned"),"aligned")

    def test_cost_feedback_adapts_length(self):
        g = make(ablate="none").gain
        choose = lambda: g.choose("base",[7,8],False,lambda _:False)[0]
        self.assertEqual(choose(),2)
        m = Counter(serial_ns=1000,serial_steps=1,verify2_calls=1,verify2_ns=3500)
        g.finish([7,8],[(0,[7,8],"base",2)],m)
        self.assertEqual(choose(),1)
        m.update(verify1_calls=1,verify1_ns=3000)
        g.finish([7,8],[(0,[7,8],"base",1)],m)
        self.assertEqual(choose(),0)

    def test_accounting_sources(self):
        for flag in ("none","cache","decision","both"):
            _,records=simulate("AAABAA","none",budget=300000,ablate=flag)
            for m in records:
                self.assertEqual(m["admission"],flag not in ("cache","both"))
                self.assertEqual(m["adaptive"],flag not in ("decision","both"))
                for f in ("accepted","proposed","mismatches","verify_ns","recovery_ns","guard_save_ns"):
                    self.assertEqual(m[f],sum(a[f] for a in m["by_source"].values()))
                self.assertEqual(m["retained"],m["prefix_bytes"]+m["gain_bytes"]+m["buffer_bytes"]+m["table_bytes"]+m["safety_bytes"])


if __name__ == "__main__":
    unittest.main()
