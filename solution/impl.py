"""F10 V1. Variable-order drafting with greedy batched verification."""
import os
from time import perf_counter_ns as clock

from policy import Baseline
from runtime import Session
from solution.transitions import MAX_ORDER, ROW, Transitions


class Policy(Baseline):
    pass


class Implementation(Session):
    def __init__(self, cpu, policy, probe=False, profile=None):
        super().__init__(cpu, policy, probe, profile)
        self.fixed = {"variable": 0, "fixed2": 2}[os.getenv("F10_MODE", "variable")]
        self.table = Transitions(self)

    def reserve_guard(self, m):
        """Charge a temporary rollback copy. Keep the most recent prefix intact."""
        n = self.cpu.size()
        if not n or n + self.table.bytes > self.budget:
            return 0
        if self.blocks:
            recent = next(reversed(self.policy.sizes))
            if n + self.table.bytes + self.policy.sizes[recent] > self.budget:
                return 0
        while self.used + n > self.budget:
            self.evict(next(iter(self.policy.sizes)))
            m["guard_evictions"] += 1
        self.reserve(n)
        m["guard_peak"] = max(m["guard_peak"], n)
        return n

    def verify_draft(self, output, pos, draft, orders, n, emit, m):
        # output[-1] is confirmed but not yet fed. Prediction i checks draft[i].
        # One extra prediction after a fully accepted run is the next greedy token.
        seed = output[-1]
        start = clock()
        guard = self.cpu.save(n)
        m["guard_save_ns"] += clock() - start
        start = clock()
        preds = self.cpu.predict_many([seed] + draft, pos)
        m["verify_ns"] += clock() - start
        m["batches"] += 1
        m["proposed"] += len(draft)
        for i, k in enumerate(orders):
            m[f"proposed_{k}"] += 1
            if not self.fixed and k < min(MAX_ORDER, len(output) + i):
                m["backoffs"] += 1
        for j, guess in enumerate(draft):
            actual = preds[j]
            emit(actual)
            output.append(actual)
            if actual != guess:
                m["mismatches"] += 1
                m["rejected"] += len(draft) - j
                m["discarded"] += len(draft) - j - 1
                # Ignore every prediction after the first disagreement. Replay
                # the seed and only the accepted candidates, leaving actual pending.
                start = clock()
                self.cpu.clear()
                self.cpu.restore(guard, pos)
                self.cpu.feed([seed] + draft[:j], pos)
                m["replay_tokens"] += 1 + j
                m["recovery_ns"] += clock() - start
                return
            m["accepted"] += 1
            m[f"accepted_{orders[j]}"] += 1
            if self.cpu.eog(actual):
                return
        emit(preds[-1])
        output.append(preds[-1])
        m["bonuses"] += 1

    def decode(self, req, token, pos, emit_token):
        m = self.metrics
        m.update(fixed=self.fixed, history=self.table.round, table_bytes=self.table.bytes,
                 entries_before=self.table.live, proposed=0, accepted=0, rejected=0,
                 discarded=0, mismatches=0, batches=0, bonuses=0, backoffs=0,
                 draft_ns=0, verify_ns=0, recovery_ns=0, replay_tokens=0,
                 guard_save_ns=0, guard_peak=0, guard_evictions=0, budget_skips=0,
                 serial_steps=0, serial_ns=0, misses=0)
        for k in range(1, MAX_ORDER+1):
            m[f"proposed_{k}"] = m[f"accepted_{k}"] = 0

        emit_token(token)
        output = [token]
        while len(output) < req.limit and not self.cpu.eog(output[-1]):
            # Reserve one output slot for the bonus token in a successful batch.
            start = clock()
            draft, orders = self.table.draft(output, req.limit-len(output)-1,
                                              self.fixed, self.cpu.eog)
            m["draft_ns"] += clock() - start
            n = self.reserve_guard(m) if draft else 0
            pending = pos + len(output) - 1
            if n:
                try:
                    self.verify_draft(output, pending, draft, orders, n, emit_token, m)
                finally:
                    self.release(n)
            else:
                m["budget_skips" if draft else "misses"] += 1
                start = clock()
                actual = self.cpu.feed([output[-1]], pending)
                m["serial_ns"] += clock() - start
                m["serial_steps"] += 1
                emit_token(actual)
                output.append(actual)

        # No access to prompts or reference outputs. The current turn becomes
        # history only after its last confirmed token has been emitted.
        start = clock()
        m["expired"], m["evicted"] = self.table.learn(output)
        m.update(update_ns=clock()-start, generated=len(output), entries=self.table.live,
                 live_bytes=self.table.live * ROW.size, retained=self.used)
