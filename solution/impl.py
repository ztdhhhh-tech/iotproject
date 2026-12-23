"""F10 V2: confidence-aware drafting, reusable snapshots and fused recovery."""
import os
from time import perf_counter_ns as clock

from policy import Baseline
from runtime import Session
from solution.rollback import RollbackBuffer
from solution.transitions import MAX_ORDER, ROW, Transitions


class Policy(Baseline):
    pass


class Implementation(Session):
    def __init__(self, cpu, policy, probe=False, profile=None):
        super().__init__(cpu, policy, probe, profile)
        self.fixed = {"variable": 0, "fixed2": 2}[os.getenv("F10_MODE", "variable")]
        self.opt = os.getenv("F10_OPT", "full")
        if self.opt not in ("full", "pool", "legacy"):
            raise ValueError("F10_OPT must be full, pool or legacy")
        self.table = Transitions(self)
        self.buffer = RollbackBuffer()

    def save_cache(self, req, key):
        # The base cache may evict older prefixes. Scratch must never prevent
        # retaining the incoming prefix even after all older prefixes are gone.
        if (self.buffer.charge and key not in self.blocks
                and self.cpu.size() + self.table.bytes + self.buffer.charge > self.budget):
            self.buffer.release(self)
            self.metrics["prefix_reclaims"] = 1
        super().save_cache(req, key)

    def reserve_fresh(self, n, m):
        sizes = self.policy.sizes
        protected = sizes[next(reversed(sizes))] if sizes else 0
        if n + self.table.bytes + protected > self.budget:
            return False
        while self.used + n > self.budget:
            self.evict(next(iter(sizes)))
            m["guard_evictions"] += 1
        self.reserve(n)
        return True

    def recover(self, guard, pos, seed, accepted, actual, output, emit, m):
        start = clock()
        fused = self.opt == "full"
        if not fused:
            self.cpu.clear()
        self.cpu.restore(guard, pos)
        tick = clock()
        m["guard_restore_ns"] += tick - start
        replay = [seed] + accepted
        m["replay_tokens"] += len(replay)
        if fused:
            # At most one accepted draft before a mismatch. Including the actual
            # correction uses <=3 inputs, the regression-tested CPU width.
            replay.append(actual)
        nxt = self.cpu.feed(replay, pos)
        end = clock()
        m["recovery_feed_ns"] += end - tick
        m["recovery_ns"] += end - start
        m["restores"] += 1
        if fused:
            emit(nxt)
            output.append(nxt)
            m["recovery_outputs"] += 1

    def verify_draft(self, output, pos, draft, orders, limit, emit, m):
        seed = output[-1]  # confirmed, still pending
        start = clock()
        n = self.cpu.size()
        fresh = self.opt == "legacy"
        if not n or not (self.reserve_fresh(n, m) if fresh else self.buffer.acquire(self, n, m)):
            m["skip_ns"] += clock() - start
            return False
        try:
            guard = self.cpu.save(n) if fresh else self.buffer.write(self.cpu, n)
            saved = clock()
            m["guard_save_ns"] += saved - start
            m["guard_peak"] = max(m["guard_peak"], n)
            m["written_bytes"] += n
            if fresh:
                m["buffer_allocs"] += 1
                m["allocated_bytes"] += n
            start = clock()
            preds = self.cpu.predict_many([seed] + draft, pos)
            m["verify_ns"] += clock() - start
            m["batches"] += 1
            m["proposed"] += len(draft)
            for j, k in enumerate(orders):
                m[f"proposed_{k}"] += 1
                if not self.fixed and k < min(MAX_ORDER, len(output) + j):
                    m["backoffs"] += 1
            for j, guess in enumerate(draft):
                actual = preds[j]
                emit(actual)
                output.append(actual)
                if actual != guess:
                    m["mismatches"] += 1
                    m["rejected"] += len(draft) - j
                    m["discarded"] += len(draft) - j - 1
                    if self.opt == "full" and (self.cpu.eog(actual) or len(output) >= limit):
                        # No future step can observe the speculative suffix.
                        # Session.infer clears the entire sequence on return.
                        m["terminal_rejects"] += 1
                    else:
                        self.recover(guard, pos, seed, draft[:j], actual, output, emit, m)
                    return True
                m["accepted"] += 1
                m[f"accepted_{orders[j]}"] += 1
                if self.cpu.eog(actual):
                    return True
            # The final logit row supplies one extra target prediction.
            emit(preds[-1])
            output.append(preds[-1])
            m["bonuses"] += 1
            return True
        finally:
            if fresh:
                self.release(n)

    def decode(self, req, token, pos, emit_token):
        m = self.metrics
        m.setdefault("prefix_reclaims", 0)
        m.update(fixed=self.fixed, opt=self.opt, history=self.table.round,
                 table_bytes=self.table.bytes, entries_before=self.table.live,
                 proposed=0, accepted=0, rejected=0, discarded=0, mismatches=0,
                 batches=0, bonuses=0, backoffs=0, draft_ns=0, verify_ns=0,
                 recovery_ns=0, replay_tokens=0, guard_save_ns=0, guard_peak=0,
                 guard_evictions=0, budget_skips=0, serial_steps=0, serial_ns=0,
                 misses=0, weak_first=0, unconfirmed=0, buffer_hits=0,
                 buffer_allocs=0, buffer_drops=0, allocated_bytes=0, written_bytes=0,
                 terminal_rejects=0, restores=0, recovery_outputs=0, skip_ns=0,
                 guard_restore_ns=0, recovery_feed_ns=0)
        for k in range(1, MAX_ORDER+1):
            m[f"proposed_{k}"] = m[f"accepted_{k}"] = 0

        emit_token(token)
        output = [token]
        while len(output) < req.limit and not self.cpu.eog(output[-1]):
            start = clock()
            draft, orders = self.table.draft(output, req.limit-len(output)-1,
                                              self.fixed, self.cpu.eog)
            reason = None
            if draft and self.opt == "full" and not self.fixed:
                reason = self.table.risk(output, draft[0], orders[0])
            m["draft_ns"] += clock() - start
            pending = pos + len(output) - 1
            if draft and not reason:
                if self.verify_draft(output, pending, draft, orders, req.limit, emit_token, m):
                    continue
                m["budget_skips"] += 1
            else:
                m[reason or "misses"] += 1
            start = clock()
            actual = self.cpu.feed([output[-1]], pending)
            m["serial_ns"] += clock() - start
            m["serial_steps"] += 1
            emit_token(actual)
            output.append(actual)

        start = clock()
        m["expired"], m["evicted"] = self.table.learn(output)
        m.update(update_ns=clock()-start, generated=len(output), entries=self.table.live,
                 live_bytes=self.table.live * ROW.size, retained=self.used,
                 buffer_bytes=self.buffer.charge, prefix_bytes=sum(self.policy.sizes.values()))
        if self.used != m["prefix_bytes"] + self.buffer.charge + self.table.bytes:
            raise RuntimeError("unbalanced snapshot budget")
