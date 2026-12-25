"""F10 V5: qualify short batches and verify drafts serially on unsafe backends."""
import os
from time import perf_counter_ns as clock

from policy import Baseline
from runtime import Session
from solution.rollback import RollbackBuffer
from solution.transitions import HEADER, MAX_ORDER, ROW
from solution.history import History
from solution.gain import AdaptiveBenefit, Benefit
from solution.safety import BackendGate


class Policy(Baseline):
    pass


class Implementation(Session):
    def __init__(self, cpu, policy, probe=False, profile=None):
        super().__init__(cpu, policy, probe, profile)
        self.fixed = {"variable": 0, "fixed2": 2}[os.getenv("F10_MODE", "variable")]
        self.opt = os.getenv("F10_OPT", "full")
        if self.opt not in ("full", "pool", "legacy"):
            raise ValueError("F10_OPT must be full, pool or legacy")
        self.disabled = os.getenv("F10_DISABLE", "none")
        if self.disabled not in ("none", "position", "protect", "gain", "all"):
            raise ValueError("unknown F10_DISABLE")
        active = self.opt == "full" and self.disabled != "all"
        self.ablate = os.getenv("F10_ABLATE", "none")
        if self.ablate not in ("none", "cache", "decision", "both"):
            raise ValueError("unknown F10_ABLATE")
        self.protect = active and self.disabled != "protect"
        self.admission = self.protect and self.ablate not in ("cache", "both")
        self.adaptive = active and self.disabled != "gain" and self.ablate not in ("decision", "both")
        self.hot_hits = self.window = 0
        self.grace = self.cooldown = 0
        self.table = History(self, active and self.disabled != "position")
        estimator = AdaptiveBenefit if self.adaptive else Benefit
        self.gain = estimator(self, active and self.disabled != "gain")
        self.gate = BackendGate(self)
        self.aux_bytes = self.table.bytes + self.gain.bytes + self.gate.bytes
        self.buffer = RollbackBuffer()
        self.anchor = None
        self.boundary = 0

    def tokenize(self, req):
        self.gate.begin(self.metrics)
        self.anchor = None
        self.boundary = 0
        return super().tokenize(req)

    def prefill(self, req, ids, pos):
        if pos:
            self.boundary = pos
            key, self.anchor = self.anchor, None
            if key is not None and len(key) == pos:
                self.gate.qualify(self, key, ids)
        return super().prefill(req, ids, pos)

    def restore_cache(self, req, matched):
        if self.protect:
            if matched == next(reversed(self.policy.sizes)):
                self.hot_hits += 1
            else:
                # A non-MRU hit is direct evidence of a return to an older key.
                self.hot_hits = 0
                self.window = 2
                self.metrics["revisit"] = 1
                self.grace = self.cooldown = 0
        super().restore_cache(req, matched)
        self.anchor = matched

    def save_cache(self, req, key):
        if key not in self.blocks:
            size = self.cpu.size()
            room = self.budget - self.aux_bytes - size
            if self.protect and self.blocks:
                recent = next(reversed(self.policy.sizes))
                keep = self.policy.sizes[recent]
                if keep <= room:
                    if self.hot_hits >= 2:
                        self.window = 2
                        self.metrics["hot_switch"] = 1
                    elif self.admission and not (self.window or self.cooldown):
                        # An early independent branch can return before the
                        # second hit. Do not penalize simple append-only growth.
                        span = (min(len(recent), len(key)) + 1) // 2
                        different = recent[:span] != key[:span]
                        if different and getattr(req, "turn", 1) > 1:
                            self.grace = self.window = 2
                            self.metrics["early_switch"] = 1
            self.hot_hits = 0
            # On pressure, protect the two most recent coexisting snapshots,
            # including the incoming prefix. Ordinary LRU still chooses victims.
            if self.window and self.blocks:
                keep = self.policy.sizes[next(reversed(self.policy.sizes))]
                if keep <= room:
                    room -= keep
            if self.buffer.charge and self.buffer.charge > room:
                self.metrics["reclaimed_bytes"] = self.buffer.charge
                self.buffer.release(self)
                self.metrics["prefix_reclaims"] = 1
        super().save_cache(req, key)
        if key in self.blocks:
            self.anchor = key

    def reserve_fresh(self, n, m):
        sizes = self.policy.sizes
        protected = sizes[next(reversed(sizes))] if sizes else 0
        if n + self.aux_bytes + protected > self.budget:
            return False
        while self.used + n > self.budget:
            self.evict(next(iter(sizes)))
            m["guard_evictions"] += 1
        self.reserve(n)
        return True

    def restore_guard(self, guard, pos, output, m):
        self.cpu.clear()
        try:
            self.cpu.restore(guard, pos)
        except RuntimeError:
            # A broken rollback must not carry speculative inputs forward.
            self.gate.disable()
            m["probe_reason"] = "guard-restore-error"
            ids = self.input_tokens
            self.cpu.clear()
            self.cpu.feed(ids[:self.boundary], 0)
            self.cpu.feed(ids[self.boundary:], self.boundary)
            for i, token in enumerate(output[:pos-len(ids)]):
                self.cpu.feed([token], len(ids)+i)

    def recover(self, guard, pos, seed, accepted, actual, output, emit, m):
        start = clock()
        extra = self.opt == "full"
        self.restore_guard(guard, pos, output, m)
        tick = clock()
        m["guard_restore_ns"] += tick - start
        replay = [seed] + accepted
        m["replay_tokens"] += len(replay)
        if extra:
            replay.append(actual)
        # predict_many qualification says nothing about multi-input feed.
        for i, tok in enumerate(replay):
            nxt = self.cpu.feed([tok], pos+i)
        m["recovery_steps"] += len(replay)
        end = clock()
        m["recovery_feed_ns"] += end - tick
        m["recovery_ns"] += end - start
        self.observe(m, "recover" + str(len(accepted)), end-start)
        m["restores"] += 1
        if extra:
            emit(nxt)
            output.append(nxt)
            m["recovery_outputs"] += 1

    @staticmethod
    def observe(m, name, elapsed):
        m[name+"_calls"] += 1
        m[name+"_ns"] += elapsed

    def record_draft(self, at, draft, orders, elapsed, m):
        self.observe(m, "verify" + str(len(draft)), elapsed)
        m["verify_ns"] += elapsed
        m["batches"] += 1
        m["proposed"] += len(draft)
        for j, k in enumerate(orders):
            m[f"proposed_{k}"] += 1
            if not self.fixed and k < min(MAX_ORDER, at + j):
                m["backoffs"] += 1

    def verify_serial(self, output, pos, draft, orders, emit, m, elapsed=0):
        # Preserve the variable-order proposal and its real acceptance counts.
        # No draft input is submitted until the previous greedy step confirmed it.
        m["scalar_batches"] += 1
        at = len(output)
        for j in range(len(draft)+1):
            start = clock()
            actual = self.cpu.feed([output[-1]], pos+j)
            elapsed += clock()-start
            emit(actual)
            output.append(actual)
            if j == len(draft):
                m["bonuses"] += 1
                break
            if actual != draft[j]:
                m["scalar_rejections"] += 1
                m["mismatches"] += 1
                m["rejected"] += len(draft)-j
                m["discarded"] += len(draft)-j-1
                break
            m["accepted"] += 1
            m[f"accepted_{orders[j]}"] += 1
            if self.cpu.eog(actual):
                break
        self.record_draft(at, draft, orders, elapsed, m)
        return True

    def verify_draft(self, output, pos, draft, orders, limit, emit, m):
        if self.gate.state != "ready":
            return self.verify_serial(output, pos, draft, orders, emit, m)
        seed = output[-1]  # confirmed, still pending
        start = clock()
        n = self.cpu.size()
        fresh = self.opt == "legacy"
        free = self.budget-self.used+self.buffer.charge
        if m["protected"] and n + HEADER > free:
            m["guard_shortfall"] = max(m["guard_shortfall"], n+HEADER-free)
            m["protection_skips"] += 1
            m["skip_ns"] += clock() - start
            return False
        hits = m["buffer_hits"]
        if not n or not (self.reserve_fresh(n, m) if fresh else self.buffer.acquire(self, n, m)):
            m["skip_ns"] += clock() - start
            return False
        try:
            guard = self.cpu.save(n) if fresh else self.buffer.write(self.cpu, n)
            saved = clock()
            self.observe(m, "reuse" if m["buffer_hits"] > hits else "allocate", saved-start)
            m["guard_save_ns"] += saved - start
            m["guard_peak"] = max(m["guard_peak"], n)
            m["written_bytes"] += n
            if fresh:
                m["buffer_allocs"] += 1
                m["allocated_bytes"] += n
            start = clock()
            try:
                preds = self.cpu.predict_many([seed] + draft, pos)
                if (len(preds) != len(draft)+1 or
                        any(type(t) is not int or not 0 <= t < 2**31 for t in preds)):
                    raise RuntimeError("invalid batch predictions")
            except (RuntimeError, MemoryError, TypeError, AttributeError):
                self.gate.disable()
                m["batch_errors"] += 1
                m["probe_reason"] = "batch-error"
                self.restore_guard(guard, pos, output, m)
                return self.verify_serial(output, pos, draft, orders, emit, m, clock()-start)
            self.record_draft(len(output), draft, orders, clock()-start, m)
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
        if "safety" not in m:
            self.gate.begin(m)
        for field in ("prefix_reclaims", "hot_switch", "revisit", "early_switch", "reclaimed_bytes"):
            m.setdefault(field, 0)
        for name in ("verify1", "verify2", "recover0", "recover1", "allocate", "reuse"):
            m[name+"_calls"] = m[name+"_ns"] = 0
        m.update(disabled=self.disabled, protected=int(self.window > 0), protection_skips=0,
                 gain_bytes=self.gain.bytes, position_bytes=self.table.position_bytes,
                 recent_pairs=0, truncated=0, extensions=0, corroborated=0,
                 gain_trials=0, gain_skips=0, shortened=0, predicted_steps=0.0,
                 shadow_checked=0, shadow_hits=0, decision_ns=0, estimated_step_ns=0)
        m.update(ablate=self.ablate, admission=self.admission, adaptive=self.adaptive,
                 grace=int(self.grace>0), guard_shortfall=0, allocation_horizon=0.0)
        self.window = max(0, self.window-1)
        self.cooldown = max(0, self.cooldown-1)
        if self.grace:
            self.grace -= 1
            if not self.grace:
                # If no return was observed, avoid renewing a speculative
                # reservation immediately on a stream of unrelated prefixes.
                self.cooldown = 2
        counts = {src: dict(opportunities=0, skips=0, budget=0, shortened=0,
                            batches=0, proposed=0, accepted=0, mismatches=0,
                            verify_ns=0, recovery_ns=0, guard_save_ns=0)
                  for src in AdaptiveBenefit.sources}
        m["by_source"] = counts
        pending = []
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
            draft, orders, source, reason = self.table.propose(
                output, req.limit-len(output)-1, self.fixed, self.cpu.eog,
                getattr(req, "turn", 1), m, screen=self.opt == "full")
            m["draft_ns"] += clock() - start
            at = len(output)
            if draft:
                start = clock()
                if self.adaptive and self.gain.bytes:
                    source = self.gain.classify(self.table, output, draft, orders, source)
                origin = counts[source]
                origin["opportunities"] += 1
                fresh = self.buffer.data is None or len(self.buffer.data) < self.cpu.size()
                if self.gate.state == "ready":
                    length, gain = self.gain.choose(
                        source, draft, fresh, self.cpu.eog, probe=origin["opportunities"] == 1)
                else:
                    # No rollback or speedup is possible on the scalar path.
                    length, gain = len(draft), 0.0
                m["decision_ns"] += clock() - start
                m["gain_trials"] += 1
                m["gain_skips"] += int(not length)
                m["shortened"] += int(0 < length < len(draft))
                origin["shortened"] += int(0 < length < len(draft))
                origin["skips"] += int(not length)
                before = {f:m[f] for f in ("batches", "proposed", "accepted", "mismatches",
                                           "verify_ns", "recovery_ns", "guard_save_ns")}
                sent = length and self.verify_draft(
                    output, pos+len(output)-1, draft[:length], orders[:length],
                    req.limit, emit_token, m)
                if self.gain.bytes:
                    # The number of confirmed tokens can change during verification.
                    pending.append((at, draft, source, length if sent else 0))
                if sent:
                    for field, value in before.items():
                        origin[field] += m[field] - value
                    m["predicted_steps"] += gain
                    continue
                if length:
                    m["budget_skips"] += 1
                    origin["budget"] += 1
            else:
                m[reason or "misses"] += 1
            start = clock()
            actual = self.cpu.feed([output[-1]], pos+at-1)
            m["serial_ns"] += clock() - start
            m["serial_steps"] += 1
            emit_token(actual)
            output.append(actual)

        start = clock()
        self.gain.finish(output, pending, m)
        m["expired"], m["evicted"] = self.table.learn(output)
        m.update(backend_state=self.gate.state,
                 update_ns=clock()-start, generated=len(output), entries=self.table.live,
                 live_bytes=self.table.live * ROW.size, retained=self.used,
                 buffer_bytes=self.buffer.charge, prefix_bytes=sum(self.policy.sizes.values()))
        if self.used != m["prefix_bytes"] + self.buffer.charge + self.aux_bytes:
            raise RuntimeError("unbalanced snapshot budget")
