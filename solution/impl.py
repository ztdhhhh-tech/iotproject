"""F10 V6: live decode checks, terminal-only batches, full-prefix fork admission."""
import os
from time import perf_counter_ns as clock

from policy import Baseline
from runtime import Session
from solution.rollback import RollbackBuffer
from solution.transitions import HEADER, MAX_ORDER, ROW
from solution.history import History
from solution.gain import AdaptiveBenefit, Benefit
from solution.safety import BackendGate, FAULTS


class PrefixMiss(Exception):
    """An unusable prefix before any output was emitted."""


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
        self.retry = False
        self.retry_ns = 0
        self.plain = int(os.getenv("F10_PLAIN", "0"))
        self.branch_mode = os.getenv("F10_BRANCH", "full")
        if self.branch_mode not in ("full", "half") or self.plain not in (0, 1):
            raise ValueError("invalid F10_BRANCH or F10_PLAIN")
        self.boundary = 0

    def tokenize(self, req):
        m = self.metrics
        self.gate.begin(m)
        m.update(branch_mode=self.branch_mode, plain=self.plain,
                 prefix_restore_errors=int(self.retry), prefix_retry_ns=self.retry_ns)
        key, tail = super().tokenize(req)
        self.boundary = len(key)
        return key, tail

    def infer(self, req, emit_token):
        # Session.infer computes reused before restore_cache. Only a failed
        # restore, strictly before the first emission, may restart that path.
        self.retry = False
        self.retry_ns = 0
        started = clock()
        try:
            return super().infer(req, emit_token)
        except PrefixMiss:
            self.retry = True
            self.retry_ns = clock() - started
            return super().infer(req, emit_token)
        finally:
            self.retry = False

    def restore_cache(self, req, matched):
        recent = next(reversed(self.policy.sizes))
        try:
            super().restore_cache(req, matched)
        except FAULTS as exc:
            self.cpu.clear()
            self.evict(matched)
            self.gate.disable()
            if self.buffer.charge:
                self.buffer.release(self)
            raise PrefixMiss from exc
        if self.protect:
            if matched == recent:
                self.hot_hits += 1
            else:
                self.hot_hits = 0
                self.window = 2
                self.metrics["revisit"] = 1
                self.grace = self.cooldown = 0

    def save_cache(self, req, key):
        if self.retry:
            return
        try:
            if key not in self.blocks:
                size = self.cpu.size()
                room = self.budget - self.aux_bytes - size
                if self.protect and self.blocks:
                    recent = next(reversed(self.policy.sizes))
                    if self.policy.sizes[recent] <= room:
                        # A proper prefix is an extension or truncation, not a
                        # sibling. Compare the entire overlapping token range.
                        span = min(len(recent), len(key))
                        half = (span+1)//2
                        different = recent[:half] != key[:half]
                        late = not different and recent[half:span] != key[half:span]
                        sibling = self.branch_mode == "full" and late
                        if self.hot_hits >= 2:
                            self.window = 2
                            self.metrics["hot_switch"] = 1
                        elif (self.admission and getattr(req, "turn", 1) > 1
                              and (sibling or (different and not (self.window or self.cooldown)))):
                            self.grace = self.window = 2
                            self.metrics["early_switch"] = 1
                        if self.admission and (different or sibling) and self.window:
                            self.metrics["fork_switch"] = 1
                            self.metrics["late_switch"] = int(late)
                self.hot_hits = 0
                if self.window and self.blocks:
                    keep = self.policy.sizes[next(reversed(self.policy.sizes))]
                    if keep <= room:
                        room -= keep
                if self.buffer.charge and self.buffer.charge > room:
                    self.metrics["reclaimed_bytes"] = self.buffer.charge
                    self.buffer.release(self)
                    self.metrics["prefix_reclaims"] = 1
            super().save_cache(req, key)
            if key in self.blocks and len(self.blocks[key]) != self.policy.sizes[key]:
                raise RuntimeError("truncated prefix snapshot")
        except FAULTS:
            # save_prefix reserves before cpu.save. Remove any partly installed
            # block and undo only bytes not owned by surviving cache entries.
            self.blocks.pop(key, None)
            self.policy.sizes.pop(key, None)
            owned = self.aux_bytes + self.buffer.charge + sum(self.policy.sizes.values())
            self.release(self.used - owned)
            self.metrics["prefix_save_errors"] = 1
            self.cpu.clear()
            self.cpu.feed(key, 0)

    def rebuild(self, pos, output):
        """Recreate the canonical state immediately before the pending token."""
        ids = self.input_tokens
        self.cpu.clear()
        self.cpu.feed(ids[:self.boundary], 0)
        self.cpu.feed(ids[self.boundary:], self.boundary)
        for i, token in enumerate(output[:pos-len(ids)]):
            self.cpu.feed([token], len(ids)+i)

    def restore_guard(self, guard, pos, output, m):
        started = clock()
        self.cpu.clear()
        try:
            self.cpu.restore(guard, pos)
        except FAULTS:
            # The confirmed suffix preceding the seed is the only replayable
            # text. Preserve the official two prefill boundaries and positions.
            self.gate.disable()
            m["guard_restore_errors"] += 1
            m["probe_reason"] = "guard-restore-error"
            self.rebuild(pos, output)
        elapsed = clock() - started
        m["guard_restore_ns"] += elapsed
        m["recovery_ns"] += elapsed

    def guard(self, n, probe, m):
        # A probe also needs its post-state. Do not evict even the least
        # recent prefix for a speculative operation. Compare before growing.
        available = self.budget - self.used + self.buffer.charge
        need = n + HEADER
        if n <= 0 or need * (2 if probe else 1) > available:
            if m["protected"]:
                m["guard_shortfall"] = max(m["guard_shortfall"], need - available)
                m["protection_skips"] += 1
            return None
        if probe and self.buffer.charge + need > available:
            self.buffer.release(self)
        hits = m["buffer_hits"]
        start = clock()
        try:
            ok = self.buffer.acquire(self, n, m, extra=n//100 if probe else n//32,
                                     leave=need if probe else 0)
            if not ok:
                return None
            view = self.buffer.write(self.cpu, n)
            m["guard_peak"] = max(m["guard_peak"], n)
            m["written_bytes"] += n
            return view
        finally:
            elapsed = clock() - start
            self.observe(m, "reuse" if m["buffer_hits"] > hits else "allocate", elapsed)
            m["guard_save_ns"] += elapsed

    def snapshot(self, m):
        n = self.cpu.size()
        charge = n + HEADER
        if n <= 0 or charge > self.budget-self.used:
            return None, 0
        self.reserve(charge)
        try:
            m["probe_peak"] = max(m["probe_peak"], charge)
            data = self.cpu.save(n)
            if len(data) != n:
                raise RuntimeError("truncated probe snapshot")
            return data, charge
        except BaseException:
            self.release(charge)
            raise

    def compare(self, post, predictions, confirmed, width, m):
        if tuple(confirmed) != predictions[:len(confirmed)]:
            self.gate.disable()
            m["probe_reason"] = "prediction-" + str(width)
        elif len(confirmed) < width:
            # A rejected or stopped draft cannot qualify a continuation.
            m["probe_reason"] = "incomplete"
        elif post is None:
            m["probe_reason"] = "space"
        else:
            n = self.cpu.size()
            if n != len(post):
                equal = False
            elif n + HEADER > self.budget-self.used+self.buffer.charge:
                m["probe_reason"] = "space"
                return
            else:
                if not self.buffer.acquire(self, n, m, extra=0):
                    m["probe_reason"] = "space"
                    return
                self.buffer.write(self.cpu, n)
                # startswith compares exactly n initialized bytes without a copy.
                equal = self.buffer.data.startswith(post)
            if not equal:
                self.gate.disable()
                m["probe_reason"] = "state-" + str(width)
            else:
                self.gate.pass_width(width)
                m["probe_reason"] = "passed"
                m["probe_passes"] += 1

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
            delta = clock()-start
            elapsed += delta
            m["scalar_feed_ns"] += delta
            m["scalar_feed_calls"] += 1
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

    def terminal_witness(self, output, draft):
        """Independently predict the last row, which would otherwise be unchecked."""
        ctx = output[-MAX_ORDER:]+draft
        third, _ = self.table.draft(ctx, 1, self.fixed, self.cpu.eog)
        if third:
            return third[0]
        if self.fixed or self.plain or self.current_turn < 2 or len(ctx) < MAX_ORDER:
            return None
        high = self.table.successors(ctx, MAX_ORDER)
        if len(high) == 1 and high.keys() == self.table.successors(ctx, MAX_ORDER-1).keys():
            token, observed = next(iter(high.items()))
            if self.table.round - observed < self.current_turn-1:
                return token
        return None

    def verify_draft(self, output, pos, draft, orders, limit, emit, m):
        width = len(draft)+1
        route = self.gate.route(width, limit-len(output), m)
        if route == "terminal":
            tick = clock()
            witness = self.terminal_witness(output, draft)
            m["draft_ns"] += clock()-tick
            if witness is None:
                m["witness_missing"] += 1
                route = "scalar"
        if route == "scalar":
            return self.verify_serial(output, pos, draft, orders, emit, m)
        probe = route == "probe"
        started = clock()
        try:
            guard = self.guard(self.cpu.size(), probe, m)
        except FAULTS:
            m["guard_save_errors"] += 1
            m["probe_reason"] = "guard-save-error"
            self.gate.disable()
            if self.buffer.charge:
                self.buffer.release(self)
            self.rebuild(pos, output)
            m["recovery_feed_ns"] += clock()-started
            m["recovery_ns"] = m["guard_restore_ns"] + m["recovery_feed_ns"]
            return self.verify_serial(output, pos, draft, orders, emit, m)
        if guard is None:
            m["probe_skips"] += int(probe)
            if probe:
                m["probe_reason"] = "space"
            m["skip_ns"] += clock()-started
            return False
        before = len(output)
        post, charge = None, 0
        if probe:
            m["probe_calls"] += 1
            m["probe_widths"] += 1
        try:
            tick = clock()
            predictions = None
            try:
                preds = tuple(self.cpu.predict_many([output[-1]]+draft, pos))
                if len(preds) != width or any(type(t) is not int or not 0 <= t < 2**31 for t in preds):
                    raise RuntimeError("invalid predictions")
                predictions = preds
            except FAULTS:
                self.gate.disable()
                m["batch_errors"] += 1
                m["probe_reason"] = "batch-error"
            elapsed = clock() - tick
            if not probe and predictions is not None:
                m["tail_calls"] += 1
                m["witness_checked"] += 1
                m["tail_ns"] += elapsed
                # All guesses match, including their ordering. There will be
                # no subsequent forward and Session.infer will clear this state.
                if (before+width == limit and tuple(draft+[witness]) == predictions
                        and not any(self.cpu.eog(t) for t in draft)):
                    self.record_draft(before, draft, orders, elapsed, m)
                    m["terminal_batches"] += 1
                    m["witness_matched"] += 1
                    m["bonuses"] += 1
                    for order in orders:
                        m["accepted"] += 1
                        m[f"accepted_{order}"] += 1
                    for t in predictions:
                        emit(t)
                        output.append(t)
                    return True
                m["tail_retries"] += 1
                m["witness_rejected"] += 1
            if probe and predictions is not None:
                try:
                    post, charge = self.snapshot(m)
                except FAULTS:
                    self.gate.disable()
                    m["guard_save_errors"] += 1
                    m["probe_reason"] = "post-save-error"
            # No speculative output was sent on this path, even on rejection.
            self.restore_guard(guard, pos, output, m)
            del guard
            extra = clock()-started
            self.verify_serial(output, pos, draft, orders, emit, m, elapsed)
            if not probe and predictions is not None:
                confirmed = output[before:]
                if tuple(confirmed) != predictions[:len(confirmed)]:
                    self.gate.disable()
                    m["probe_reason"] = "terminal-prediction"
            if probe:
                tick = clock()
                if self.gate.state != "serial":
                    try:
                        self.compare(post, predictions, output[before:], width, m)
                    except FAULTS:
                        self.gate.disable()
                        m["guard_save_errors"] += 1
                        m["probe_reason"] = "compare-error"
                        if len(output) < limit and not self.cpu.eog(output[-1]):
                            recover = clock()
                            self.rebuild(pos+len(output)-before, output)
                            m["recovery_feed_ns"] += clock()-recover
                            m["recovery_ns"] = m["guard_restore_ns"] + m["recovery_feed_ns"]
                m["probe_failures"] += int(self.gate.state == "serial")
                # Only incremental time. Actual single-token work was necessary
                # anyway. Probe time overlaps verify, guard and restore counters.
                m["probe_ns"] += extra + clock()-tick
            return True
        finally:
            if charge:
                post = None
                self.release(charge)
            if self.buffer.charge and (self.gate.state == "serial" or self.opt == "legacy"):
                self.buffer.release(self)

    def decode(self, req, token, pos, emit_token):
        m = self.metrics
        self.current_turn = getattr(req, "turn", 1)
        m.update(witness_missing=0, witness_checked=0, witness_matched=0, witness_rejected=0)
        if "safety" not in m:
            self.gate.begin(m)
            m.update(branch_mode=self.branch_mode, plain=self.plain)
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
            remaining = req.limit-len(output)
            # Do not advance beyond a prospective three-input finishing window.
            room = remaining-1 if remaining <= 3 else remaining-4
            if self.plain:
                draft, orders = self.table.draft(output, room, self.fixed, self.cpu.eog)
                source, reason = "base", None
            else:
                draft, orders, source, reason = self.table.propose(
                    output, room, self.fixed, self.cpu.eog, getattr(req, "turn", 1),
                    m, screen=self.opt == "full")
            m["draft_ns"] += clock() - start
            at = len(output)
            if draft:
                start = clock()
                if not self.plain and self.adaptive and self.gain.bytes:
                    source = self.gain.classify(self.table, output, draft, orders, source)
                origin = counts[source]
                origin["opportunities"] += 1
                length, gain = len(draft), 0.0
                if self.gate.route(length+1, remaining, m) == "terminal":
                    choice, gain = self.gain.choose(
                        source, draft, self.buffer.data is None, self.cpu.eog,
                        probe=origin["opportunities"] == 1)
                    if choice != length:
                        length, gain = 0, 0.0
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
        # Separate ordinary scalar verification from the cost of a physical
        # batch. Mixing these would train the gate on its fallback path.
        obs = dict(m)
        obs["serial_steps"] += m["scalar_feed_calls"]
        obs["serial_ns"] += m["scalar_feed_ns"]
        obs["verify1_calls"] = obs["verify1_ns"] = 0
        obs["verify2_calls"], obs["verify2_ns"] = m["tail_calls"], m["tail_ns"]
        obs["batches"] = m["tail_calls"]
        self.gain.finish(output, pending, obs)
        for field in ("estimated_step_ns", "shadow_checked", "shadow_hits", "allocation_horizon"):
            m[field] = obs[field]
        m["expired"], m["evicted"] = self.table.learn(output)
        m.update(backend_state=self.gate.state,
                 update_ns=clock()-start, generated=len(output), entries=self.table.live,
                 live_bytes=self.table.live * ROW.size, retained=self.used,
                 buffer_bytes=self.buffer.charge, prefix_bytes=sum(self.policy.sizes.values()))
        if self.used != m["prefix_bytes"] + self.buffer.charge + self.aux_bytes:
            raise RuntimeError("unbalanced snapshot budget")
