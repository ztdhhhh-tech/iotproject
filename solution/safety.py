"""Measured, session-local qualification of the decode path on a real prefix."""
from hashlib import sha256
import os
import sys
from time import perf_counter_ns as clock

from solution.transitions import HEADER

PENDING, READY, BLOCKED = range(3)


class BackendGate:
    """No speculative output or cached predictions are used by the probe."""

    def __init__(self, session):
        self.mode = os.getenv("F10_SAFETY", "auto")
        if self.mode not in ("auto", "serial", "recheck"):
            raise ValueError("F10_SAFETY must be auto, serial or recheck")
        self.data = None
        self.bytes = 0
        # The one reusable verdict has an explicit charge including the object.
        if self.mode != "serial" and session.budget - session.used >= HEADER + 1:
            self.bytes = HEADER + 1
            session.reserve(self.bytes)
            self.data = bytearray(1)
            assert sys.getsizeof(self.data) == self.bytes

    @property
    def state(self):
        return ("pending", "ready", "serial")[self.data[0] if self.data else BLOCKED]

    def disable(self):
        if self.data is not None:
            self.data[0] = BLOCKED

    def begin(self, m):
        if self.mode == "recheck" and self.state == "ready":
            self.data[0] = PENDING
        m.update(safety=self.mode, safety_bytes=self.bytes, probe_calls=0, probe_widths=0,
                 probe_ns=0, probe_peak=0, probe_failures=0, probe_reason="",
                 scalar_batches=0, scalar_rejections=0, recovery_steps=0, batch_errors=0)

    @staticmethod
    def fingerprint(session, m):
        cpu = session.cpu
        n = cpu.size()
        charge = n + HEADER
        if n <= 0 or charge > session.budget - session.used:
            return None
        session.reserve(charge)
        try:
            m["probe_peak"] = max(m["probe_peak"], charge)
            # Retain only the digest while restoring the other path. Never keep
            # two extra model states, or evict a prefix to perform a test.
            block = cpu.save(n)
            if len(block) != n:
                raise RuntimeError("incomplete probe snapshot")
            return n, sha256(block).digest()
        finally:
            session.release(charge)

    def qualify(self, session, key, ids):
        """Before the real suffix prefill, try its first 2 and 3 inputs.

        The charged prefix is the common starting point. The probe is discarded
        even on success. No extra attention state crosses into the real request.
        """
        cpu, m = session.cpu, session.metrics
        if self.state != "pending" or key is None or len(ids) < 3:
            return
        start = clock()
        pos = len(key)
        prefix = session.blocks[key]
        m["probe_calls"] += 1

        def reset():
            cpu.clear()
            cpu.restore(prefix, pos)

        try:
            for width in (2, 3):
                m["probe_widths"] += 1
                inputs = ids[:width]
                reset()
                expected = tuple(cpu.feed([t], pos+i) for i, t in enumerate(inputs))
                first = self.fingerprint(session, m)
                if first is None:
                    m["probe_reason"] = "space"
                    return
                reset()
                actual = tuple(cpu.predict_many(inputs, pos))
                if expected != actual:
                    self.disable()
                    m["probe_reason"] = "prediction-" + str(width)
                    return
                second = self.fingerprint(session, m)
                if second is None:
                    m["probe_reason"] = "space"
                    return
                if first != second:
                    self.disable()
                    m["probe_reason"] = "state-" + str(width)
                    return
            self.data[0] = READY
            m["probe_reason"] = "passed"
        except (RuntimeError, MemoryError, AttributeError, TypeError):
            self.disable()
            m["probe_reason"] = "backend-error"
        finally:
            try:
                reset()
            except RuntimeError:
                # Rebuild the same two-part prefill boundary if restore failed.
                self.disable()
                m["probe_reason"] = "restore-error"
                cpu.clear()
                cpu.feed(key, 0)
            m["probe_failures"] = int(self.state == "serial")
            m["probe_ns"] += clock() - start
