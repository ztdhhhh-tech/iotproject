"""Session-local qualification at a real draft. No synthetic prefill or host allowlist."""
import os
import sys
from solution.transitions import HEADER

PENDING, READY, BLOCKED = range(3)
FAULTS = (RuntimeError, MemoryError, OSError, ValueError, AttributeError, TypeError, OverflowError)


class BackendGate:
    """The only fast operation is a finishing width-three prediction.

    READY never grants permission to carry batched state to another forward.
    audit measures every affordable candidate, including shorter drafts.
    """
    def __init__(self, session):
        self.mode = os.getenv("F10_SAFETY", "auto")
        if self.mode not in ("auto", "serial", "audit", "recheck"):
            raise ValueError("F10_SAFETY must be auto, serial or audit")
        self.data = None
        self.bytes = 0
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

    def pass_width(self, width):
        if width == 3 and self.state == "pending":
            self.data[0] = READY

    def route(self, width, remaining, m):
        if self.state == "serial":
            return "scalar"
        if self.mode in ("audit", "recheck"):
            return "probe"
        if width == 3:
            if self.state == "pending" and not (m["probe_calls"] or m["probe_skips"]):
                return "probe"
            if self.state == "ready" and remaining == width:
                return "terminal"
        return "scalar"

    def begin(self, m):
        m.update(safety=self.mode, safety_bytes=self.bytes, probe_calls=0, probe_widths=0,
                 probe_ns=0, probe_peak=0, probe_failures=0, probe_reason="",
                 probe_passes=0, probe_skips=0, scalar_batches=0, scalar_rejections=0,
                 recovery_steps=0, batch_errors=0, terminal_batches=0, tail_retries=0,
                 guard_save_errors=0, guard_restore_errors=0, prefix_save_errors=0,
                 prefix_restore_errors=0, fork_switch=0, late_switch=0,
                 scalar_feed_ns=0, scalar_feed_calls=0, tail_calls=0, tail_ns=0,
                 branch_mode=m.get("branch_mode", "full"))
