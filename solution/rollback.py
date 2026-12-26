"""One charged rollback buffer per Session. Never retain valid speculative state."""
import sys

from solution.transitions import HEADER


class RollbackBuffer:
    def __init__(self):
        self.data = None
        self.charge = 0

    def release(self, session):
        self.data = None
        session.release(self.charge)
        self.charge = 0

    def acquire(self, session, n, metrics, *, extra=None, leave=0):
        """Reuse storage, not contents. Never displace the most recent prefix."""
        if self.data is not None and len(self.data) >= n:
            metrics["buffer_hits"] += 1
            return True
        sizes = session.policy.sizes
        protected = sizes[next(reversed(sizes))] if sizes else 0
        available = session.budget - session.aux_bytes - protected
        if extra is not None:
            available = session.budget - session.used + self.charge - leave
        if n + HEADER > available:
            return False
        if self.charge:
            self.release(session)
            metrics["buffer_drops"] += 1
        minimum = n + HEADER
        while session.used + minimum > session.budget:
            session.evict(next(iter(sizes)))
            metrics["guard_evictions"] += 1
        # Grow only into free space. Do not evict a prefix for spare capacity.
        total = min(session.budget - session.used - leave, minimum + (n // 8 if extra is None else extra))
        session.reserve(total)
        try:
            block = bytearray(total - HEADER)
            if sys.getsizeof(block) != total:
                raise RuntimeError("bytearray accounting differs from this Python runtime")
        except BaseException:
            session.release(total)
            raise
        self.data = block
        self.charge = total
        metrics["buffer_allocs"] += 1
        metrics["allocated_bytes"] += total
        return True

    def write(self, cpu, n):
        # Serialization length must equal cpu.size() even if capacity is larger.
        view = memoryview(self.data)[:n]
        cpu.save_into(view)
        return view
