"""A bounded online benefit model. No token identities survive in this model."""
import sys

from solution.transitions import HEADER

SOURCES = ("base", "aligned", "extension", "recent")
# Seven cost estimates: serial, verify widths 2/3, recovery widths 2/3,
# reused and freshly allocated guards. Each source has two hit/trial pairs.
PRIORS = (1.65, 2.25, 1.65, 2.20, 0.07, 0.44)
COSTS = 7
SIZE = (COSTS + 4*len(SOURCES))*8


class Benefit:
    def __init__(self, session, enabled):
        self.bytes = 0
        self.data = None
        if enabled and SIZE + HEADER <= session.budget // 64:
            session.reserve(SIZE + HEADER)
            self.data = bytearray(SIZE)
            self.bytes = sys.getsizeof(self.data)
            assert self.bytes == SIZE + HEADER

    def choose(self, source, draft, fresh, eog):
        """Expected savings for direct, one and two drafts, in units of one feed."""
        if self.data is None:
            return len(draft), 0.0
        a = memoryview(self.data).cast("d")
        slot = COSTS + 4*SOURCES.index(source)
        # Conditional probabilities: position 2 only follows a correct position 1.
        prior = 4 if source == "recent" else 9
        p, q = [(prior+a[i])/(prior+1+a[i+1]) for i in (slot, slot+2)]
        # Warm start with relative costs, not model-specific absolute milliseconds.
        v1, v2, r0, r1, save, alloc = [a[i] or default for i, default in
            enumerate(PRIORS, 1)]
        # The buffer will be reused. Charge the one-time cost over four batches.
        cost = save + max(0.0, alloc-save)/4 if fresh else save
        gains = [0.0]
        if not eog(draft[0]):
            gains.append(2 - v1 - cost - (1-p)*r0)
            if len(draft) == 2 and not eog(draft[1]):
                gains.append(2 + p - v2 - cost - (1-p)*r0 - p*(1-q)*r1)
        best = max(range(len(gains)), key=gains.__getitem__)
        return best, gains[best]

    def finish(self, output, pending, m):
        """Score even skipped proposals, but learn costs only from actual calls."""
        if self.data is None:
            return
        a = memoryview(self.data).cast("d")
        for i in range(COSTS, len(a)):
            a[i] *= 0.95
        for pos, draft, source, sent in pending:
            slot = COSTS + 4*SOURCES.index(source)
            for j, guess in enumerate(draft):
                if pos+j >= len(output):
                    break
                correct = guess == output[pos+j]
                a[slot+2*j] += int(correct)
                a[slot+2*j+1] += 1
                if j >= sent:
                    m["shadow_checked"] += 1
                    m["shadow_hits"] += int(correct)
                if not correct:
                    break
        if m["serial_steps"]:
            t = m["serial_ns"]/m["serial_steps"]
            a[0] = (0.8*a[0] + 0.2*t) if a[0] else t
        if not a[0]:
            return
        # Blend normalized observations across completed turns. Clip individual
        # outliers so a single scheduling pause cannot permanently close the gate.
        for i, name in enumerate(("verify1", "verify2", "recover0", "recover1",
                                  "reuse", "allocate"), 1):
            if m[name+"_calls"]:
                x = m[name+"_ns"]/m[name+"_calls"]/a[0]
                x = min(4.0, max(0.001, x))
                a[i] = 0.8*a[i]+0.2*x if a[i] else x
            elif a[i]:
                # Re-open a path slowly if its old timing is no longer observed.
                a[i] = 0.95*a[i] + 0.05*PRIORS[i-1]
        m["estimated_step_ns"] = round(a[0])
