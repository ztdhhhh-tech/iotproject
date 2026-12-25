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
    """V3 estimator, retained for the old-gain control."""
    sources = SOURCES
    size = SIZE
    dedup = False

    def __init__(self, session, enabled):
        self.bytes = 0
        self.data = None
        if enabled and self.size + HEADER <= session.budget // 64:
            session.reserve(self.size + HEADER)
            self.data = bytearray(self.size)
            self.bytes = sys.getsizeof(self.data)
            assert self.bytes == self.size + HEADER

    def choose(self, source, draft, fresh, eog, *, probe=False):
        """Expected savings for direct, one and two drafts, in units of one feed."""
        if self.data is None:
            return len(draft), 0.0
        a = memoryview(self.data).cast("d")
        slot = COSTS + 4*self.sources.index(source)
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
        for i in range(COSTS, COSTS+4*len(self.sources)):
            a[i] *= 0.95
        # The V4 policy only counts the first forecast of a position per
        # evidence type. A skipped draft often overlaps the next opportunity.
        counted = set() if self.dedup else None
        for pos, draft, source, sent in pending:
            slot = COSTS + 4*self.sources.index(source)
            for j, guess in enumerate(draft):
                if pos+j >= len(output):
                    break
                correct = guess == output[pos+j]
                if self.dedup:
                    if (source, pos+j) in counted:
                        if not correct:
                            break
                        continue
                    counted.add((source, pos+j))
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


class AdaptiveBenefit(Benefit):
    """Online marginal savings with bounded, evidence-specific exploration."""
    sources = SOURCES + ("fragile",)
    size = (COSTS + 4*len(sources) + 1)*8
    dedup = True

    @staticmethod
    def classify(table, output, draft, orders, source):
        # A single speculative token offers little upside. A branching unigram
        # can easily be a variable field even when one recent vote matches.
        if orders[0] == 1 and len(table.successors(output, 1)) > 1:
            return "fragile"
        if (len(draft) == 1 and table.position_bytes
                and len(output) <= table.slots
                and draft[0] not in table.votes(len(output), output[-1])):
            return "fragile"
        return source

    def choose(self, source, draft, fresh, eog, *, probe=False):
        if self.data is None:
            return len(draft), 0.0
        if eog(draft[0]):
            return 0, 0.0
        a = memoryview(self.data).cast("d")
        slot = COSTS + 4*self.sources.index(source)
        fragile = source == "fragile"
        # Conditional probabilities. Cross-checked single-observation pairs
        # start with less prior weight, so a few observations can change policy.
        prior = 2 if fragile else 5 if source == "recent" else 9
        p, q = [(prior+a[i])/(prior+1+a[i+1]) for i in (slot, slot+2)]
        v1, v2, r0, r1, save, alloc = [a[i] or default for i, default in
            enumerate(PRIORS, 1)]
        # Only the extra allocation cost is amortized. Prefix eviction is a
        # separate admission constraint and is never spread across drafts.
        horizon = max(1.0, a[-1] or 4.0)
        charge = save + max(0.0, alloc-save)/horizon if fresh else save
        one = 2 - v1 - charge - (1-p)*r0
        gains = [0.0, one]
        if len(draft) == 2 and not eog(draft[1]):
            gains.append(2+p-v2-charge-(1-p)*r0-p*(1-q)*r1)
        # One full-width cold probe for a supported source. A failure or
        # skipped-proposal observation also closes the probe window.
        if probe and not fragile and a[slot+1] == 0 and gains[-1] >= -alloc:
            return len(gains)-1, gains[-1]
        best = max(range(len(gains)), key=gains.__getitem__)
        return best, gains[best]

    def finish(self, output, pending, m):
        super().finish(output, pending, m)
        if self.data is not None and m["batches"]:
            a = memoryview(self.data).cast("d")
            # Estimate uses per allocated guard, including subsequent reuse.
            # One turn with no new allocation still contributes observed uses.
            usage = m["batches"]/max(1, m["buffer_allocs"])
            a[-1] = 0.8*(a[-1] or 4.0) + 0.2*min(16, usage)
            m["allocation_horizon"] = a[-1]
