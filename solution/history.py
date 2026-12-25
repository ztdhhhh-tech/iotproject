"""Output-relative transition support. All writes happen after the final token."""
import struct
import sys

from solution.transitions import DRAFT, HEADER, MAX_ORDER, ROW, TTL, Transitions, key_of

PAIR = struct.Struct("<ii")
SLOTS = 63                 # 1..63, the first output has already been confirmed


class History(Transitions):
    slots = SLOTS

    def __init__(self, session, enabled):
        super().__init__(session)
        self.positions = None
        self.position_bytes = 0
        n = TTL * SLOTS * PAIR.size
        if enabled and n + HEADER <= session.budget // 128:
            session.reserve(n + HEADER)
            self.positions = bytearray(n)
            self.position_bytes = sys.getsizeof(self.positions)
            assert self.position_bytes == n + HEADER
            self.bytes += self.position_bytes

    def learn(self, output):
        if self.positions is not None:
            start = self.round % TTL * SLOTS
            for i in range(SLOTS):
                # Invalidate the tail when a shorter result replaces a long row.
                a, b = output[i:i+2] if i+1 < len(output) else (-1, -1)
                PAIR.pack_into(self.positions, (start+i)*PAIR.size, a, b)
        return super().learn(output)

    def votes(self, at, prev):
        counts = {}
        if self.positions is not None and 1 <= at <= SLOTS:
            for j in range(min(TTL, self.round)):
                a, b = PAIR.unpack_from(self.positions, (j*SLOTS+at-1)*PAIR.size)
                if a == prev:
                    counts[b] = counts.get(b, 0) + 1
        return counts

    def successors(self, context, order):
        key = key_of(context, order)
        found = {}
        for p in self.offsets(key):
            row = ROW.unpack_from(self.data, p)
            if row[5] and row[:4] == key:
                found[row[4]] = row[6]
        return found

    def recent_pair(self, output, turn, eog):
        """Rare four-token continuations need a unique third-order witness too."""
        if len(output) < MAX_ORDER or turn < 2:
            return []
        pair = []
        for _ in range(DRAFT):
            ctx = output[-MAX_ORDER:] + pair
            high = self.successors(ctx, MAX_ORDER)
            if len(high) != 1 or high.keys() != self.successors(ctx, MAX_ORDER-1).keys():
                return []
            tok, last = next(iter(high.items()))
            if self.round - last >= turn - 1 or eog(tok):
                return []
            pair.append(tok)
        return pair

    def propose(self, output, room, fixed, eog, turn, m, screen=True):
        d, orders = self.draft(output, room, fixed, eog)
        if fixed or not self.live or room <= 0:
            return d, orders, "base", None
        reason = self.risk(output, d[0], orders[0]) if d and screen else None
        if reason:
            d, orders = [], []
        if self.positions is None:
            return d, orders, "base", reason

        # A new ticket cannot use the single-observation exception from an old one.
        if not d and room >= DRAFT:
            pair = self.recent_pair(output, turn, eog)
            if pair:
                m["recent_pairs"] += 1
                return pair, [MAX_ORDER]*DRAFT, "recent", None

        selected, levels = [], []
        source = "base"
        for j in range(min(room, DRAFT)):
            at = len(output) + j
            prev = selected[-1] if selected else output[-1]
            if j < len(d) and (at > SLOTS or orders[j] > 2):
                guess, order = d[j], orders[j]
            elif at > SLOTS:
                break
            else:
                votes = self.votes(at, prev)
                if j < len(d) and d[j] in votes:
                    guess, order = d[j], orders[j]
                    if source == "base":
                        source = "aligned"
                    m["corroborated"] += 1
                else:
                    if j < len(d):
                        m["truncated"] += 1
                    if len(votes) != 1:
                        break
                    guess, count = next(iter(votes.items()))
                    if count < 2 or self.successors([prev], 1).keys() != votes.keys():
                        break
                    order = 1
                    source = "extension"
                    m["extensions"] += 1
            selected.append(guess)
            levels.append(order)
            if eog(guess):
                break
        return selected, levels, source, None if selected else reason
