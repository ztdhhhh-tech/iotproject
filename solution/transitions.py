"""Bounded cross-turn transition counts. Only completed outputs enter this table."""
import struct
import sys

# Four right-aligned context token IDs (-1 for padding), successor, count, last update.
ROW = struct.Struct("<4i3I")
WAYS = 8
MAX_BUCKETS = 512
TTL = 16
MAX_ORDER = 4
# The known seed adds one position. At width 4 and 5 the bundled CPU backend
# diverged from single-token state even when the batch's greedy IDs matched.
DRAFT = 2
HEADER = sys.getsizeof(bytearray()) + 1  # bytearray(n) also owns a trailing NUL


def key_of(tokens, k):
    return (-1,) * (MAX_ORDER - k) + tuple(tokens[-k:])


class Transitions:
    """Eight-way set associative storage. Compare full keys even on hash collision."""

    def __init__(self, session):
        limit = session.budget // 64
        self.buckets = max(0, min(MAX_BUCKETS, (limit - HEADER) // (WAYS * ROW.size)))
        size = self.buckets * WAYS * ROW.size
        self.bytes = size + HEADER if size else 0
        self.live = self.round = 0
        self.data = None
        if size:
            session.reserve(self.bytes)
            self.data = bytearray(size)
            assert sys.getsizeof(self.data) == self.bytes

    def offsets(self, key):
        start = hash(key) % self.buckets * WAYS * ROW.size
        return range(start, start + WAYS * ROW.size, ROW.size)

    def add(self, key, successor):
        empty = victim = oldest = None
        for p in self.offsets(key):
            row = ROW.unpack_from(self.data, p)
            if not row[5]:
                empty = p
            elif row[:4] == key and row[4] == successor:
                ROW.pack_into(self.data, p, *key, successor, min(row[5]+1, 65535), self.round)
                return 0
            elif oldest is None or (row[6], row[5]) < oldest:
                oldest, victim = (row[6], row[5]), p
        if empty is not None:
            self.live += 1
            victim = empty
        ROW.pack_into(self.data, victim, *key, successor, 1, self.round)
        return int(empty is None)

    def learn(self, output):
        """Expire once per completed round. Never create transitions across outputs."""
        self.round += 1
        if not self.buckets:
            return 0, 0
        expired = evicted = 0
        if self.round > TTL:
            for i, row in enumerate(ROW.iter_unpack(self.data)):
                if row[5] and self.round - row[6] >= TTL:
                    ROW.pack_into(self.data, i * ROW.size, 0, 0, 0, 0, 0, 0, 0)
                    expired += 1
            self.live -= expired
        for i in range(1, len(output)):
            for k in range(1, min(i, MAX_ORDER) + 1):
                evicted += self.add(key_of(output[i-k:i], k), output[i])
        return expired, evicted

    def evidence(self, key):
        total = top = 0
        pick = None
        for p in self.offsets(key):
            row = ROW.unpack_from(self.data, p)
            if row[5] and row[:4] == key:
                total += row[5]
                if row[5] > top:
                    top, pick = row[5], row[4]
        # Require at least two observations for the winner and 80% of all votes.
        return (pick if top >= 2 and 5 * top >= 4 * total else None), top

    def best(self, key):
        return self.evidence(key)[0]

    def risk(self, output, first, order):
        """Gate before a snapshot. A wrong first guess invalidates the whole batch."""
        if order == 1 and len(output) > 1:
            # Only a one-token suffix survived despite a longer history.
            return "weak_first"
        if order > 2:
            _, votes = self.evidence(key_of(output, order))
            if votes < 3 and self.best(key_of(output, 2)) != first:
                # Sparse long-context evidence needs a corroborating shorter vote.
                return "unconfirmed"
        return None

    def draft(self, output, room, fixed, eog):
        if not self.live or room <= 0:
            return [], []
        context = output[-MAX_ORDER:]
        ids, orders = [], []
        for _ in range(min(room, DRAFT)):
            if fixed and len(context) < fixed:
                break
            choices = (fixed,) if fixed else range(min(len(context), MAX_ORDER), 0, -1)
            for k in choices:
                guess = self.best(key_of(context, k))
                if guess is not None:
                    break
            else:
                break
            ids.append(guess)
            orders.append(k)
            if eog(guess):
                break
            context.append(guess)
        return ids, orders
