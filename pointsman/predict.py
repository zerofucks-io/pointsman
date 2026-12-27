"""Learned answer lengths and an approximate picture of each node's prefix cache."""
import bisect
import hashlib
from collections import OrderedDict

BLOCK_CHARS = 256          # prefix matching granularity
CHARS_PER_TOKEN = 4        # rough estimate, used when the client sends text


class Lengths:
    """Distribution of answer lengths seen so far."""

    def __init__(self, keep=1000):
        self.keep = keep
        self.recent, self.sorted, self.tail = [], [], [0]
        self.count = 0

    def add(self, n):
        self.recent.append(n)
        self.count += 1
        if self.count % 25 == 0 or self.count == 10:
            self.recent = self.recent[-self.keep:]
            self.sorted = sorted(self.recent)
            total, self.tail = 0, [0]
            for v in reversed(self.sorted):
                total += v
                self.tail.append(total)

    def remaining(self, done):
        """Expected tokens still to come for an answer that is `done` tokens long."""
        k = len(self.sorted) - bisect.bisect_right(self.sorted, done)
        if k < 5:
            return max(32.0, 256.0 - done if not self.sorted else 0.3 * done)
        return self.tail[k] / k - done

    def surely(self, done, share=0.1):
        """Tokens that all but `share` of such answers still produce."""
        i = bisect.bisect_right(self.sorted, done)
        k = len(self.sorted) - i
        if k < 5:
            return 0.1 * self.remaining(done)
        return self.sorted[i + int(k * share)] - done


def blocks(text):
    """Hash chain over fixed-size pieces: block i stands for the whole prefix up to it."""
    h, out = hashlib.blake2b(digest_size=8), []
    for i in range(0, len(text) - BLOCK_CHARS + 1, BLOCK_CHARS):
        h.update(text[i:i + BLOCK_CHARS].encode("utf-8", "surrogatepass"))
        out.append(h.copy().digest())
    return out


class PrefixIndex:
    """What was recently sent to one node. A guess: it does not see vLLM's evictions."""

    def __init__(self, capacity_tokens):
        self.capacity = max(1, capacity_tokens * CHARS_PER_TOKEN // BLOCK_CHARS)
        self.seen = OrderedDict()

    def match(self, chain):
        """Tokens of this prompt that are probably cached."""
        n = 0
        for b in chain:
            if b not in self.seen:
                break
            n += 1
        return n * BLOCK_CHARS // CHARS_PER_TOKEN

    def add(self, chain):
        for b in chain:
            self.seen[b] = None
            self.seen.move_to_end(b)
        while len(self.seen) > self.capacity:
            self.seen.popitem(last=False)

    def clear(self):
        self.seen.clear()
