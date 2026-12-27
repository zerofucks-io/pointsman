"""Everything the router knows about one vLLM server: its own ledger, scrapes and timings."""
import math

from .predict import PrefixIndex

BREAK_AFTER = 3          # consecutive failures that open the circuit
BREAK_FOR = 10.0         # seconds it stays open


class Speed:
    """Step time = base + per_stream * streams, plus seconds per prompt token.

    Learned from the gaps between streamed tokens and from times to first token.
    """

    def __init__(self):
        self.prompt = 1.2e-4
        self._s = [1.0, 1.0, 0.012, 1.0, 0.012]       # decayed n, x, y, xx, xy
        self.base, self.per_stream = 0.012, 5e-5

    def step(self, streams):
        return self.base + self.per_stream * streams

    def saw_gap(self, streams, gap):
        if not 0 < gap < 60:
            return
        s = self._s
        for i, v in enumerate((1.0, streams, gap, streams * streams, streams * gap)):
            s[i] = s[i] * 0.99 + v
        n, x, y, xx, xy = s
        var = xx - x * x / n
        if var > n:                                    # enough spread to fit a slope
            self.per_stream = min(0.01, max(0.0, (xy - x * y / n) / var))
        self.base = max(0.001, (y - self.per_stream * x) / n)

    def saw_first_token(self, tokens, seconds):
        if tokens >= 256 and seconds > 0:              # short prompts are mostly overhead
            sample = max(0.0, seconds - self.base) / tokens
            self.prompt = min(0.01, max(1e-6, 0.9 * self.prompt + 0.1 * sample))


class Ticket:
    """One request on one node. Every transition is safe to repeat."""

    def __init__(self, node, key, total, new, output, now, kind):
        self.node, self.key, self.kind = node, key, kind
        self.total, self.new, self.output = total, new, output
        self.start = now
        self.first = self.last = None
        self.got = 0
        self.open = True
        self.pending = new
        # a non-streaming request shows no first token, so its prefill is assumed done by then
        self.eta = now + (node.pending + new) * node.speed.prompt + node.speed.step(node.streams)

    def token(self, now, count=1):
        if not self.open:
            return
        node = self.node
        if self.first is None:
            self.first = now
            node.speed.saw_first_token(self.new + node.pending - self.pending, now - self.start)
            self._prefilled()
            node.streams += 1
        elif count == 1:
            node.speed.saw_gap(node.streams, now - self.last)
        self.got += count
        self.last = now

    def _prefilled(self):
        self.node.pending -= self.pending
        self.pending = 0

    def close(self):
        if self.open:
            self.open = False
            self._prefilled()
            if self.first is not None:
                self.node.streams -= 1
            self.node.tickets.pop(self.key, None)


class Node:
    def __init__(self, spec, cfg):
        self.url, self.role = spec.url, spec.role
        self.max_seqs, self.kv_tokens = cfg.max_seqs, cfg.kv_tokens
        self.speed = Speed()
        self.prefix = PrefixIndex(cfg.kv_tokens)
        self.tickets = {}
        self.pending = 0                  # prompt tokens sent and not yet prefilled
        self.streams = 0                  # requests that have produced a token and are still open
        self._slack = (-1.0, -1, math.inf)
        self.healthy = True
        self.fails, self.open_until = 0, 0.0
        self.kv_used = 0.0                # from /metrics, 0..1
        self.waiting = 0                  # from /metrics
        self.scraped = 0.0

    def usable(self, now):
        return self.healthy and now >= self.open_until

    def succeeded(self):
        self.fails, self.open_until = 0, 0.0

    def failed(self, now):
        self.fails += 1
        if self.fails >= BREAK_AFTER:
            self.open_until = now + BREAK_FOR
            self.prefix.clear()

    def begin(self, key, total, new, output, now, kind):
        if key in self.tickets:
            self.tickets[key].close()
        t = self.tickets[key] = Ticket(self, key, total, new, output, now, kind)
        self.pending += new
        return t

    def expire(self, now):
        for t in self.tickets.values():
            if t.kind == "block" and t.pending and now > t.eta:
                t._prefilled()

    def kv(self, now, fresh_for):
        """Share of KV memory in use: the larger of the ledger and a recent scrape."""
        ledger = sum(t.total + t.got for t in self.tickets.values()) / self.kv_tokens
        return max(ledger, self.kv_used if now - self.scraped <= fresh_for else 0.0)

    def slack(self, now, tpot, lengths, breakable=0.01):
        """Longest pause the streaming answers here can take without missing their target."""
        when, streams, value = self._slack
        if streams == self.streams and 0 <= now - when < 0.1:
            return value
        step = self.speed.step(len(self.tickets) + 1)
        spare = []
        for t in self.tickets.values():
            if t.kind != "stream" or t.first is None:
                continue
            left = lengths.surely(t.got)
            s = tpot * (t.got + left) - (now - t.first) - left * step
            if s > 0:
                spare.append(s)
        spare.sort()
        value = spare[int(len(spare) * breakable)] if spare else math.inf
        self._slack = (now, self.streams, value)
        return value
