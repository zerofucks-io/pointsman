"""Choose a route. No I/O here: state goes in, a decision comes out.

The same ideas as the simulated Pointsman v2, adapted to what a real router can measure:
hold a request until a node can serve it on time, only pause running answers for as long
as they can afford, and compare routes by GPU-seconds weighted by how full a node is.
"""
import math
from dataclasses import dataclass, field

TTFT_SAFE = 0.88      # aim a little inside the targets
TPOT_SAFE = 0.96
KV_SAFE = 0.92
FEED = 2.0            # prefill work queued on a node, in step times
FEED_SLACK = 0.05     # or this share of the pause the node can absorb
SPLIT = 1.3           # how much better than staying whole a split must look
PATIENCE = 1.0        # share of the first-token target to wait for a cached prefix
LATENCY = 1.5         # weight of this request's latency against cluster cost
DISTURB = 1.5         # weight of the delay a prefill causes to running answers
TRANSFER = 0.02       # assumed seconds to move KV from P to D


@dataclass
class Request:
    id: str
    arrived: float
    tokens: int                        # prompt size, estimated
    max_tokens: int
    chain: list = field(default_factory=list)
    splittable: bool = True


@dataclass
class Choice:
    action: str                        # "whole" or "split"
    node: object                       # for "split": the prefill node
    new_tokens: int


class Planner:
    def __init__(self, cfg, lengths):
        self.cfg, self.lengths = cfg, lengths

    def output(self, req):
        return max(1.0, min(req.max_tokens, self.lengths.remaining(0)))

    def uncached(self, node, req):
        return max(1, req.tokens - node.prefix.match(req.chain))

    def price(self, node, now):
        """Capacity is cheap until a node is nearly full, then quickly very expensive."""
        step = node.speed.step(len(node.tickets))
        busy = step / self.cfg.tpot if node.tickets else 0.0
        load = max(busy, node.kv(now, 5 * self.cfg.scrape_interval))
        return 1 + (min(1.5, load) / 0.9) ** 12

    def _room(self, node, req, now):
        if not node.tickets:
            return True
        kv = node.kv(now, 5 * self.cfg.scrape_interval)
        return (len(node.tickets) < node.max_seqs
                and kv + (req.tokens + 0.5 * self.output(req)) / node.kv_tokens <= KV_SAFE)

    def plan(self, req, nodes, now, late=False):
        """The cheapest safe route, or None to keep waiting. `nodes` must all be usable."""
        cfg, out, waited = self.cfg, self.output(req), now - req.arrived
        split_pair = (req.splittable and any(n.role == "prefill" for n in nodes)
                      and any(n.role == "decode" for n in nodes))
        whole = [n for n in nodes if n.role == "any" or cfg.whole_on_pd or not split_pair]
        if not nodes:
            return None
        news = {n.url: self.uncached(n, req) for n in nodes}
        least = min(news.values())
        ref = max(1e-9, min(news[n.url] * n.speed.prompt + out * max(1e-5, n.speed.per_stream)
                            for n in nodes))
        budget = max(16.0, out) * cfg.tpot
        best = None

        def offer(cost, action, node):
            nonlocal best
            if best is None or cost < best[0]:
                best = (cost, Choice(action, node, news[node.url]))

        prefill = {}
        for n in nodes:
            new, speed = news[n.url], n.speed
            idle = not n.tickets
            if (not late and waited < PATIENCE * cfg.ttft and not idle
                    and (new - least) * speed.prompt > speed.step(len(n.tickets))):
                continue                              # another node has this prefix cached
            step = speed.step(len(n.tickets))
            wait = (n.pending + new) * speed.prompt + step
            if not idle:
                stall = n.slack(now, cfg.tpot * TPOT_SAFE, self.lengths)
                feed = max(FEED * step, FEED_SLACK * min(stall, cfg.ttft))
                # vLLM computes prompts together, up to a batch. Never hold one back that fits in it.
                queued_up = n.pending + new > cfg.batch_tokens and n.pending * speed.prompt > feed
                pauses = (n.pending + new) * speed.prompt > stall
                if queued_up or pauses or (not late and (waited + wait > cfg.ttft * TTFT_SAFE or n.waiting)):
                    continue
            if not self._room(n, req, now):
                continue
            prefill[n.url] = wait
            next_step = speed.step(len(n.tickets) + 1)
            if n in whole and (idle or late or next_step <= cfg.tpot * TPOT_SAFE):
                work = new * speed.prompt + out * max(1e-5, speed.per_stream)
                own = (DISTURB * new * speed.prompt * n.streams / budget
                       + (waited + wait) / cfg.ttft + next_step / cfg.tpot)
                offer(self.price(n, now) * work / ref + LATENCY * own, "whole", n)

        if split_pair:
            target = self._decode_target(req, nodes, now, late)
            if target:
                dcost, d = target
                step = d.speed.step(len(d.tickets) + 1)
                for p in nodes:
                    if p.role != "prefill" or p.url not in prefill:
                        continue
                    new = news[p.url]
                    first = waited + prefill[p.url] + TRANSFER + d.speed.step(len(d.tickets))
                    if not late and p.tickets and first > cfg.ttft * TTFT_SAFE:
                        continue
                    work = self.price(p, now) * new * p.speed.prompt + dcost + TRANSFER
                    own = (DISTURB * new * p.speed.prompt * p.streams / budget
                           + first / cfg.ttft + step / cfg.tpot)
                    offer(SPLIT * (work / ref + LATENCY * own), "split", p)
        return best[1] if best else None

    def _decode_target(self, req, nodes, now, late):
        best = None
        for d in nodes:
            if d.role != "decode" or not self._room(d, req, now):
                continue
            if d.tickets and not late and d.speed.step(len(d.tickets) + 1) > self.cfg.tpot * TPOT_SAFE:
                continue
            cost = self.price(d, now) * self.output(req) * max(1e-5, d.speed.per_stream)
            if best is None or cost < best[0]:
                best = (cost, d)
        return best

    def pick_decode(self, req, prefill, nodes, now):
        """Prefill is done. Pick a decode node, or keep the request where its cache is."""
        out, tpot = self.output(req), self.cfg.tpot * TPOT_SAFE
        options = []
        for n in nodes:
            if n.role != "decode" and not (n is prefill and self.cfg.whole_on_pd):
                continue
            over = max(0.0, n.speed.step(len(n.tickets) + 1) / tpot - 1)
            full = 0.0 if self._room(n, req, now) else math.inf
            cost = self.price(n, now) * out * max(1e-5, n.speed.per_stream) * (1 + 20 * over)
            options.append(((full, cost), Choice("whole" if n is prefill else "split", n, 1)))
        return min(options, key=lambda o: o[0])[1] if options else None
