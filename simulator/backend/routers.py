"""Routing mechanisms under test.

Routers may only use what a real router can know:
  * its own ledger: requests it sent, tokens it saw streaming, prefills it saw finish
  * scraped /metrics, which are up to `scrape_ms` old
  * published limits (max sequences, KV capacity)
They never see a request's true output length. The one exception is `kv_aware`, which
reads real cache contents, because vLLM publishes those through KV events.

Baselines follow the vllm-router sources (policies/*.rs) and its default thresholds.
"""
import hashlib
import math
import random
from collections import Counter, OrderedDict

STRATEGIES = OrderedDict([
    # id: (label, family, short description)
    ("pointsman", ("Pointsman v2", "pd", "Holds requests until they can be on time, spends spare slack, prices GPU-seconds")),
    ("v1_pointsman", ("Pointsman v1", "pd", "First version: scores split, whole-on-P and whole-on-D")),
    ("pd_dynamo", ("Dynamo-style", "pd", "Prefill + decode block cost, with conditional prefill bypass")),
    ("pd_arrow", ("Arrow-style", "pd", "Nodes change role per request when a pool misses its target")),
    ("pd_taichi", ("TaiChi-style", "pd", "Any node may prefill if it is on time; decode prefers D")),
    ("pd_spill", ("PD + simple spill", "pd", "kv_aware PD; sends whole requests to P when every D is full")),
    ("pd_bypass", ("PD + prefill bypass", "pd", "vllm-router kv_aware PD that may skip P for cached prompts")),
    ("pd_kv_aware", ("PD kv_aware", "pd", "vllm-router: cache hits and token load")),
    ("pd_cache_aware", ("PD cache_aware", "pd", "vllm-router default: prefix history, then least load")),
    ("pd_power_of_two", ("PD power_of_two", "pd", "vllm-router: the less loaded of two random nodes")),
    ("pd_consistent_hash", ("PD consistent_hash", "pd", "vllm-router: same session, same node")),
    ("pd_round_robin", ("PD round_robin", "pd", "vllm-router: take turns")),
    ("pd_random", ("PD random", "pd", "vllm-router: random node")),
    ("flat_pointsman", ("Pointsman v2, no PD", "flat", "Pointsman v2 on ordinary nodes; never splits")),
    ("flat_capped", ("Normal vLLM, capped + queue", "flat", "kv_aware, but holds requests in a FIFO queue when nodes hit their token target")),
    ("flat_llmd", ("llm-d-style", "flat", "Skips saturated nodes, then scores cached prefix and load")),
    ("flat_kv_aware", ("Normal vLLM, kv_aware", "flat", "Every node does both jobs; vllm-router kv_aware")),
    ("flat_power_of_two", ("Normal vLLM, power_of_two", "flat", "Every node does both jobs; power of two choices")),
    ("flat_round_robin", ("Normal vLLM, round_robin", "flat", "Every node does both jobs; take turns")),
])


class SpeedModel:
    """Learns seconds per step, per prompt token, per streamed token and per context token.

    Inputs: counters scraped from /metrics, and the context sizes the router tracks itself.
    """
    SCALE = (1.0, 1e-3, 1e-2, 1e-6)
    PRIOR = (0.012, 0.12, 0.005, 0.05)

    def __init__(self):
        k = len(self.SCALE)
        self.a = [[0.0] * k for _ in range(k)]
        self.b = [0.0] * k
        self.typical = 1000.0      # context tokens per stream, to express cost per stream
        self._set(self.PRIOR)

    def _set(self, w):
        self.w = w
        self.step, self.prompt, self.token, self.context = (v * s for v, s in zip(w, self.SCALE))

    @property
    def stream(self):
        """Seconds one more typical stream adds to each step."""
        return self.token + self.typical * self.context

    def probe(self, true, rng):
        """A few test requests when a node joins give its speed to within about 15%.

        Every router that uses speeds gets this, not only Pointsman.
        """
        real = (true.base, true.per_token, true.per_token, true.per_context)
        self._set([v * rng.uniform(0.85, 1.15) / s for v, s in zip(real, self.SCALE)])

    def observe(self, dt, steps, prompt, gen, context=0.0):
        """context: sum over steps of the context tokens read."""
        k = len(self.SCALE)
        if gen > 0 and context > 0:
            self.typical += 0.2 * (context / gen - self.typical)
        x = [v * s for v, s in zip((steps, prompt, gen, context), self.SCALE)]
        for i in range(k):
            self.b[i] = self.b[i] * 0.97 + x[i] * dt
            for j in range(k):
                self.a[i][j] = self.a[i][j] * 0.97 + x[i] * x[j]
        ridge = 1e-3 * (1 + sum(self.a[i][i] for i in range(k)) / k)
        m = [[self.a[i][j] + (ridge if i == j else 0) for j in range(k)]
             + [self.b[i] + ridge * self.w[i]] for i in range(k)]
        for i in range(k):                       # Gauss-Jordan; m is positive definite
            piv = m[i][i]
            m[i] = [v / piv for v in m[i]]
            for r in range(k):
                if r != i:
                    f = m[r][i]
                    m[r] = [u - f * v for u, v in zip(m[r], m[i])]
        w = [m[i][k] for i in range(k)]
        if all(v >= 0 for v in w) and w[0] > 1e-4:
            self._set(w)


class Ledger:
    """What the router itself knows about one node, plus its last metrics scrape."""

    def __init__(self):
        self.inflight = 0          # requests sent and not finished
        self.pending = 0           # estimated prompt tokens sent and not yet prefilled
        self.pending_prompt = 0    # full prompt size of those requests
        self.whole = 0             # whole requests running on a P node
        self.quota = 8.0           # Pointsman: how many of those are allowed
        self.speed = SpeedModel()
        self.prefill_share = 0.0   # share of time spent on prefill work, smoothed
        self.scrape = dict(t=0.0, waiting=0, running=0, kv=0.0, steps=0, prompt=0, gen=0, context=0)
        self.busy_time = 0.0       # time with at least one request in flight here
        self.busy_from = 0.0
        self.poll = 0              # load polled every 5 s, used by power_of_two
        self.warming = Counter()   # prefix groups being prefilled here right now
        self.seen = OrderedDict()  # prefix groups sent here recently

    def busy_until(self, now):
        if self.inflight:
            self.busy_time += now - self.busy_from
        self.busy_from = now

    def saw(self, group):
        self.seen[group] = True
        self.seen.move_to_end(group)
        while len(self.seen) > 512:
            self.seen.popitem(last=False)


class Router:
    def __init__(self, sim, name):
        self.sim, self.name = sim, name
        self.family = STRATEGIES[name][1]
        self.policy = name.split("_", 1)[1] if "_" in name else name
        self.rng = random.Random("router")
        self.turn = {"p": 0, "d": 0}
        self.out_mean = {}         # learned output length by prompt-size bucket
        self.next_poll = 0.0

    # ---- shared helpers
    def pool(self, role):
        nodes = [n for n in self.sim.nodes.values() if n.usable]
        return nodes if self.family == "flat" else [n for n in nodes if n.role == role]

    def fits(self, nodes, req):
        return [n for n in nodes if req.prompt + req.output <= n.cap]

    def led(self, node):
        return self.sim.ledgers[node.id]

    def tick(self, now):
        """Called after every metrics scrape."""
        if now >= self.next_poll:
            self.next_poll = now + 5
            for n in self.sim.nodes.values():
                self.led(n).poll = self.led(n).inflight

    def learn_output(self, req):
        for key in (int(math.log2(max(1, req.prompt))), "all"):
            mean, k = self.out_mean.get(key, (0.0, 0))
            k = min(k + 1, 200)
            self.out_mean[key] = (mean + (req.output - mean) / k, k)

    def guess_output(self, req):
        for key in (int(math.log2(max(1, req.prompt))), "all"):
            mean, k = self.out_mean.get(key, (0.0, 0))
            if k >= 10:
                return mean
        return 256.0

    # ---- base policies: choose one node of a pool
    def choose(self, nodes, req, stage):
        if not nodes:
            return None
        pol = self.policy
        if pol == "round_robin":
            self.turn[stage] += 1
            return nodes[(self.turn[stage] - 1) % len(nodes)]
        if pol == "random":
            return self.rng.choice(nodes)
        if pol == "consistent_hash":
            key = req.group if req.prefix else f"r{req.id}"
            return max(nodes, key=lambda n: hashlib.md5(f"{key}/{n.id}".encode()).digest())
        if pol == "power_of_two":
            pair = self.rng.sample(nodes, 2) if len(nodes) > 1 else nodes
            return min(pair, key=lambda n: self.led(n).inflight + self.led(n).poll)
        if pol == "cache_aware":
            loads = [self.led(n).inflight for n in nodes]
            uneven = max(loads) - min(loads) > 64 and max(loads) > 1.5 * min(loads)
            known = [n for n in nodes if req.group in self.led(n).seen]
            if not uneven and known and req.prefix / req.prompt > 0.3:
                nodes = known
            return min(nodes, key=lambda n: (self.led(n).inflight, self.rng.random()))
        if pol == "llmd":
            fine = [n for n in nodes if self.led(n).scrape["waiting"] < 5 and self.led(n).scrape["kv"] < 0.95]
            nodes = fine or nodes
            most = max(self.led(n).inflight for n in nodes) or 1
            return max(nodes, key=lambda n: (n.hit(req) / req.prompt + 1 - self.led(n).inflight / most,
                                             self.rng.random()))
        if pol == "dynamo":
            if stage == "d":
                return min(nodes, key=lambda n: (n.context + self.led(n).pending_prompt, self.rng.random()))
            return min(nodes, key=lambda n: (self.led(n).pending + req.prompt - n.hit(req)
                                             + n.context + self.led(n).pending_prompt, self.rng.random()))
        # kv_aware, also the base of spill and bypass
        if stage == "d":
            return min(nodes, key=lambda n: (n.context + self.led(n).pending_prompt
                                             + req.prompt - n.hit(req), self.rng.random()))
        return min(nodes, key=lambda n: ((self.led(n).pending + req.prompt - n.hit(req))
                                         * (self.led(n).inflight + 1),
                                         self.led(n).inflight, self.rng.random()))

    # ---- decisions
    def route(self, req):
        """Return (action, node): split | whole | queue | fail."""
        if self.family == "flat":
            nodes = self.fits(self.pool("p"), req)
            if self.policy == "capped" and nodes:
                nodes = [n for n in nodes if self.led(n).inflight == 0 or self.token_room(n) >= 1]
                if not nodes:
                    return "queue", None
            n = self.choose(nodes, req, "p")
            return ("whole", n) if n else ("fail", None)
        ps, ds = self.fits(self.pool("prefill"), req), self.fits(self.pool("decode"), req)
        if not ps or not ds:
            return "fail", None
        if self.policy in ("arrow", "taichi"):
            return self.any_node(req, ps, ds)
        p = self.choose(ps, req, "p")
        if self.policy == "dynamo":            # conditional disaggregation, isl_or_load, default limits
            d = self.choose(ds, req, "d")
            left = req.prompt - d.hit(req)
            if ((left < 2048 and left / req.prompt < 0.7) or self.led(p).pending / p.max_batch > 0.8) \
                    and d.kv / d.cap < 0.9:
                req.why = "short uncached prompt or busy P"
                return "whole", d
        if self.policy == "spill" and all(self.is_full(d) for d in ds):
            req.why = "every D is full"
            return "whole", p
        if self.policy == "bypass":
            d = self.choose(ds, req, "d")
            left = req.prompt - d.hit(req)
            busy = self.led(p).pending / p.max_batch > 0.8
            if (self.led(d).inflight == 0 and d.hit(req) and left < 2048
                    and (left / req.prompt < 0.7 or busy)):
                req.why = "prompt is cached on an idle D"
                return "whole", d
        return "split", p

    # Arrow and TaiChi both predict times from a profile; here they use the learned speeds.
    # Both need KV transfer between any two nodes. These versions only move KV from P to D.
    def prefill_time(self, n, req):
        s = self.led(n).speed
        return (self.led(n).pending + req.prompt - n.hit(req)) * s.prompt + s.step

    def token_room(self, n):
        """Streams this node can still add within the per-token target."""
        s = self.led(n).speed
        most = (self.sim.cfg["slo"]["tpot"] - s.step) / max(s.stream, 1e-6)
        return most - self.led(n).inflight

    def any_node(self, req, ps, ds):
        limit = self.sim.cfg["slo"]["ttft"] - (self.sim.now - req.t)
        if self.policy == "taichi":
            ok = [n for n in ps + ds if self.prefill_time(n, req) < limit]
            n = (min(ok, key=lambda n: (self.led(n).pending, self.rng.random())) if ok
                 else self.rng.choice(ps + ds))
            return ("split" if n in ps else "whole"), n
        p = min(ps, key=lambda n: (len(n.decoding) > 0, self.prefill_time(n, req)))
        if self.prefill_time(p, req) <= limit:
            return "split", p
        d = min(ds, key=lambda n: self.prefill_time(n, req))
        if self.prefill_time(d, req) <= limit and self.token_room(d) > 0:
            req.why = "P pool misses the first-token target"
            return "whole", d
        return "split", p

    def is_full(self, d):
        led = self.led(d)
        return led.inflight >= d.max_seqs or led.scrape["waiting"] > 0 or led.scrape["kv"] > 0.85

    def pick_decode(self, req, p):
        """Called when P has finished: NIXL pull lets the router choose D this late."""
        if self.policy in ("arrow", "taichi"):
            ds = self.fits(self.pool("decode"), req)
            if self.policy == "taichi":
                full = all(d.kv / d.cap > 0.95 or self.led(d).inflight >= d.max_seqs for d in ds)
            else:
                full = all(self.token_room(d) <= 0 for d in ds) and self.token_room(p) > 0
            if (full or not ds) and p.usable:
                req.why = "every D is at its limit"
                return "whole", p
            d = min(ds, key=lambda n: n.context + self.led(n).pending_prompt, default=None)
            return ("split", d) if d else ("fail", None)
        d = self.choose(self.fits(self.pool("decode"), req), req, "d")
        return ("split", d) if d else ("fail", None)


class Pointsman(Router):
    """Predict the outcome of every route, veto unsafe ones, take the cheapest.

    Cost is the share of the latency targets a choice uses up, for this request and for
    the requests it would slow down, with a steep price for missing a target.
    """
    KV_LIMIT = 0.90
    MISS = 4.0

    def tick(self, now):
        super().tick(now)
        for n in self.pool("prefill"):
            led = self.led(n)
            wait = led.pending * led.speed.prompt
            if wait > 0.5 * self.sim.cfg["slo"]["ttft"]:
                led.quota = max(1.0, led.quota / 2)
            else:
                led.quota = min(float(n.max_seqs), led.quota + max(4.0, led.quota * 0.1))

    def uncached(self, node, req):
        known = req.prefix if req.group in self.led(node).seen else 0
        return max(1, req.prompt - known)

    def safe(self, node, req, out, whole):
        led = self.led(node)
        if led.inflight == 0:
            return True
        if len(node.jobs()) + 1 > node.max_seqs or led.inflight + 1 > node.max_seqs:
            return False
        streams = len(node.decoding)
        expected = (node.context + led.pending_prompt + sum(node.holds.values())
                    + req.prompt + out + 0.5 * out * streams)
        if expected > self.KV_LIMIT * node.cap:
            return False
        if whole and node.role == "prefill" and self.family == "pd":
            return led.whole < led.quota
        return True

    def drain_time(self, node, tokens):
        """Seconds to push `tokens` of prompt through a node that is also decoding."""
        s, streams = self.led(node).speed, len(node.decoding)
        steps = math.ceil(tokens / max(64, node.max_batch - streams))
        return tokens * s.prompt + steps * (s.step + streams * s.stream)

    def token_time(self, node, extra_share=0.0):
        """Predicted seconds per output token if one more stream joins this node."""
        led = self.led(node)
        base = led.speed.step + (len(node.decoding) + 1) * led.speed.stream
        share = min(0.9, (led.prefill_share if node.role == "prefill" or self.family == "flat"
                          else 0.5 * led.prefill_share) + extra_share)
        return base / (1 - share)

    def cost(self, ttft, tpot, harm):
        slo = self.sim.cfg["slo"]
        a, b = ttft / slo["ttft"], tpot / slo["tpot"]
        return a + b + self.MISS * (max(0, a - 1) + max(0, b - 1)) + harm

    def join_harm(self, node):
        """One more stream slows every stream already on the node."""
        slo, tpot, n = self.sim.cfg["slo"]["tpot"], self.token_time(node), len(node.decoding)
        breaks = self.MISS * n * 0.1 if tpot > slo else 0.0
        return n * self.led(node).speed.stream / slo + breaks

    def whole_cost(self, node, req, out, uncached=None):
        led = self.led(node)
        new = self.uncached(node, req) if uncached is None else uncached
        ttft = self.sim.now - req.t + self.drain_time(node, led.pending + new)
        stall = new * led.speed.prompt * len(node.decoding) / max(32.0, out)
        harm = stall / self.sim.cfg["slo"]["tpot"] + self.join_harm(node)
        return self.cost(ttft, self.token_time(node), harm)

    def split_cost(self, wait, d, req):
        move = req.prompt * d.speed.kv_bytes / self.sim.net_bytes + 0.004
        ttft = self.sim.now - req.t + wait + move + self.led(d).speed.step
        return self.cost(ttft, self.token_time(d), self.join_harm(d))

    def route(self, req):
        out = self.guess_output(req)
        ps, ds = self.fits(self.pool("prefill"), req), self.fits(self.pool("decode"), req)
        if self.family == "flat":
            ds = []
        if not ps and not ds:
            return "fail", None
        options = []
        for n in {n.id: n for n in ps + ds}.values():
            if self.safe(n, req, out, True):
                options.append((self.whole_cost(n, req, out), "whole", n))
        good_d = [d for d in ds if self.safe(d, req, out, False)]
        if good_d and self.family == "pd":
            for p in ps:
                led = self.led(p)
                room = (p.kv + led.pending_prompt + req.prompt <= p.cap
                        and led.inflight < p.max_seqs) or led.inflight == 0
                if room:
                    wait = self.drain_time(p, led.pending + self.uncached(p, req))
                    best = min(self.split_cost(wait, d, req) for d in good_d)
                    options.append((0.9 * best, "split", p))
        if not options:
            return "queue", None
        cost, action, node = min(options, key=lambda o: o[0])
        if action == "whole" and self.family == "pd":
            if not good_d:
                req.why = "no D has safe room"
            elif node.role == "prefill":
                req.why = "P finishes it sooner than P then D"
            else:
                req.why = "D finishes it sooner than waiting for P"
        return action, node

    def pick_decode(self, req, p):
        out = self.guess_output(req)
        ds = self.fits(self.pool("decode"), req)
        options = [(0.9 * self.split_cost(0, d, req), "split", d) for d in ds
                   if self.safe(d, req, out, False)]
        if p.usable and (not options or self.safe(p, req, out, True)):
            options.append((self.whole_cost(p, req, out, 16), "whole", p))
        if not options:
            options = [(self.split_cost(0, d, req), "split", d) for d in ds]
        if not options:
            return "fail", None
        _, action, node = min(options, key=lambda o: o[0])
        if action == "whole":
            req.why = "D filled up during prefill, so P kept it"
        return action, node


def make_router(sim, name):
    from .pointsman import PointsmanV2
    if name == "v1_pointsman":
        return Pointsman(sim, name)
    return (PointsmanV2 if name.endswith("pointsman") else Router)(sim, name)
