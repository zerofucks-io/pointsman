"""Pointsman v2.

Three ideas, all using only what a real router can observe:

1. Hold, do not dump. A request leaves the router only when some node can serve it on time
   without making running answers late. Requests that can no longer make their first-token
   target step aside for ones that can, and are served from spare capacity plus a fixed share.
2. Slack accounting. A running answer that is ahead of its per-token target can absorb a
   pause. The router tracks how large a pause each node can absorb and spends only that.
3. GPU-seconds as the price. Every route costs prefill seconds + decode seconds, weighted by
   how loaded the node is. Staying on one node is the default; splitting has to look clearly
   better, because its gains are uncertain and its extra hand-over is not.
"""
import bisect
import math

from .routers import Router


class View:
    __slots__ = ("t", "at", "sent", "growth", "n", "step", "next_step", "stall", "savable", "load", "kv", "share", "pt", "c", "base", "peak", "pend")


class PointsmanV2(Router):
    TTFT_SAFE = 0.88      # aim a little inside the targets
    TPOT_SAFE = 0.96
    KV_SAFE = 0.92
    BREAKABLE = 0.01      # share of a node's answers whose slack may be ignored
    FEED = 2.0            # keep at most this many batch overheads of prefill waiting on a node
    HOPE = 0.1            # slack counts on the remaining length that all but this share of answers reach
    FEED_SLACK = 0.05     # ... or this share of the pause the node can absorb, if that is more
    SPLIT = 1.3           # how much better than staying whole a split must look
    PATIENCE = 1.0        # share of the first-token target to wait for a node that has the prefix cached
    CROWD = 0.5           # how much a node's prefill work counts against adding decodes to it
    DISTURB = 1.5         # weight of the delay a prefill causes to answers already running there
    GROW = 0.5            # share of the expected context growth to plan for
    LATENCY = 1.5         # weight of this request's own latency against cluster cost
    LATE_SHARE = 20       # every n-th dispatch goes to a late request
    REFRESH = 0.1         # seconds between slack recounts
    SCAN = 12             # queued requests considered per pass

    def __init__(self, sim, name):
        super().__init__(sim, name)
        self.views = {}
        self.known, self.dies = {}, {}      # per waiting request: prompt work by node, time it is lost
        self.lengths, self.tail = [], []
        self.recent = []
        self.sent = 0

    # ---- learned answer lengths: expected remaining tokens given tokens so far
    def learn_output(self, req):
        super().learn_output(req)
        self.recent.append(req.output)
        if len(self.recent) % 25 == 0:
            self.recent = self.recent[-1000:]
            self.lengths = sorted(self.recent)
            total, self.tail = 0, [0]
            for v in reversed(self.lengths):
                total += v
                self.tail.append(total)

    def remaining(self, done):
        i = bisect.bisect_right(self.lengths, done)
        k = len(self.lengths) - i
        if k < 5:
            return max(32.0, 256.0 - done if not self.lengths else 0.3 * done)
        return self.tail[k] / k - done

    def surely(self, done):
        """Remaining tokens that nearly every answer this far along still produces."""
        i = bisect.bisect_right(self.lengths, done)
        k = len(self.lengths) - i
        if k < 5:
            return 0.1 * self.remaining(done)
        return self.lengths[i + int(k * self.HOPE)] - done

    # ---- what each node can still take
    def view(self, node):
        now, n = self.sim.now, len(node.decoding)
        v = self.views.get(node.id)
        if v and v.n == n and v.at == now and v.sent == self.led(node).pending_prompt:
            return v
        led, slo = self.led(node), self.sim.cfg["slo"]["tpot"]
        s = led.speed
        old, v = v, View()
        v.at, v.n, v.sent = now, n, led.pending_prompt
        v.pt, v.c, v.base = s.prompt, s.stream, s.step
        v.step = s.step + n * s.token + node.context * s.context
        v.next_step = v.step + s.stream
        v.pend = led.pending
        # recount once a prefill has finished: the pause it caused is spent now
        if old and now - old.t < self.REFRESH and led.pending >= old.pend and (n > 0) == (old.n > 0):
            v.t, v.stall, v.savable, v.growth = old.t, old.stall, old.savable, old.growth
        else:
            v.t = now
            self.slack(node, v, slo * self.TPOT_SAFE)
        # answers under way keep growing, and every step reads all of their context
        v.peak = v.next_step + self.GROW * v.growth * s.context
        v.share = min(0.9, led.prefill_share)
        used = node.context + node.held + led.pending_prompt
        v.kv = (used + 0.5 * v.growth) / node.cap
        v.load = max((v.step / slo if n else 0.0) + v.share, v.kv)
        self.views[node.id] = v
        return v

    def slack(self, node, v, slo):
        """How long a pause the answers on this node can absorb without missing their target."""
        slack, growth, now, steps = [], 0.0, self.sim.now, node.steps
        for job in node.decoding:
            got = job.gen + steps - job.joined
            left = self.remaining(got)
            growth += left
            left = self.surely(got)                         # be careful: it may stop early
            spare = slo * (got + left) - (now - job.req.first) - left * v.next_step
            if spare > 0:
                slack.append(spare)
        slack.sort()
        v.savable, v.growth = len(slack), growth
        v.stall = slack[int(len(slack) * self.BREAKABLE)] if slack else math.inf

    def price(self, v):
        """Capacity is cheap until a node is nearly full, then quickly very expensive."""
        return 1 + (min(1.5, v.load) / 0.9) ** 12

    def uncached(self, node, req):
        hit = node.hit(req)                                 # vLLM publishes KV events
        if not hit and req.group in self.led(node).warming:
            hit = min(req.prefix, req.prompt - 1)           # on its way: we just sent it there
        return max(1, req.prompt - hit)

    def drain(self, node, v, tokens):
        steps = math.ceil(tokens / max(64, node.max_batch - v.n))
        return tokens * v.pt + steps * v.step

    def join_time(self, node, v):
        """A split request waits for the step running on D, which may carry someone's prefill."""
        chunk = max(self.led(node).pending, v.share * v.n and 0.5 * v.share * v.step / v.pt)
        return v.step + chunk * v.pt

    def room(self, node, v, req, out):
        led = self.led(node)
        if led.inflight == 0:
            return True
        return (led.inflight < node.max_seqs and node.load < node.max_seqs
                and v.kv + (req.prompt + 0.5 * out) / node.cap <= self.KV_SAFE)

    def is_open(self, node):
        """Checks that do not depend on the request, so a closed node is skipped cheaply."""
        led = self.led(node)
        if led.inflight == 0:
            return True
        v = self.view(node)
        feed = max(self.FEED * v.step, self.FEED_SLACK * min(v.stall, self.sim.cfg["slo"]["ttft"]))
        return (led.pending * v.pt <= min(feed, v.stall) and led.inflight < node.max_seqs
                and node.load < node.max_seqs and v.kv <= self.KV_SAFE)

    def work(self, req, nodes):
        """Uncached prompt tokens on each node, refreshed every 50 ms while a request waits."""
        got = self.known.get(req.id)
        if got is None or self.sim.now - got[0] > 0.05 or len(got[1]) != len(nodes):
            got = self.known[req.id] = (self.sim.now, {n.id: self.uncached(n, req) for n in nodes})
        return got[1]

    # ---- score every route; None means nothing is safe right now
    def best(self, req, late=False):
        slo = self.sim.cfg["slo"]
        ttft_max, tpot_max = slo["ttft"] * self.TTFT_SAFE, slo["tpot"] * self.TPOT_SAFE
        waited, out = self.sim.now - req.t, self.guess_output(req)
        ps, ds = self.fits(self.pool("prefill"), req), self.fits(self.pool("decode"), req)
        if self.family == "flat":
            ds = []
        nodes = list({n.id: n for n in ps + ds}.values())
        self.possible = bool(nodes)
        found = None

        def offer(cost, action, node):
            nonlocal found
            if found is None or cost < found[0]:
                found = (cost, action, node)

        budget = max(16.0, out) * slo["tpot"]               # time a typical answer may take
        prefill = {}
        open_ = [n for n in nodes if self.is_open(n)]
        if not open_:
            return None
        news = self.work(req, nodes)
        if any(n.id not in news for n in nodes):
            del self.known[req.id]
            news = self.work(req, nodes)
        # recomputing a prefix that another node has cached is only worth it once time is short
        least = min(news.values(), default=0)
        # every route is measured against the same yardstick: the least work this request can be
        ref = max(1e-9, min((news[n.id] * self.view(n).pt + out * self.view(n).c for n in nodes), default=1))
        patient = not late and waited < self.PATIENCE * slo["ttft"]
        for n in open_:
            v, led = self.view(n), self.led(n)
            new = news[n.id]
            if patient and (new - least) * v.pt > v.step and led.inflight:
                continue
            wait = self.drain(n, v, led.pending + new)
            on_time = late or waited + wait <= ttft_max
            harmless = (led.pending + new) * v.pt <= v.stall
            if not on_time or not harmless or not self.room(n, v, req, out):
                # an empty node is always allowed to try: waiting cannot improve on it
                if led.inflight:
                    continue
            prefill[n.id] = (new, wait)
            quick = v.peak / (1 - self.CROWD * v.share) <= tpot_max or led.inflight == 0
            if late:
                quick = v.load < 0.8 or not v.savable
            if quick:
                work = new * v.pt + out * v.c
                own = self.DISTURB * new * v.pt * v.n / budget + (waited + wait) / slo["ttft"] + v.next_step / (1 - 0.5 * v.share) / slo["tpot"]
                offer(self.price(v) * work / ref + self.LATENCY * own, "whole", n)
        if self.family == "pd" and ds:
            coming = sum(self.led(p).inflight - self.led(p).whole for p in ps) / len(ds)
            target = None
            for d in ds:
                v = self.view(d)
                step = v.peak + coming * v.c
                fine = step <= tpot_max or self.led(d).inflight == 0
                if late:
                    fine = v.load < 0.8 or not v.savable
                if fine and self.room(d, v, req, out):
                    work = out * v.c
                    cost = self.price(v) * work
                    if target is None or cost < target[0]:
                        target = (cost, d, v, step)
            if target:
                dcost, d, dv, step = target
                move = req.prompt * d.speed.kv_bytes / self.sim.net_bytes + 0.004
                for p in ps:
                    if p.id not in prefill:
                        continue
                    new, wait = prefill[p.id]
                    v = self.view(p)
                    first = waited + wait + move + self.join_time(d, dv)
                    if not late and first > ttft_max and self.led(p).inflight:
                        continue
                    work = self.price(v) * new * v.pt + dcost + move
                    own = self.DISTURB * new * v.pt * v.n / budget + first / slo["ttft"] + step / slo["tpot"]
                    offer(self.SPLIT * (work / ref + self.LATENCY * own), "split", p)
        return found

    def doomed(self, req):
        if self.sim.now < self.dies.get(req.id, 0):
            return False
        nodes = self.fits([n for n in self.sim.nodes.values() if n.usable], req)
        fastest = min((self.uncached(n, req) * self.led(n).speed.prompt + self.led(n).speed.step
                       for n in nodes), default=0)
        end = req.t + self.sim.cfg["slo"]["ttft"] * self.TTFT_SAFE - fastest
        if self.sim.now > end:
            return True
        # caches change, so look again halfway there
        self.dies[req.id] = self.sim.now + (end - self.sim.now) / 2
        return False

    def route(self, req):
        found = None if self.sim.queue else self.best(req)
        if found is None:
            if not self.fits(self.pool("prefill") + self.pool("decode"), req):
                return "fail", None
            return "queue", None
        return self.go(req, found)

    def enqueue(self, req):
        """Keep the queue sorted by the latest moment each prefill could still start."""
        def latest(r):
            return r.t - r.prompt * self.speed_guess
        self.speed_guess = min((l.speed.prompt for l in self.sim.ledgers.values()), default=1e-4)
        key, q = latest(req), self.sim.queue
        i = len(q)
        while i and latest(q[i - 1]) > key:
            i -= 1
        q.insert(i, req)

    def go(self, req, found):
        _, action, node = found
        self.sent += 1
        self.known.pop(req.id, None)
        self.dies.pop(req.id, None)
        if action == "whole" and self.family == "pd":
            req.why = "cheapest to finish here in one piece"
        return action, node

    def pump(self):
        """Send whatever can go now: on-time requests first, tightest deadline first, then late ones."""
        sim = self.sim
        progress = True
        while progress:
            progress = False
            if sim.late and self.sent % self.LATE_SHARE == self.LATE_SHARE - 1:
                found = self.best(sim.late[0], late=True)
                if found:
                    req = sim.late.popleft()
                    sim.act(req, *self.go(req, found))
                    progress = True
                    continue
            for i in range(min(self.SCAN, len(sim.queue))):
                req = sim.queue[i]
                if self.doomed(req):
                    del sim.queue[i]
                    req.why = "missed its first-token target while waiting"
                    sim.late.append(req)
                    progress = True
                    break
                found = self.best(req)
                if found:
                    del sim.queue[i]
                    sim.act(req, *self.go(req, found))
                    progress = True
                    break
                if not self.possible:
                    del sim.queue[i]
                    sim.act(req, "fail", None)
                    progress = True
                    break
            if not progress and sim.late and not sim.queue:
                found = self.best(sim.late[0], late=True)
                if found:
                    req = sim.late.popleft()
                    sim.act(req, *self.go(req, found))
                    progress = True
                elif not self.possible:
                    sim.act(sim.late.popleft(), "fail", None)
                    progress = True

    def pick_decode(self, req, p):
        """P has finished. Take the cheapest D, or keep the request on P."""
        out, tpot_max = self.guess_output(req), self.sim.cfg["slo"]["tpot"] * self.TPOT_SAFE
        ds = self.fits(self.pool("decode"), req)
        options = []
        left = self.sim.cfg["slo"]["ttft"] * 0.98 - (self.sim.now - req.t)
        for d in ds:
            v = self.view(d)
            if self.room(d, v, req, out):
                move = req.prompt * d.speed.kv_bytes / self.sim.net_bytes
                over = max(0.0, v.peak / tpot_max - 1)
                if left > 0 and move + self.join_time(d, v) > left:
                    over += 1                               # would miss its first-token target
                options.append((self.price(v) * out * v.c * (1 + 20 * over)
                                + move, "split", d))
        if p.usable:
            v = self.view(p)
            over = max(0.0, v.peak / tpot_max - 1)
            if left > 0 and self.join_time(p, v) > left:
                over += 1
            if self.room(p, v, req, out) or not options:
                options.append((self.price(v) * out * v.c * (1 + 20 * over),
                                "whole", p))
        if not options and ds:
            options = [(0, "split", min(ds, key=lambda d: self.view(d).kv))]
        if not options:
            return "fail", None
        _, action, node = min(options, key=lambda o: o[0])
        if action == "whole":
            req.why = "cheaper to keep on P after prefill"
        return action, node
