"""The event loop: traffic -> router -> nodes -> KV transfers -> metrics."""
import copy
import heapq
import random
from collections import Counter, deque
from itertools import count

from .engine import Job, Node
from .hardware import GPUS, MODELS, speed_of
from .routers import STRATEGIES, Ledger, make_router
from .workload import Workload

TICK = 0.1
DEFAULT = {
    "strategy": "pointsman",
    "model": "Llama 3.1 8B",
    "network_gbps": 200,
    "scrape_ms": 500,
    "queue_limit": 2000,
    "seed": 1,
    "slo": {"ttft": 2.0, "tpot": 0.05},
    "workload": {"arrivals": "open", "rate": 12.0, "users": 100, "pattern": "steady", "period": 30.0,
                 "burst_x": 3.0, "burst_share": 0.2, "prompt": 1200, "prompt_cv": 0.8,
                 "output": 300, "output_cv": 0.8, "shared": 0.3, "groups": 20},
    "nodes": [
        {"id": "P1", "role": "prefill", "gpu": "A100 80GB", "count": 1, "max_seqs": 256, "max_batch": 8192},
        {"id": "D1", "role": "decode", "gpu": "A100 80GB", "count": 1, "max_seqs": 256, "max_batch": 8192},
    ],
}
LIMITS = {"rate": (0, 5000), "users": (0, 20000), "period": (1, 3600), "burst_x": (1, 50),
          "burst_share": (0.01, 0.9), "prompt": (16, 60000), "prompt_cv": (0, 3), "output": (2, 16000),
          "output_cv": (0, 3), "shared": (0, 0.95), "groups": (1, 5000)}


def _num(value, lo, hi, kind=float):
    value = kind(float(value))
    if value != value:
        raise ValueError("not a number")
    return min(hi, max(lo, value))


def clean_config(raw):
    """Merge onto the defaults and check everything. Raises ValueError with a readable message."""
    if not isinstance(raw, dict):
        raise ValueError("config must be an object")
    cfg = copy.deepcopy(DEFAULT)
    try:
        cfg["strategy"] = raw.get("strategy", cfg["strategy"])
        cfg["model"] = raw.get("model", cfg["model"])
        if cfg["strategy"] not in STRATEGIES:
            raise ValueError(f"unknown routing mechanism: {cfg['strategy']}")
        if cfg["model"] not in MODELS:
            raise ValueError(f"unknown model: {cfg['model']}")
        cfg["network_gbps"] = _num(raw.get("network_gbps", 200), 1, 10000)
        cfg["scrape_ms"] = _num(raw.get("scrape_ms", 500), 100, 30000)
        cfg["queue_limit"] = _num(raw.get("queue_limit", 2000), 0, 100000, int)
        cfg["seed"] = _num(raw.get("seed", 1), 0, 1e9, int)
        slo = raw.get("slo", {})
        cfg["slo"] = {"ttft": _num(slo.get("ttft", 2), 0.01, 600), "tpot": _num(slo.get("tpot", 0.05), 0.001, 10)}
        w = cfg["workload"]
        w.update({k: v for k, v in raw.get("workload", {}).items() if k in w})
        if w["arrivals"] not in ("open", "closed") or w["pattern"] not in ("steady", "bursts", "wave", "ramp"):
            raise ValueError("unknown traffic pattern")
        for k, (lo, hi) in LIMITS.items():
            w[k] = _num(w[k], lo, hi, int if k in ("users", "prompt", "output", "groups") else float)
        w["burst_x"] = min(w["burst_x"], 1 / w["burst_share"])
        nodes, seen = [], set()
        for n in raw.get("nodes", cfg["nodes"]):
            node = {"id": str(n["id"])[:24], "role": n["role"], "gpu": n["gpu"],
                    "count": _num(n.get("count", 1), 1, 16, int),
                    "max_seqs": _num(n.get("max_seqs", 256), 1, 4096, int),
                    "max_batch": _num(n.get("max_batch", 8192), 128, 262144, int)}
            if node["role"] not in ("prefill", "decode") or node["gpu"] not in GPUS:
                raise ValueError(f"bad node: {node['id']}")
            if node["id"] in seen:
                raise ValueError(f"two nodes are called {node['id']}")
            node["max_batch"] = max(node["max_batch"], node["max_seqs"])
            seen.add(node["id"])
            speed_of(cfg["model"], node["gpu"], node["count"])
            nodes.append(node)
        if not nodes:
            raise ValueError("add at least one node")
        if len(nodes) > 64:
            raise ValueError("64 nodes is the limit")
        cfg["nodes"] = nodes
    except (KeyError, TypeError, AttributeError, OverflowError) as e:
        raise ValueError(f"bad config value: {e}") from None
    return cfg


class Sim:
    def __init__(self, cfg, record=False):
        self.cfg = cfg = clean_config(cfg)
        self.now, self.heap, self._seq = 0.0, [], count()
        self.record = record                    # keep every request (used by Compare)
        self.requests = []
        self.nodes, self.ledgers = {}, {}
        for spec in cfg["nodes"]:
            self._add(spec)
        self.nic = {}                           # node id -> time its network link is free
        self.net_bytes = cfg["network_gbps"] / 8 * 1e9
        self.traffic = Workload(cfg["workload"], cfg["seed"])
        self.router = make_router(self, cfg["strategy"])
        self.queue, self.late = deque(), deque()   # late: already missed the first-token target
        self.active = 0
        self.counts, self.routes = Counter(), Counter()
        self.moved = 0.0                        # KV bytes sent
        self.wasted = 0.0                       # seconds a node idled while work waited
        self.firsts, self.ends = deque(), deque()  # recent (time, value) for live charts
        self.log = deque(maxlen=40)
        self.stop_traffic = float("inf")
        self._pumping, self._next_pump = False, 0.0
        self.at(0, self._arrival, False)
        self.at(TICK, self._tick)
        self.at(cfg["scrape_ms"] / 1000, self._scrape)

    # ---- events
    def at(self, t, fn, *args):
        heapq.heappush(self.heap, (t, next(self._seq), fn, args))

    def run_until(self, t, deadline=None, clock=None):
        """Advance to simulated time t; stop early if the wall clock passes `deadline`."""
        n = 0
        while self.heap and self.heap[0][0] <= t:
            self.now, _, fn, args = heapq.heappop(self.heap)
            fn(*args)
            n += 1
            if deadline and n % 200 == 0 and clock() > deadline:
                return
        self.now = max(self.now, t)

    def _arrival(self, real):
        if self.now >= self.stop_traffic:
            return
        if self.cfg["workload"]["arrivals"] == "closed":
            self._top_up()
            self.at(self.now + TICK, self._arrival, False)
            return
        if real:
            self._new_request()
        gap, real = self.traffic.next_gap(self.now)
        self.at(self.now + gap, self._arrival, real)

    def _top_up(self):
        want = int(self.cfg["workload"]["users"] * self.traffic.factor(self.now))
        # a few hundred at a time, so failing requests cannot loop forever at one instant
        for _ in range(min(500, want - self.active)):
            self._new_request()

    def _new_request(self):
        req = self.traffic.make(self.now)
        self.active += 1
        self.counts["arrived"] += 1
        if self.record:
            self.requests.append(req)
        self.dispatch(req)

    def burst(self, n):
        for _ in range(n):
            self._new_request()

    def _tick(self):
        nodes = [n for n in self.nodes.values() if n.alive]
        self._drain_queue()
        idle = sum(1 for n in nodes if not n.stepping and not n.waiting)
        if idle and (self.queue or self.late or any(n.waiting for n in nodes)):
            self.wasted += TICK * idle / len(nodes)
        self.at(self.now + TICK, self._tick)

    def _scrape(self):
        for n in self.nodes.values():
            led = self.ledgers[n.id]
            old = led.scrape
            new = dict(t=self.now, waiting=len(n.waiting), running=n.running, kv=n.kv / n.cap,
                       steps=n.steps, prompt=n.prompt_done, gen=n.gen_done, context=n.context)
            dt = self.now - old["t"]
            steps, prompt, gen = (new[k] - old[k] for k in ("steps", "prompt", "gen"))
            led.busy_until(self.now)
            # only time with work in flight says anything about speed; idle gaps do not
            if steps > 0 and led.busy_time > 0:
                led.speed.observe(led.busy_time, steps, prompt, gen,
                                  steps * (old["context"] + n.context) / 2)
            led.busy_time = 0.0
            if dt > 0:
                share = min(1.0, prompt * led.speed.prompt / dt)
                led.prefill_share += 0.2 * (share - led.prefill_share)
            led.scrape = new
        self.router.tick(self.now)
        self._drain_queue()
        self.at(self.now + self.cfg["scrape_ms"] / 1000, self._scrape)

    # ---- routing
    def dispatch(self, req, queued=False):
        action, node = self.router.route(req)
        if action == "queue":
            if queued:
                return False
            if len(self.queue) + len(self.late) >= self.cfg["queue_limit"]:
                self._fail(req, "queue full")
            else:
                req.route = "queue"
                getattr(self.router, "enqueue", self.queue.append)(req)
            return True
        self.act(req, action, node)
        return True

    def act(self, req, action, node):
        if action == "fail":
            self._fail(req, "no node can serve it")
            return
        if action == "split":
            req.route, req.p = "split", node.id
            self._send(node, Job(req, "prefill"))
        else:
            self._send_whole(req, node)

    def _send_whole(self, req, node, warm=False):
        if self.router.family == "flat":
            req.route = "normal"
        else:
            req.route = "whole on P" if node.role == "prefill" else "whole on D"
        self._send(node, Job(req, "whole", warm=warm))

    def _pump(self):
        self._pumping = False
        self._next_pump = self.now + 0.01
        if hasattr(self.router, "pump"):
            self.router.pump()
            self._pumping = False

    def _drain_queue(self):
        if hasattr(self.router, "pump"):
            # at most every 10 ms: the router has other things to do, and little changes faster
            if (self.queue or self.late) and not self._pumping:
                self._pumping = True
                self.at(max(self.now, self._next_pump), self._pump)
            return
        while self.queue and self.dispatch(self.queue[0], queued=True):
            self.queue.popleft()

    def _send(self, node, job):
        led, req = self.ledgers[node.id], job.req
        req.node = node.id
        # live cache contents (KV events), plus prefixes this router just sent here
        known = node.hit(req) or (req.prefix if req.group in led.warming else 0)
        job.pend = 1 if job.kind == "decode" else 16 if job.warm else max(1, req.prompt - known)
        led.busy_until(self.now)
        led.inflight += 1
        led.pending += job.pend
        led.pending_prompt += req.prompt
        if job.kind == "whole" and node.role == "prefill":
            led.whole += 1
        if job.kind != "decode":
            led.saw(req.group)
            led.warming[req.group] += 1
        node.submit(job)

    def _prefill_seen(self, node, job):
        """The router sees the first token (or P's reply): that prompt is no longer pending."""
        if job.pend:
            led = self.ledgers[node.id]
            led.pending -= job.pend
            if job.kind != "decode":
                led.warming[job.req.group] -= 1
                if not led.warming[job.req.group]:
                    del led.warming[job.req.group]
            led.pending_prompt -= job.req.prompt
            job.pend = 0

    def _closed(self, node, job):
        led = self.ledgers[node.id]
        self._prefill_seen(node, job)
        led.busy_until(self.now)
        led.inflight -= 1
        if job.kind == "whole" and node.role == "prefill":
            led.whole -= 1

    # ---- callbacks from nodes
    def prefill_done(self, node, job):
        req = job.req
        self._closed(node, job)
        action, target = self.router.pick_decode(req, node)
        if action == "split":
            self._send(target, Job(req, "decode", src=node))
        else:
            node.release_hold(req)
            if action == "whole":
                self._send_whole(req, target, warm=target is node)
            else:
                self._fail(req, "no decode node")
        self._drain_queue()

    def start_transfer(self, dst, job):
        src = job.src
        size = max(0, job.req.prompt - job.cached) * dst.speed.kv_bytes
        start = max(self.now, self.nic.get(src.id, 0), self.nic.get(dst.id, 0))
        end = start + size / self.net_bytes
        self.nic[src.id] = self.nic[dst.id] = end
        self.at(end + 0.004, self._transferred, src, src.epoch, dst, dst.epoch, job, size)

    def _transferred(self, src, src_epoch, dst, dst_epoch, job, size):
        if dst.epoch != dst_epoch:
            return                              # D died: kill() already re-routed this request
        if src.epoch != src_epoch:              # P died before D could read the KV
            dst.abort_transfer(job)
            self._closed(dst, job)
            self._lost(job.req)
            return
        self.moved += size
        src.release_hold(job.req)
        dst.transfer_done(job)

    def first_token(self, node, job):
        self._prefill_seen(node, job)
        req = job.req
        if req.first is None:
            req.first = self.now
            self.firsts.append((self.now, self.now - req.t))

    def finished(self, node, job):
        req = job.req
        self._closed(node, job)
        req.end, req.status = self.now, "done"
        tpot = (req.end - req.first) / max(1, req.output - 1)
        slo = self.cfg["slo"]
        good = req.first - req.t <= slo["ttft"] and tpot <= slo["tpot"]
        self.ends.append((self.now, tpot, good, req.output))
        self.counts["done"] += 1
        self.counts["good"] += good
        self.active -= 1
        self.routes[req.route] += 1
        self.router.learn_output(req)
        self.log.append((round(self.now, 2), req.id, req.prompt, req.output, req.route, req.p, node.id,
                         round(req.first - req.t, 3), round(tpot * 1000, 1), bool(good), req.why))
        self._drain_queue()

    def _fail(self, req, why):
        req.end, req.status, req.why = self.now, "failed", why
        self.counts["failed"] += 1
        self.active -= 1
        self.ends.append((self.now, None, False, 0))
        self.log.append((round(self.now, 2), req.id, req.prompt, req.output, "failed", req.p, None,
                         None, None, False, why))

    def _lost(self, req):
        """Its node died. Retry only if the client has not received anything yet."""
        req.tries += 1
        if req.first is not None:
            self._fail(req, "node died mid-answer")
        elif req.tries > 3:
            self._fail(req, "gave up after 3 retries")
        else:
            self.counts["retried"] += 1
            self.dispatch(req)

    # ---- live control of the cluster
    def _add(self, spec):
        self.nodes[spec["id"]] = Node(self, spec, speed_of(self.cfg["model"], spec["gpu"], spec["count"]))
        self._new_ledger(spec["id"])

    def _new_ledger(self, node_id):
        led = self.ledgers[node_id] = Ledger()
        led.busy_from = self.now
        led.speed.probe(self.nodes[node_id].speed, random.Random(f"probe-{node_id}-{self.cfg['seed']}"))

    def kill(self, node_id):
        node = self.nodes[node_id]
        if not node.alive:
            return
        lost, _ = node.kill()
        for job in lost:
            if job.kind == "decode" and job.src.alive:
                job.src.release_hold(job.req)
            self._closed(node, job)
        # work still queued on a D whose KV lived on the dead P
        for d in self.nodes.values():
            for job in [j for j in d.waiting if j.src is node and j.gen == 0]:
                d.waiting.remove(job)
                self._closed(d, job)
                lost.append(job)
        for job in lost:
            self._lost(job.req)

    def restore(self, node_id):
        old = self.nodes[node_id]
        if not old.alive:
            old.alive = True
            self._new_ledger(node_id)
            self._drain_queue()

    def drain(self, node_id, on):
        self.nodes[node_id].draining = bool(on)
        self._drain_queue()

    def apply(self, raw):
        """Change anything while running. Changed nodes restart; the rest keep working."""
        cfg = clean_config(raw)
        old, self.cfg = self.cfg, cfg
        self.net_bytes = cfg["network_gbps"] / 8 * 1e9
        self.traffic.cfg = cfg["workload"]
        want = {n["id"]: n for n in cfg["nodes"]}
        same_model = old["model"] == cfg["model"]
        for node_id in list(self.nodes):
            if not same_model or want.get(node_id) != self.nodes[node_id].spec:
                # swap the replacement in before re-routing, so lost work has somewhere to go
                gone = self.nodes[node_id]
                self.kill_and_replace(gone, want.get(node_id))
        for node_id, spec in want.items():
            if node_id not in self.nodes:
                self._add(spec)
        self.nodes = {i: self.nodes[i] for i in want}
        if old["strategy"] != cfg["strategy"]:
            learned = self.router.out_mean
            self.router = make_router(self, cfg["strategy"])
            self.router.out_mean = learned
        waiting = [*self.late, *self.queue]
        self.queue, self.late = deque(), deque()
        for req in waiting:
            self.dispatch(req)

    def kill_and_replace(self, node, spec):
        node.draining = True                    # keep retries away from it
        self.kill(node.id)
        del self.nodes[node.id], self.ledgers[node.id]
        if spec:
            self._add(spec)

    # ---- read-outs
    def snapshot(self, window=10.0):
        t0 = self.now - window
        for q in (self.firsts, self.ends):
            while q and q[0][0] < t0:
                q.popleft()
        span = max(0.5, min(window, self.now))
        ttft = [v for _, v in self.firsts]
        done = [e for e in self.ends if e[1] is not None]
        slo = self.cfg["slo"]
        return {
            "t": self.now, "rate": self.cfg["workload"]["rate"] * self.traffic.factor(self.now),
            "queue": len(self.queue) + len(self.late), "active": self.active,
            "ttft50": pct(ttft, 50), "ttft95": pct(ttft, 95),
            "tpot50": pct([e[1] for e in done], 50), "tpot95": pct([e[1] for e in done], 95),
            "rps": len(done) / span, "good_rps": sum(e[2] for e in done) / span,
            "attain": sum(e[2] for e in done) / len(self.ends) if self.ends else None,
            "tokens": sum(len(n.decoding) / n.last_step for n in self.nodes.values() if n.stepping),
            "counts": dict(self.counts), "routes": dict(self.routes), "moved": self.moved,
            "wasted": self.wasted / self.now if self.now else 0, "slo": slo,
            "nodes": [self._node(n) for n in self.nodes.values()],
            "log": list(self.log)[-14:],
        }

    def _node(self, n):
        held = sum(n.holds.values())
        kinds = Counter(j.kind for j in [*n.decoding, *n.prefilling])
        return {"id": n.id, "role": n.role, "gpu": n.spec["gpu"], "count": n.spec["count"],
                "alive": n.alive, "draining": n.draining, "busy": n.busy_time,
                "waiting": len(n.waiting), "prefilling": len(n.prefilling), "decoding": len(n.decoding),
                "incoming": len(n.transferring), "whole": kinds["whole"], "max_seqs": n.max_seqs,
                "kv": n.kv / n.cap, "held": held / n.cap, "preempted": n.preemptions,
                "step_ms": n.last_step * 1000}


def pct(values, p):
    if not values:
        return None
    s = sorted(values)
    return s[min(len(s) - 1, int(len(s) * p / 100))]
