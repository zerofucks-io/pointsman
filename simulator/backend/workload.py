"""Request generator. It has its own random stream, so every router sees the same traffic."""
import math
import random

PRESETS = {
    "Chat": dict(prompt=1200, prompt_cv=0.8, output=300, output_cv=0.8, shared=0.3, groups=20),
    "RAG (long prompt, short answer)": dict(prompt=6000, prompt_cv=0.5, output=200, output_cv=0.6, shared=0.1, groups=20),
    "Reasoning (long answer)": dict(prompt=1000, prompt_cv=0.6, output=2000, output_cv=0.7, shared=0.1, groups=20),
    "Agents (shared context)": dict(prompt=8000, prompt_cv=0.4, output=250, output_cv=0.8, shared=0.75, groups=40),
    "Code completion": dict(prompt=2500, prompt_cv=0.6, output=60, output_cv=0.7, shared=0.4, groups=60),
}


class Request:
    __slots__ = ("id", "t", "prompt", "output", "group", "prefix", "first", "end",
                 "route", "p", "node", "tries", "status", "est_out", "why")

    def __init__(self, id, t, prompt, output, group, prefix):
        self.id, self.t = id, t
        self.prompt, self.output = prompt, output
        self.group, self.prefix = group, prefix
        self.first = self.end = None
        self.route = self.p = self.node = None
        self.tries, self.status, self.est_out, self.why = 0, "new", 0, ""


class Workload:
    def __init__(self, cfg, seed):
        self.cfg = cfg
        self.rng = random.Random(f"traffic-{seed}")
        self.n = 0
        self.warm = 0.0            # seconds of light, steady traffic before the real pattern

    def factor(self, t):
        c = self.cfg
        if t < self.warm:
            return 0.5
        t -= self.warm
        if c["pattern"] == "bursts":
            on = t % c["period"] < c["period"] * c["burst_share"]
            # keep the average at `rate`: quiet periods give back what bursts take
            quiet = max(0.0, (1 - c["burst_share"] * c["burst_x"]) / (1 - c["burst_share"]))
            return c["burst_x"] if on else quiet
        if c["pattern"] == "wave":
            return (1 + 0.8 * math.sin(2 * math.pi * t / c["period"]))
        if c["pattern"] == "ramp":
            return min(2.0, 2 * t / c["period"])
        return 1.0

    def _length(self, mean, cv):
        if cv <= 0:
            return mean
        s2 = math.log(1 + cv * cv)
        return self.rng.lognormvariate(math.log(mean) - s2 / 2, math.sqrt(s2))

    def make(self, t):
        c = self.cfg
        self.n += 1
        prefix = int(c["prompt"] * c["shared"])
        unique = max(16, int(self._length(max(16, c["prompt"] - prefix), c["prompt_cv"])))
        output = max(2, int(self._length(c["output"], c["output_cv"])))
        group = self.rng.randrange(c["groups"])
        return Request(self.n, t, min(prefix + unique, 120_000), min(output, 32_000), group, prefix)

    def next_gap(self, t):
        """Seconds to the next arrival, and whether a request really arrives then."""
        rate = self.cfg["rate"] * self.factor(t)
        gap = self.rng.expovariate(rate) if rate > 1e-9 else 1.0
        return (gap, True) if gap < 0.25 else (0.25, False)
