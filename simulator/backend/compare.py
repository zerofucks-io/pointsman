"""Run the same traffic through several routers at several load levels."""
import copy
import time

from .sim import Sim, clean_config, pct

WARMUP = 20.0     # seconds of half load first, not measured, so routers and caches are warm
DRAIN = 900.0     # simulated seconds allowed for the last requests to finish
WALL_LIMIT = 150  # real seconds per run


def run_one(cfg, strategy, rate, seconds, seed):
    cfg = copy.deepcopy(clean_config(cfg))
    cfg["strategy"], cfg["seed"] = strategy, seed
    closed = cfg["workload"]["arrivals"] == "closed"
    if closed:
        cfg["workload"]["users"] = int(rate)
    else:
        cfg["workload"]["rate"] = rate
    sim = Sim(cfg, record=True)
    sim.traffic.warm = WARMUP
    seconds += WARMUP
    sim.stop_traffic = seconds
    began = time.monotonic()
    give_up = began + WALL_LIMIT
    sim.run_until(WARMUP, give_up, time.monotonic)
    before = {n.id: n.busy_time for n in sim.nodes.values()}, sim.wasted
    sim.run_until(seconds, give_up, time.monotonic)
    if time.monotonic() > give_up:
        raise RuntimeError(f"{strategy} at load {rate:g} was too slow to simulate; use a smaller load")
    span = seconds - WARMUP
    busy = {n.id: (n.busy_time - before[0][n.id]) / span for n in sim.nodes.values()}
    wasted = (sim.wasted - before[1]) / span
    end = seconds + DRAIN
    while sim.active and sim.now < end and time.monotonic() < give_up:
        sim.run_until(sim.now + 0.5, give_up, time.monotonic)
    seen = [r for r in sim.requests if r.t >= WARMUP]
    done = [r for r in seen if r.status == "done"]
    slo = cfg["slo"]
    tpots = [(r.end - r.first) / max(1, r.output - 1) for r in done]
    good = sum(1 for r, x in zip(done, tpots) if r.first - r.t <= slo["ttft"] and x <= slo["tpot"])
    # a request that never got its first token counts with the time it has waited so far
    ttfts = [(r.first if r.first is not None else sim.now) - r.t for r in seen]
    ok = {r.id for r, x in zip(done, tpots) if r.first - r.t <= slo["ttft"] and x <= slo["tpot"]}
    # fairness: do the biggest requests meet their targets as often as the rest?
    def big(size):
        part = sorted(seen, key=size)[len(seen) * 3 // 4:]
        return sum(r.id in ok for r in part) / len(part) if part else None
    pools = {}
    for role in ("prefill", "decode"):
        ids = [n.id for n in sim.nodes.values() if n.role == role]
        pools[role] = sum(busy[i] for i in ids) / len(ids) if ids else None
    return {
        "strategy": strategy, "rate": rate, "seed": seed,
        "offered": len(seen) / span, "goodput": good / span,
        "attain": good / len(seen) if seen else None,
        "ttft50": pct(ttfts, 50), "ttft95": pct(ttfts, 95), "ttft99": pct(ttfts, 99),
        "attain_long_prompt": big(lambda r: r.prompt), "attain_long_answer": big(lambda r: r.output),
        "tpot50": pct(tpots, 50), "tpot95": pct(tpots, 95),
        "busy_p": pools["prefill"], "busy_d": pools["decode"], "wasted": wasted,
        "moved_gb": sim.moved / 1e9, "preempted": sum(n.preemptions for n in sim.nodes.values()),
        "unfinished": len(seen) - len(done), "routes": dict(sim.routes),
        "wall": time.monotonic() - began,
    }


def average(rows):
    """Average repeats of one (strategy, rate) cell. Counts are averaged too."""
    out = dict(rows[0])
    for k, v in rows[0].items():
        if k in ("strategy", "rate", "seed", "routes"):
            continue
        vals = [r[k] for r in rows if r[k] is not None]
        out[k] = sum(vals) / len(vals) if vals else None
    out["goodput_min"] = min(r["goodput"] for r in rows)
    out["goodput_max"] = max(r["goodput"] for r in rows)
    out["routes"] = {k: sum(r["routes"].get(k, 0) for r in rows) / len(rows)
                     for k in {k for r in rows for k in r["routes"]}}
    return out


def suggest_levels(cfg):
    """Six load levels around the point where ordinary routing starts to miss its targets."""
    cfg = clean_config(cfg)
    closed = cfg["workload"]["arrivals"] == "closed"

    def ok(rate):
        # best of standard PD and ordinary vLLM
        return any((run_one(cfg, s, rate, 120, 1)["attain"] or 0) >= 0.5
                   for s in ("flat_kv_aware", "pd_kv_aware"))

    lo, hi = 0.0, 8.0 if closed else 1.0
    while hi < 4096 and ok(hi):
        lo, hi = hi, hi * 2
    for _ in range(4):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if ok(mid) else (lo, mid)
    edge = (lo + hi) / 2
    levels = [edge * f for f in (0.4, 0.6, 0.8, 1.0, 1.2, 1.5)]
    if closed:
        return sorted({max(1, round(v)) for v in levels})
    return [float(f"{v:.2g}") for v in levels]
