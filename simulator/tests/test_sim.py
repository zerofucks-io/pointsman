"""Run from the project root:  python -m pytest simulator/tests"""
import copy
import random

import pytest

from simulator.backend.compare import run_one
from simulator.backend.routers import STRATEGIES, SpeedModel
from simulator.backend.sim import DEFAULT, Sim, clean_config


def config(strategy="pointsman", p=2, d=2, **workload):
    cfg = copy.deepcopy(DEFAULT)
    cfg["strategy"] = strategy
    base = cfg["nodes"][0]
    cfg["nodes"] = ([{**base, "id": f"P{i}", "role": "prefill"} for i in range(p)]
                    + [{**base, "id": f"D{i}", "role": "decode"} for i in range(d)])
    cfg["workload"].update(workload)
    return cfg


def check(sim):
    """Things that must hold at any moment."""
    for n in sim.nodes.values():
        led = sim.ledgers[n.id]
        assert n.busy_time <= sim.now + 1e-6, "a node did more than one second of work per second"
        assert n.running <= n.max_seqs
        grown = sum(j.tokens + n.steps - j.joined for j in n.decoding)
        assert n.context == grown
        fixed = sum(j.tokens for j in [*n.prefilling, *n.transferring]) + sum(n.holds.values())
        assert n.kv == grown + fixed, "KV accounting drifted"
        assert n.held == sum(n.holds.values()) and n.load == len(n.jobs())
        assert 0 <= n.kv <= n.cap + n.max_seqs
        assert led.inflight == len(n.jobs()), "router ledger drifted"
        assert led.pending >= 0 and led.pending_prompt >= 0 and led.whole >= 0
    c = sim.counts
    assert c["arrived"] == c["done"] + c["failed"] + sim.active


def finish(sim, limit=2000):
    sim.stop_traffic = sim.now
    end = sim.now + limit
    while sim.active and sim.now < end:
        sim.run_until(sim.now + 1)
    assert sim.active == 0, "requests got stuck"
    for n in sim.nodes.values():
        led = sim.ledgers[n.id]
        assert (n.kv, n.context, led.inflight, led.pending, led.pending_prompt, led.whole) == (0,) * 6


@pytest.mark.parametrize("strategy", STRATEGIES)
@pytest.mark.parametrize("load", [dict(rate=20), dict(rate=6, output=2000, prompt=1000),
                                  dict(rate=8, prompt=6000, pattern="bursts")])
def test_invariants_and_no_leaks(strategy, load):
    sim = Sim(config(strategy, **load), record=True)
    for t in range(1, 41):
        sim.run_until(t)
        check(sim)
    finish(sim)
    assert sim.counts["failed"] == 0
    assert all(r.t < r.first <= r.end for r in sim.requests)
    # every output token is produced exactly once, unless a preempted request recomputes nothing
    assert sum(n.gen_done for n in sim.nodes.values()) == sum(r.output for r in sim.requests)


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_small_kv_preempts_but_finishes(strategy):
    cfg = config(strategy, rate=2, prompt=2500, output=1200)
    for n in cfg["nodes"]:
        n["gpu"] = "RTX 4090"
    sim = Sim(cfg)
    for t in range(1, 61):
        sim.run_until(t)
        check(sim)
    finish(sim, 5000)


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_chaos(strategy):
    """Random kills, restores, drains and resizes never leak or lose a request."""
    rng = random.Random(7)
    sim = Sim(config(strategy, rate=25, output=400))
    extra = 0
    for t in range(1, 120):
        sim.run_until(t * 0.5)
        node = rng.choice(list(sim.nodes))
        act = rng.random()
        if act < 0.2:
            sim.kill(node)
        elif act < 0.5:
            sim.restore(node)
        elif act < 0.6:
            sim.drain(node, rng.random() < 0.5)
        elif act < 0.7:
            cfg = copy.deepcopy(sim.cfg)
            extra += 1
            cfg["nodes"][rng.randrange(len(cfg["nodes"]))]["max_seqs"] = rng.choice([64, 128, 256])
            cfg["strategy"] = rng.choice(list(STRATEGIES))
            if len(cfg["nodes"]) > 3 and rng.random() < 0.5:
                cfg["nodes"].pop()
            else:
                cfg["nodes"].append({**cfg["nodes"][0], "id": f"X{extra}"})
            sim.apply(cfg)
        check(sim)
    for node in sim.nodes:
        sim.restore(node)
        sim.drain(node, False)
    finish(sim)


def test_same_traffic_for_every_router():
    seen = []
    for s in ("pointsman", "pd_random", "flat_round_robin"):
        sim = Sim(config(s), record=True)
        sim.run_until(20)
        seen.append([(r.t, r.prompt, r.output, r.group) for r in sim.requests])
    assert seen[0] == seen[1] == seen[2]


def test_runs_are_repeatable():
    a, b = (run_one(config(), "pointsman", 20, 20, 3) for _ in range(2))
    a.pop("wall"), b.pop("wall")
    assert a == b


def test_routes_respect_the_mechanism():
    routes = lambda s, **w: set(Sim_run(config(s, **w)).routes)
    assert routes("pd_round_robin", rate=20) == {"split"}
    assert routes("flat_kv_aware", rate=20) == {"normal"}
    assert "whole on P" in Sim_run(config("pointsman", rate=8, output=2000, prompt=500), 90).routes


def Sim_run(cfg, t=30):
    sim = Sim(cfg)
    sim.run_until(t)
    return sim


def test_closed_loop_holds_the_number_of_users():
    sim = Sim_run(config(arrivals="closed", users=40))
    assert 35 <= sim.active <= 40


def test_burst_average_matches_the_rate():
    sim = Sim_run(config(rate=30, pattern="bursts", period=10), 100)
    assert sim.counts["arrived"] == pytest.approx(3000, rel=0.1)


def test_speed_model_learns():
    m = SpeedModel()
    rng = random.Random(0)
    for _ in range(300):
        steps, prompt, gen = rng.randint(5, 40), rng.randint(0, 9000), rng.randint(0, 3000)
        m.observe(steps * 0.008 + prompt * 5e-5 + gen * 2e-5, steps, prompt, gen)
    assert m.step == pytest.approx(0.008, rel=0.05)
    assert m.prompt == pytest.approx(5e-5, rel=0.05)


@pytest.mark.parametrize("bad", [{"strategy": "x"}, {"nodes": []}, {"nodes": [{"id": "a"}]}, [],
                                 {"workload": {"rate": "fast"}}, {"workload": {"rate": float("nan")}},
                                 {"model": "Llama 3.1 70B"}])
def test_bad_config_is_explained(bad):
    with pytest.raises(ValueError):
        clean_config(bad)


def test_idle_nodes_do_not_look_slow():
    """Speed learning must ignore idle gaps, or the router avoids exactly the idle nodes.

    Step and prompt cost cannot always be told apart, but their total must match real work.
    """
    sim = Sim_run(config("pd_round_robin", rate=2, prompt=500, output=1500), 60)
    for n in sim.nodes.values():
        s = sim.ledgers[n.id].speed
        guess = n.steps * s.step + n.prompt_done * s.prompt + n.gen_done * s.stream
        assert guess == pytest.approx(n.busy_time, rel=0.2), n.id
