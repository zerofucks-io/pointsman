"""What Pointsman v2 promises."""
import pytest

from simulator.backend.compare import run_one
from simulator.backend.sim import Sim

from .test_sim import check, config, finish


def test_overload_does_not_collapse():
    """Far past capacity, most of the achievable work must still be on time."""
    busy = config(rate=17)
    peak = run_one(busy, "pointsman", 17, 30, 1)["goodput"]
    over = run_one(busy, "pointsman", 34, 30, 1)["goodput"]
    rival = run_one(busy, "flat_kv_aware", 34, 30, 1)["goodput"]
    assert over > 0.7 * peak
    assert over > 5 * rival


def test_light_load_is_perfect():
    r = run_one(config(rate=4), "pointsman", 4, 40, 1)
    assert r["attain"] > 0.99


def test_late_requests_are_still_served():
    sim = Sim(config(rate=45), record=True)
    for t in range(1, 21):
        sim.run_until(t)
        check(sim)
    assert sim.late, "this load should make some requests late"
    finish(sim)
    assert all(r.status == "done" for r in sim.requests)


@pytest.mark.parametrize("slo", [{"ttft": 0.02, "tpot": 0.05}, {"ttft": 2, "tpot": 0.002}])
def test_impossible_targets_do_not_block_traffic(slo):
    cfg = config(rate=5)
    cfg["slo"] = slo
    sim = Sim(cfg)
    sim.run_until(20)
    finish(sim)
    assert sim.counts["failed"] == 0


def test_survives_losing_a_whole_pool():
    sim = Sim(config(rate=8))
    sim.run_until(10)
    for n in list(sim.nodes.values()):
        if n.role == "decode":
            sim.kill(n.id)
    before = sim.counts["done"]
    sim.run_until(30)
    check(sim)
    assert sim.counts["done"] > before + 50, "P alone must keep serving"
    finish(sim)


def test_followers_reuse_a_prefix_in_progress():
    cfg = config(rate=10, prompt=5000, shared=0.9, groups=1, output=20)
    sim = Sim(cfg, record=True)
    sim.run_until(20)
    asked = sum(r.prompt for r in sim.requests)
    assert sum(n.prompt_done for n in sim.nodes.values()) < 0.3 * asked
