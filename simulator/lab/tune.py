"""Score variants of Pointsman's settings on the dev scenarios against the best rival result.

    python -m simulator.lab.tune 12 '{}' '{"FEED": 2}' ...
"""
import json
import os
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from simulator.backend.pointsman import PointsmanV2
from .arena import CACHE, LOADS, SIZES, cell, play

BASE = Path(__file__).with_name("rivals.pkl")     # written and read only by this script
RIVALS = ["flat_llmd", "flat_kv_aware", "flat_capped", "pd_arrow"]
SECONDS = 30


def run(job):
    settings, i, load, rate, name = job
    keep = {k: getattr(PointsmanV2, k) for k in settings}
    for k, v in settings.items():
        setattr(PointsmanV2, k, v)
    r = cell("dev", i, load, rate, name, SECONDS)[3]
    for k, v in keep.items():
        setattr(PointsmanV2, k, v)
    return r


def main(count, variants):
    if not BASE.exists() or len(pickle.loads(BASE.read_bytes())) < count * len(LOADS):
        best = {}
        for i, load, _, r in play("dev", count, RIVALS, SECONDS):
            best[i, load] = max(best.get((i, load), 0), r.get("goodput", 0))
        BASE.write_bytes(pickle.dumps(best))
    best, rates = pickle.loads(BASE.read_bytes()), json.loads(CACHE.read_text())
    jobs = [({k: x for k, x in v.items() if k != "name"}, i, l, rates[f"dev-{i}"] * l, v.get("name", "pointsman"))
            for v in variants for i in range(count) for l in LOADS]
    order = sorted(range(len(jobs)), key=lambda j: -jobs[j][3])
    with ProcessPoolExecutor(max(1, (os.cpu_count() or 2) - 1)) as pool:
        fs = {j: pool.submit(run, jobs[j]) for j in order}
        out = [fs[j].result() for j in range(len(jobs))]
    print("attain by load, x-axis", LOADS, "| losses = cells more than 3% behind the best rival")
    n = count * len(LOADS)
    for k, v in enumerate(variants):
        part = out[k * n:(k + 1) * n]
        by = [sum(p["attain"] or 0 for p in part[j::len(LOADS)]) / count for j in range(len(LOADS))]
        long = sum(p["attain_long_prompt"] or 0 for p in part) / n
        lost = [(jobs[k * n + j][1], jobs[k * n + j][2], round(p["goodput"] / best[jobs[k * n + j][1], jobs[k * n + j][2]], 2))
                for j, p in enumerate(part) if p["goodput"] < 0.97 * best[jobs[k * n + j][1], jobs[k * n + j][2]]]
        print(f"{str(v)[:44]:44} mean {sum(by) / 4:.3f} ", " ".join(f"{b:.2f}" for b in by), f"long {long:.2f} losses {len(lost)}", lost[:7], flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]), [json.loads(v) for v in sys.argv[2:]])
