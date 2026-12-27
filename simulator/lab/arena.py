"""Random scenarios of every size. Tune on the "dev" set, judge once on the "exam" set.

    python -m simulator.lab.arena dev 16
"""
import copy
import json
import os
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from simulator.backend.compare import run_one
from simulator.backend.hardware import MODELS, speed_of
from simulator.backend.sim import DEFAULT, clean_config

CACHE = Path(__file__).with_name("edges.json")
LOADS = (0.6, 0.9, 1.2, 1.8)
RIVALS = ["pd_kv_aware", "pd_cache_aware", "pd_round_robin", "pd_bypass", "pd_dynamo", "pd_arrow", "pd_taichi",
          "flat_kv_aware", "flat_llmd", "flat_power_of_two", "flat_capped"]
SIZES = {"small": (2, 4), "medium": (5, 10), "large": (12, 24)}


def scenario(kind, i):
    rng = random.Random(f"{kind}-{i}")
    size = list(SIZES)[i % 3]
    total = rng.randint(*SIZES[size])
    p = max(1, min(total - 1, round(total * rng.uniform(0.2, 0.7))))
    model = rng.choice(["Llama 3.1 8B", "Llama 3.1 8B", "Qwen3 32B"])
    gpus = [("A100 80GB", 1), ("H100 80GB", 1), ("L40S", 1), ("H200 141GB", 1)]
    if model != "Llama 3.1 8B":
        gpus = [("A100 80GB", 2), ("H100 80GB", 2), ("H200 141GB", 1)]
    kinds = [rng.choice(gpus)]
    if rng.random() < 0.3:
        kinds.append(rng.choice(gpus))                     # mixed hardware
    log = lambda a, b: a * (b / a) ** rng.random()
    cfg = copy.deepcopy(DEFAULT)
    cfg["model"] = model
    cfg["nodes"] = []
    for k in range(total):
        gpu, count = kinds[k % len(kinds)]
        cfg["nodes"].append({"id": f"P{k}" if k < p else f"D{k}", "role": "prefill" if k < p else "decode",
                             "gpu": gpu, "count": count, "max_seqs": rng.choice([256, 256, 128]), "max_batch": 8192})
    base = max(speed_of(model, *k).base for k in kinds)
    cfg["slo"] = {"ttft": rng.choice([1.0, 2.0, 2.0, 5.0]),
                  "tpot": max(rng.choice([0.03, 0.05, 0.05, 0.1]), round(base * 2, 3))}
    prompt = int(log(200, 8000))
    cfg["workload"].update(prompt=prompt, output=int(log(60, 1500)), prompt_cv=rng.uniform(0.3, 1.2),
                           output_cv=rng.uniform(0.3, 1.2), shared=rng.choice([0, 0.2, 0.5, 0.8]),
                           groups=rng.choice([5, 30, 200]), pattern=rng.choice(["steady", "steady", "bursts", "wave"]),
                           period=rng.choice([15, 30]), burst_x=rng.choice([2, 4]), burst_share=0.2)
    return size, clean_config(cfg)


def edge(kind, i, seconds=40):
    """Load at which the better of two plain routers meets the targets for half the requests."""
    _, cfg = scenario(kind, i)
    seconds = seconds // 2 if len(cfg["nodes"]) > 9 else seconds
    ok = lambda r: any((run_one(cfg, s, r, seconds, 99)["attain"] or 0) >= 0.5
                       for s in ("flat_kv_aware", "pd_kv_aware"))
    # start near the size of the answer: prompt and answer work per request, rough
    lo, hi = 0.0, 2000 * len(cfg["nodes"]) / (cfg["workload"]["prompt"] + 4 * cfg["workload"]["output"])
    while hi < 3000 and ok(hi):
        lo, hi = hi, hi * 2
    for _ in range(4):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if ok(mid) else (lo, mid)
    return (lo + hi) / 2


def cell(kind, i, load, rate, name, seconds):
    _, cfg = scenario(kind, i)
    try:
        return i, load, name, run_one(cfg, name, rate, seconds, 1)
    except RuntimeError as e:
        return i, load, name, {"error": str(e)}


def play(kind, count, names, seconds=40, loads=LOADS):
    known = json.loads(CACHE.read_text()) if CACHE.exists() else {}
    with ProcessPoolExecutor(max(1, (os.cpu_count() or 2) - 1)) as pool:
        todo = {i: pool.submit(edge, kind, i) for i in range(count) if f"{kind}-{i}" not in known}
        for i, f in todo.items():
            known[f"{kind}-{i}"] = f.result()
            CACHE.write_text(json.dumps(known, indent=1))
        # big runs first, so all cores finish together
        jobs = [(i, l, n) for i in range(count) for l in loads for n in names]
        jobs.sort(key=lambda j: -known[f"{kind}-{j[0]}"] * j[1])
        fs = [pool.submit(cell, kind, i, l, known[f"{kind}-{i}"] * l, n, seconds) for i, l, n in jobs]
        return [f.result() for f in fs]


def score(rows, names):
    """Share of the best result in each cell, averaged; plus outright wins and worst case."""
    cells = {}
    for i, load, name, r in rows:
        cells.setdefault((i, load), {})[name] = r.get("goodput", 0.0)
    table = {n: {"all": [], **{s: [] for s in SIZES}, **{l: [] for l in LOADS}} for n in names}
    for (i, load), got in cells.items():
        best = max(got.values())
        if best <= 0:
            continue
        for n in names:
            v = got.get(n, 0) / best
            for key in ("all", list(SIZES)[i % 3], load):
                table[n][key].append(v)
    mean = lambda x: sum(x) / len(x) if x else 0
    return sorted(({"name": n, "score": mean(t["all"]), "worst": min(t["all"], default=0),
                    "near": mean([v >= 0.98 for v in t["all"]]), **{k: mean(t[k]) for k in (*SIZES, *LOADS)}}
                   for n, t in table.items()), key=lambda r: -r["score"])


def show(board):
    keys = ["score", "near", "worst", *SIZES, *LOADS]
    print(f"{'':18}" + "".join(f"{str(k):>8}" for k in keys))
    for r in board:
        print(f"{r['name']:18}" + "".join(f"{r[k] * 100:8.0f}" for k in keys))


if __name__ == "__main__":
    kind, count = sys.argv[1], int(sys.argv[2])
    names = sys.argv[3].split(",") if len(sys.argv) > 3 else ["pointsman", "flat_pointsman", *RIVALS]
    began = time.time()
    rows = play(kind, count, names)
    (Path(__file__).with_name(f"{kind}-results.json")).write_text(json.dumps(rows))
    show(score(rows, names))
    for i, load, name, r in rows:
        if "error" in r:
            print("too slow:", i, load, name)
    slow = max(rows, key=lambda r: r[3].get("wall", 0))
    print(f"{time.time() - began:.0f}s; slowest", slow[0], slow[1], slow[2], round(slow[3].get("wall", 0), 1))
