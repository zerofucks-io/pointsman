#!/usr/bin/env python3
"""Measure an OpenAI-compatible endpoint. Run it the same way against each router.

    BENCH_API_KEY=... python benchmarks/bench.py --url https://host/v1 --model NAME --suite ramp --out a.json

Suites: sizes (one request at a time, growing prompts), ramp (growing concurrency),
shared (requests with a common long prefix). Prompts are fresh on every run, so one
router cannot profit from the cache another run left behind.
"""
import argparse
import asyncio
import json
import os
import random
import time
import uuid

import aiohttp

WORDS = "river stone cloud engine garden window market signal forest bridge copper lantern harbor meadow circuit".split()


def words(n, seed):
    r = random.Random(seed)
    return " ".join(r.choice(WORDS) for _ in range(n))


def prompt(tokens, seed, shared=""):
    body = words(int(tokens * 0.9), seed)
    return f"{shared}Note {seed}. {body}\n\nWrite a long, detailed story about these things."


def pct(values, p):
    v = sorted(values)
    return v[min(len(v) - 1, int(len(v) * p))] if v else None


async def request(session, args, text, out):
    body = {"model": args.model, "messages": [{"role": "user", "content": text}], "max_tokens": out,
            "ignore_eos": True, "stream": True, "stream_options": {"include_usage": True}}
    start = time.perf_counter()
    stamps, usage = [], {}
    try:
        async with session.post(args.url.rstrip("/") + "/chat/completions", json=body) as r:
            if r.status != 200:
                return {"error": f"HTTP {r.status}"}
            async for raw in r.content:
                if not raw.startswith(b"data:") or raw[5:].strip() == b"[DONE]":
                    continue
                data = json.loads(raw[5:])
                usage = data.get("usage") or usage
                for choice in data.get("choices") or []:
                    delta = choice.get("delta") or {}
                    if delta.get("content") or delta.get("reasoning") or delta.get("reasoning_content"):
                        stamps.append(time.perf_counter())
    except (aiohttp.ClientError, asyncio.TimeoutError, ValueError) as e:
        return {"error": type(e).__name__}
    if not stamps or not usage.get("completion_tokens"):
        return {"error": "incomplete stream"}
    end = time.perf_counter()
    tokens = usage["completion_tokens"]
    return {"start": start, "end": end, "ttft": stamps[0] - start, "e2e": end - start,
            "tpot": (stamps[-1] - stamps[0]) / max(1, tokens - 1),
            "max_gap": max((b - a for a, b in zip(stamps, stamps[1:])), default=0.0),
            "in": usage["prompt_tokens"], "out": tokens}


def steady_rate(ok, began):
    """Output tokens/s until 90% of requests had finished, so a few stragglers do not set the figure."""
    done = sorted(ok, key=lambda r: r["end"])[: max(1, int(len(ok) * 0.9))]
    return round(sum(r["out"] for r in done) / (done[-1]["end"] - began))


def summarise(name, results, wall, began, args):
    ok = [r for r in results if "error" not in r]
    errors = {}
    for r in results:
        if "error" in r:
            errors[r["error"]] = errors.get(r["error"], 0) + 1
    row = {"name": name, "requests": len(results), "errors": errors, "wall_s": round(wall, 2)}
    if ok:
        good = sum(r["ttft"] <= args.ttft and r["tpot"] <= args.tpot for r in ok)
        row.update(
            in_tokens=round(sum(r["in"] for r in ok) / len(ok)),
            out_tokens=round(sum(r["out"] for r in ok) / len(ok)),
            req_per_s=round(len(ok) / wall, 2),
            out_tok_per_s=round(sum(r["out"] for r in ok) / wall),
            total_tok_per_s=round(sum(r["in"] + r["out"] for r in ok) / wall),
            tok_per_s_per_request=round(1 / max(1e-9, pct([r["tpot"] for r in ok], .5))),
            steady_out_tok_per_s=steady_rate(ok, began),
            stalled_over_5s=sum(r["ttft"] > 5 for r in ok),
            within_targets=round(good / len(results), 3))
        for key, scale in (("ttft", 1000), ("tpot", 1000), ("e2e", 1000), ("max_gap", 1000)):
            for p in (50, 95, 99):
                row[f"{key}_p{p}_ms"] = round(scale * pct([r[key] for r in ok], p / 100), 1)
    return row


def show(row):
    if "ttft_p50_ms" not in row:
        print(f"{row['name']:14} all failed {row['errors']}", flush=True)
        return
    print(f"{row['name']:14} n={row['requests']:4} err={sum(row['errors'].values()):3} "
          f"ttft p50/p95 {row['ttft_p50_ms']:8.0f}/{row['ttft_p95_ms']:8.0f} ms  "
          f"tpot p50/p95 {row['tpot_p50_ms']:5.1f}/{row['tpot_p95_ms']:5.1f} ms  "
          f"e2e p50 {row['e2e_p50_ms']:7.0f} ms  out {row['out_tok_per_s']:6} tok/s  "
          f"steady {row['steady_out_tok_per_s']:6} tok/s  {row['req_per_s']:6.2f} req/s  stalled {row['stalled_over_5s']}", flush=True)


async def level(session, args, name, concurrency, count, tokens, out, shared=""):
    gate = asyncio.Semaphore(concurrency)
    run = uuid.uuid4().hex

    async def one(i):
        async with gate:
            return await request(session, args, prompt(tokens, f"{run}-{i}", shared), out)

    began = time.perf_counter()
    results = await asyncio.gather(*(one(i) for i in range(count)))
    row = summarise(name, results, time.perf_counter() - began, began, args)
    show(row)
    return row


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True, help="base URL ending in /v1")
    ap.add_argument("--model", required=True)
    ap.add_argument("--suite", choices=("sizes", "ramp", "shared"), default="ramp")
    ap.add_argument("--concurrency", type=int, nargs="+", default=[1, 4, 16, 64])
    ap.add_argument("--prompt-tokens", type=int, default=2000)
    ap.add_argument("--output-tokens", type=int, default=200)
    ap.add_argument("--per-level", type=int, default=3, help="requests per unit of concurrency (at least 12)")
    ap.add_argument("--timeout", type=float, default=60)
    ap.add_argument("--ttft", type=float, default=2.0, help="target, seconds")
    ap.add_argument("--tpot", type=float, default=0.05, help="target, seconds")
    ap.add_argument("--out", help="write results as JSON")
    args = ap.parse_args()
    headers = {}
    if os.environ.get("BENCH_API_KEY"):
        headers["Authorization"] = "Bearer " + os.environ["BENCH_API_KEY"]
    rows = []
    async with aiohttp.ClientSession(headers=headers, timeout=aiohttp.ClientTimeout(total=args.timeout),
                                     connector=aiohttp.TCPConnector(limit=0, keepalive_timeout=60)) as s:
        if args.suite == "sizes":
            for tokens in (100, 2000, 8000, 32000, 100000):
                rows.append(await level(s, args, f"prompt {tokens}", 1, 5, tokens, args.output_tokens))
        elif args.suite == "shared":
            prefix = "Background: " + words(7000, uuid.uuid4().hex) + "\n\n"
            for c in args.concurrency:
                rows.append(await level(s, args, f"shared c={c}", c, max(12, c * args.per_level), 500,
                                        args.output_tokens, prefix))
        else:
            for c in args.concurrency:
                row = await level(s, args, f"c={c}", c, max(12, c * args.per_level),
                                  args.prompt_tokens, args.output_tokens)
                rows.append(row)
                # stop before a struggling server is pushed further
                if sum(row["errors"].values()) > 0.2 * row["requests"] or row.get("ttft_p50_ms", 1e9) > 10000:
                    print("stopping the ramp: the server is struggling", flush=True)
                    break
    if args.out:
        with open(args.out, "w") as f:
            json.dump({"url": args.url, "suite": args.suite, "at": time.strftime("%F %T"), "rows": rows}, f, indent=1)


if __name__ == "__main__":
    asyncio.run(main())
