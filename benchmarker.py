#!/usr/bin/env python3
"""Compare vllm-router with Pointsman and write the result to results.md.

Run it on the server that hosts both routers, so the network does not colour the numbers:

    python benchmarker.py --vllm-router-port 8000 --pointsman-router-port 8800 --concurrent-seqs 1,4,16,64

Only needs Python 3.10+ and aiohttp. If the server wants a key, set BENCH_API_KEY.

To keep it fair:
  * only one router is under load at any moment;
  * the order alternates between repeats, so neither always goes first;
  * every run uses new prompt text, so no router profits from another's prefix cache;
  * a level has a winner only if every repeat agrees and the gap is larger than 5%.
"""
import argparse
import asyncio
import json
import os
import random
import statistics
import sys
import time
import uuid

import aiohttp

NAMES = ("vllm-router", "pointsman")
WORDS = ("river stone cloud engine garden window market signal forest bridge "
         "copper lantern harbor meadow circuit").split()
MARGIN = 0.05


def pct(values, p):
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(len(ordered) * p))] if ordered else None


def median(values):
    values = [v for v in values if v is not None]
    return statistics.median(values) if values else None


def new_prompt(tokens):
    seed = uuid.uuid4().hex
    r = random.Random(seed)
    body = " ".join(r.choice(WORDS) for _ in range(max(1, int(tokens * 0.9))))
    return f"Note {seed}. {body}\n\nWrite a long, detailed story about these things."


async def request(session, url, args):
    body = {"model": args.model, "messages": [{"role": "user", "content": new_prompt(args.prompt_tokens)}],
            "max_tokens": args.output_tokens, "ignore_eos": True, "stream": True,
            "stream_options": {"include_usage": True}}
    start = time.perf_counter()
    stamps, usage, done = [], {}, False
    try:
        async with session.post(url + "/v1/chat/completions", json=body) as r:
            if r.status != 200:
                return {"error": f"HTTP {r.status}"}
            async for raw in r.content:
                if not raw.startswith(b"data:"):
                    continue
                if raw[5:].strip() == b"[DONE]":
                    done = True
                    continue
                data = json.loads(raw[5:])
                usage = data.get("usage") or usage
                for choice in data.get("choices") or []:
                    delta = choice.get("delta") or {}
                    if delta.get("content") or delta.get("reasoning") or delta.get("reasoning_content"):
                        stamps.append(time.perf_counter())
    except asyncio.TimeoutError:
        return {"error": "timeout"}
    except (aiohttp.ClientError, ValueError) as e:
        return {"error": type(e).__name__}
    if not done or not stamps or not usage.get("completion_tokens"):
        return {"error": "incomplete stream"}
    tokens = usage["completion_tokens"]
    return {"ttft": stamps[0] - start, "e2e": time.perf_counter() - start,
            "tpot": (stamps[-1] - stamps[0]) / max(1, tokens - 1),
            "in": usage.get("prompt_tokens", 0), "out": tokens}


async def get_json(session, url):
    try:
        async with session.get(url, timeout=aiohttp.ClientTimeout(total=10)) as r:
            return await r.json(content_type=None) if r.status == 200 else None
    except (aiohttp.ClientError, asyncio.TimeoutError, ValueError):
        return None


async def watch_queue(session, url, peak):
    """Note the longest queue Pointsman reports while a run is going."""
    while True:
        state = await get_json(session, url + "/router/state")
        if state:
            peak[0] = max(peak[0], state.get("queued", 0) + state.get("late", 0))
        await asyncio.sleep(0.25)


async def run(session, name, url, concurrency, args):
    """One router, one concurrency level, one repeat."""
    count = max(args.min_requests, concurrency * args.requests_per_seq)
    gate = asyncio.Semaphore(concurrency)

    async def one():
        async with gate:
            return await request(session, url, args)

    before, peak, watcher = None, [0], None
    if name == "pointsman":
        before = await get_json(session, url + "/router/state")
        watcher = asyncio.create_task(watch_queue(session, url, peak))
    began = time.perf_counter()
    results = await asyncio.gather(*(one() for _ in range(count)))
    wall = time.perf_counter() - began
    routes = {}
    if watcher:
        watcher.cancel()
        after = await get_json(session, url + "/router/state")
        if before and after:
            for key, value in after.get("counts", {}).items():
                delta = value - before.get("counts", {}).get(key, 0)
                if delta:
                    routes[key.removeprefix("route:")] = delta

    ok = [r for r in results if "error" not in r]
    errors = {}
    for r in results:
        if "error" in r:
            errors[r["error"]] = errors.get(r["error"], 0) + 1
    good = sum(r["ttft"] <= args.ttft and r["tpot"] <= args.tpot for r in ok)
    row = {"requests": count, "failed": count - len(ok), "errors": errors, "routes": routes,
           "peak_queue": peak[0], "within": good / count, "good_rps": good / wall,
           "rps": len(ok) / wall, "out_tps": sum(r["out"] for r in ok) / wall,
           "total_tps": sum(r["in"] + r["out"] for r in ok) / wall,
           "prompt_tokens": median([r["in"] for r in ok])}
    for key in ("ttft", "tpot", "e2e"):
        for p in (50, 95, 99):
            row[f"{key}{p}"] = pct([r[key] for r in ok], p / 100)
    return row


def combine(rows):
    """Median of the repeats; failures and routes are added up."""
    out = {k: median([r[k] for r in rows]) for k in rows[0] if k not in ("errors", "routes")}
    for key in ("requests", "failed"):
        out[key] = sum(r[key] for r in rows)
    out["peak_queue"] = max(r["peak_queue"] for r in rows)
    for key in ("errors", "routes"):
        out[key] = {}
        for r in rows:
            for name, value in r[key].items():
                out[key][name] = out[key].get(name, 0) + value
    return out


def winner(a_rows, b_rows, key, higher_is_better):
    """Name of the router that is ahead in every repeat by more than the margin, else None."""
    a, b = [r[key] for r in a_rows], [r[key] for r in b_rows]
    if any(v is None for v in a + b):
        return None
    if not higher_is_better:
        a, b = [-v for v in a], [-v for v in b]
    for name, mine, other in ((NAMES[0], a, b), (NAMES[1], b, a)):
        if min(mine) > max(other) and min(mine) - max(other) > MARGIN * abs(max(other)):
            return name
    return None


def verdict(runs):
    """The overall call for one level, in words."""
    a, b = runs[NAMES[0]], runs[NAMES[1]]
    if len(a) < 2:
        return "not judged: one repeat cannot show what is noise"
    for key, higher, label in (("good_rps", True, "more requests within targets per second"),
                               ("ttft95", False, "lower p95 first-token time")):
        name = winner(a, b, key, higher)
        if name:
            return f"**{name}**: {label}"
    return "tie (no difference beyond run-to-run noise)"


METRICS = (  # label, key, how to print, higher is better (None: not compared)
    ("Requests within targets", "within", "pct", True),
    ("Requests within targets per second", "good_rps", "num", True),
    ("Failed requests", "failed", "int", False),
    ("Output tokens per second", "out_tps", "num", True),
    ("Total tokens per second", "total_tps", "num", True),
    ("Requests per second", "rps", "num", True),
    ("Time to first token, p50", "ttft50", "ms", False),
    ("Time to first token, p95", "ttft95", "ms", False),
    ("Time to first token, p99", "ttft99", "ms", False),
    ("Time per output token, p50", "tpot50", "ms", False),
    ("Time per output token, p95", "tpot95", "ms", False),
    ("Time per output token, p99", "tpot99", "ms", False),
    ("End-to-end, p50", "e2e50", "ms", False),
    ("End-to-end, p95", "e2e95", "ms", False),
)


def show(value, kind):
    if value is None:
        return "-"
    if kind == "pct":
        return f"{value:.1%}"
    if kind == "int":
        return str(int(value))
    if kind == "ms":
        return f"{value * 1000:,.1f} ms"
    return f"{value:,.2f}" if value < 100 else f"{value:,.0f}"


def change(a, b):
    """How Pointsman differs from vllm-router."""
    if a is None or b is None or not a:
        return "-"
    return f"{(b - a) / a:+.0%}"


def report(args, results, note):
    lines = [
        "# vllm-router vs Pointsman", "",
        f"{time.strftime('%Y-%m-%d %H:%M')} · model `{args.model}` · {args.prompt_tokens} prompt tokens (approx.) · "
        f"{args.output_tokens} output tokens · {args.repeats} repeat(s) · "
        f"targets: first token {args.ttft} s, per token {args.tpot} s", "",
    ]
    if note:
        lines += [f"> {note}", ""]
    lines += ["## Summary", "",
              "| Concurrent | Within targets/s: vllm-router | Pointsman | p95 first token: vllm-router | Pointsman "
              "| Failed: vllm-router | Pointsman | Result |",
              "|---|---|---|---|---|---|---|---|"]
    for level, runs in results.items():
        a, b = combine(runs[NAMES[0]]), combine(runs[NAMES[1]])
        lines.append(f"| {level} | {show(a['good_rps'], 'num')} | {show(b['good_rps'], 'num')} "
                     f"| {show(a['ttft95'], 'ms')} | {show(b['ttft95'], 'ms')} "
                     f"| {a['failed']}/{a['requests']} | {b['failed']}/{b['requests']} | {verdict(runs)} |")
    lines += ["", f"A router wins a level only if it is ahead in every repeat by more than {MARGIN:.0%}. "
                  "Figures are the median of the repeats; failures are totals.", ""]
    for level, runs in results.items():
        a, b = combine(runs[NAMES[0]]), combine(runs[NAMES[1]])
        lines += [f"## {level} concurrent", "",
                  "| Metric | vllm-router | Pointsman | Pointsman vs vllm-router |", "|---|---|---|---|"]
        for label, key, kind, higher in METRICS:
            lines.append(f"| {label} | {show(a[key], kind)} | {show(b[key], kind)} | {change(a[key], b[key])} |")
        routes = ", ".join(f"{k} {v}" for k, v in sorted(b["routes"].items())) or "not reported"
        lines += ["", f"Pointsman routes: {routes}. Longest queue seen: {b['peak_queue']}."]
        for name, row in zip(NAMES, (a, b)):
            if row["errors"]:
                lines.append(f"{name} errors: " + ", ".join(f"{k} × {v}" for k, v in row["errors"].items()) + ".")
        lines.append("")
    routes = [combine(r[NAMES[1]]) for r in results.values()]
    if routes and all(set(r["routes"]) <= {"split"} and not r["peak_queue"] for r in routes):
        lines += ["## Note", "",
                  "Pointsman never queued a request or ran one on a single node, so these levels did not exercise "
                  "what makes it different. Try higher concurrency or longer outputs.", ""]
    with open(args.out, "w") as f:
        f.write("\n".join(lines))


async def check(session, urls, args):
    """Make sure each port really is the router it is said to be."""
    for name, url in urls.items():
        models = await get_json(session, url + "/v1/models")
        if not models or not models.get("data"):
            sys.exit(f"{name}: no answer from {url}/v1/models")
        args.model = args.model or models["data"][0]["id"]
    if not await get_json(session, urls["pointsman"] + "/router/state"):
        sys.exit(f"{urls['pointsman']} does not look like Pointsman (no /router/state). Are the ports swapped?")
    if await get_json(session, urls["vllm-router"] + "/router/state"):
        sys.exit(f"{urls['vllm-router']} is a Pointsman, not vllm-router. Check the ports.")
    for name, url in urls.items():
        probe = argparse.Namespace(**{**vars(args), "prompt_tokens": 50, "output_tokens": 8})
        result = await request(session, url, probe)
        if "error" in result:
            sys.exit(f"{name}: a test request failed: {result['error']}")


def levels(text):
    try:
        values = [int(v) for v in text.split(",") if v.strip()]
    except ValueError:
        raise argparse.ArgumentTypeError("use whole numbers separated by commas, such as 1,4,16") from None
    if not values or min(values) < 1:
        raise argparse.ArgumentTypeError("every level must be 1 or more")
    return values


def parse():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--vllm-router-port", type=int, required=True)
    ap.add_argument("--pointsman-router-port", type=int, required=True)
    ap.add_argument("--concurrent-seqs", type=levels, required=True, help="for example 1,4,16,64")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--model", help="default: the first model the server lists")
    ap.add_argument("--prompt-tokens", type=int, default=2000)
    ap.add_argument("--output-tokens", type=int, default=200)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--requests-per-seq", type=int, default=4, help="requests per unit of concurrency")
    ap.add_argument("--min-requests", type=int, default=20)
    ap.add_argument("--ttft", type=float, default=2.0, help="first-token target, seconds")
    ap.add_argument("--tpot", type=float, default=0.05, help="per-token target, seconds")
    ap.add_argument("--timeout", type=float, default=300)
    ap.add_argument("--pause", type=float, default=3, help="seconds of quiet between runs")
    ap.add_argument("--out", default="results.md")
    args = ap.parse_args()
    if args.vllm_router_port == args.pointsman_router_port:
        ap.error("the two ports must differ")
    if min(args.repeats, args.requests_per_seq, args.min_requests, args.prompt_tokens, args.output_tokens) < 1:
        ap.error("counts must be 1 or more")
    return args


async def main():
    args = parse()
    urls = {NAMES[0]: f"http://{args.host}:{args.vllm_router_port}",
            NAMES[1]: f"http://{args.host}:{args.pointsman_router_port}"}
    headers = {}
    if os.environ.get("BENCH_API_KEY"):
        headers["Authorization"] = "Bearer " + os.environ["BENCH_API_KEY"]
    timeout = aiohttp.ClientTimeout(total=args.timeout)
    async with aiohttp.ClientSession(headers=headers, timeout=timeout,
                                     connector=aiohttp.TCPConnector(limit=0)) as session:
        await check(session, urls, args)
        results, note = {}, ""
        for level in args.concurrent_seqs:
            runs = {name: [] for name in NAMES}
            for repeat in range(args.repeats):
                order = NAMES if (repeat + len(results)) % 2 == 0 else NAMES[::-1]
                for name in order:
                    await asyncio.sleep(args.pause)
                    row = await run(session, name, urls[name], level, args)
                    runs[name].append(row)
                    print(f"c={level:<4} repeat {repeat + 1}  {name:12} within {row['within']:6.1%}  "
                          f"ttft p95 {show(row['ttft95'], 'ms'):>12}  {row['out_tps']:8.0f} tok/s  "
                          f"failed {row['failed']}/{row['requests']}", flush=True)
            results[level] = runs
            report(args, results, note)          # written after every level, so a stop loses nothing
            if all(sum(r["failed"] for r in rows) > 0.5 * sum(r["requests"] for r in rows)
                   for rows in runs.values()):
                note = f"Stopped after {level} concurrent: more than half of all requests failed on both routers."
                print(note)
                report(args, results, note)
                break
    print(f"Written to {args.out}")


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        sys.exit("stopped; results.md holds the finished levels")
