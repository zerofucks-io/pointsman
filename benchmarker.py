#!/usr/bin/env python3
"""Compare vllm-router with Pointsman: speed, efficiency and GPU use. Writes results.md.

Run it on the server that hosts both routers, so the network does not colour the numbers:

    python benchmarker.py --vllm-router-port 8000 --pointsman-router-port 8800 --concurrent-seqs 1,4,16,64

Needs Python 3.10+ and aiohttp. With `rich` installed it shows a live terminal view.
GPUs are found with nvidia-smi and sampled without a break for the whole run. Workers on
other machines are read over ssh (key login needed). If the server wants a key, set
BENCH_API_KEY.

To keep it fair:
  * only one router is under load at any moment;
  * the order alternates between repeats, so neither always goes first;
  * every run uses new prompt text, so no router profits from another's prefix cache;
  * a level has a winner only if every repeat agrees and the gap is larger than 5%;
  * GPU activity between runs is flagged, since it means someone else is using the cluster.
"""
import argparse
import asyncio
import csv
import json
import os
import random
import re
import socket
import statistics
import sys
import time
import uuid
from bisect import bisect_left, bisect_right
from collections import deque
from urllib.parse import urlsplit

import aiohttp

try:
    from rich.console import Console, Group
    from rich.live import Live
    from rich.panel import Panel
    from rich.table import Table
    from rich.text import Text
except ImportError:          # the benchmark works without it, with plain lines
    Live = None

NAMES = ("vllm-router", "pointsman")
WORDS = ("river stone cloud engine garden window market signal forest bridge "
         "copper lantern harbor meadow circuit").split()
MARGIN = 0.05
BARS = "▁▂▃▄▅▆▇█"


def pct(values, p):
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(len(ordered) * p))] if ordered else None


def median(values):
    values = [v for v in values if v is not None]
    return statistics.median(values) if values else None


def mean(values):
    values = [v for v in values if v is not None]
    return sum(values) / len(values) if values else None


def spark(values, top=100.0):
    return "".join(BARS[min(len(BARS) - 1, int(max(0.0, v) / top * len(BARS)))] for v in values)


# ---------------------------------------------------------------- GPUs
FIELDS = "uuid,index,name,utilization.gpu,utilization.memory,power.draw,memory.used,memory.total"

# For every process using a GPU, print the command lines of it and its parents. The server's
# own command line, with its --port, is among them.
OWNERS = r"""nvidia-smi --query-compute-apps=gpu_uuid,pid --format=csv,noheader | while IFS=', ' read -r uuid pid; do
  p=$pid; n=0
  while [ "${p:-0}" -gt 1 ] 2>/dev/null && [ $n -lt 8 ]; do
    printf '%s\t%s\n' "$uuid" "$(tr '\000\n\t' '   ' < /proc/$p/cmdline 2>/dev/null)"
    p=$(awk '/^PPid:/{print $2}' /proc/$p/status 2>/dev/null); n=$((n+1))
  done
done"""


def number(text):
    try:
        return float(text)
    except ValueError:        # nvidia-smi prints [N/A] for what a card cannot report
        return None


def ssh_command(host, command):
    if host is None:
        return ["sh", "-c", command]
    return ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=5", "--", host, command]


async def capture(host, command, timeout=20):
    try:
        p = await asyncio.create_subprocess_exec(*ssh_command(host, command), stdin=asyncio.subprocess.DEVNULL,
                                                 stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
        out, err = await asyncio.wait_for(p.communicate(), timeout)
    except (OSError, asyncio.TimeoutError) as e:
        return None, type(e).__name__
    if p.returncode:
        return None, (err.decode(errors="replace").strip().splitlines() or ["failed"])[-1][:200]
    return out.decode(errors="replace"), ""


class Gpu:
    def __init__(self, host, uid, index, name, mem_total):
        self.host, self.uuid, self.index, self.name, self.mem_total = host, uid, index, name, mem_total
        self.workers = []                  # labels such as "prefill:18001"
        self.times = []                    # sample times, ascending
        self.samples = []                  # (util %, memory-bus %, watts, MiB used)
        self.recent = deque(maxlen=40)

    @property
    def label(self):
        return f"{self.host or 'local'}:{self.index}"

    def add(self, when, sample):
        self.times.append(when)
        self.samples.append(sample)
        self.recent.append(sample[0] or 0.0)

    def window(self, start, end):
        return self.samples[bisect_left(self.times, start):bisect_right(self.times, end)]


class GpuMonitor:
    """One long-running `nvidia-smi -lms` per machine, so nothing is missed between runs."""

    def __init__(self, interval_ms):
        self.interval = interval_ms
        self.gpus = {}                     # uuid -> Gpu
        self.problems = []
        self.tasks, self.processes = [], []

    async def add_host(self, host):
        where = host or "this machine"
        out, err = await capture(host, f"nvidia-smi --query-gpu={FIELDS} --format=csv,noheader,nounits")
        if out is None:
            self.problems.append(f"GPUs on {where} are not monitored: {err}")
            return
        for line in out.splitlines():
            f = [x.strip() for x in line.split(",")]
            if len(f) == 8 and f[0] not in self.gpus:
                self.gpus[f[0]] = Gpu(host, f[0], int(f[1]), f[2], number(f[7]))
        ready = asyncio.Event()
        self.tasks.append(asyncio.create_task(self.follow(host, ready)))
        try:
            await asyncio.wait_for(ready.wait(), 10)
        except asyncio.TimeoutError:
            self.problems.append(f"nvidia-smi on {where} sent no samples")

    async def follow(self, host, ready):
        command = f"nvidia-smi --query-gpu={FIELDS} --format=csv,noheader,nounits -lms {int(self.interval)}"
        # exec, so that stopping us stops nvidia-smi and not just a shell around it
        argv = ssh_command(host, "exec " + command)
        p = await asyncio.create_subprocess_exec(*argv, stdin=asyncio.subprocess.DEVNULL,
                                                 stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL)
        self.processes.append(p)
        async for raw in p.stdout:
            f = [x.strip() for x in raw.decode(errors="replace").split(",")]
            if len(f) == 8 and f[0] in self.gpus:
                self.gpus[f[0]].add(time.monotonic(), (number(f[3]), number(f[4]), number(f[5]), number(f[6])))
                ready.set()
        self.problems.append(f"GPU monitoring on {host or 'this machine'} stopped before the end")

    async def assign(self, workers, override):
        """Work out which GPU belongs to which worker. workers: {(host, port): label}."""
        for (host, port), label in workers.items():
            for gpu in self.gpus.values():
                if gpu.host == host and gpu.index in override.get(port, ()):
                    gpu.workers.append(label)
        for host in {g.host for g in self.gpus.values()}:
            out, _ = await capture(host, OWNERS)
            for line in (out or "").splitlines():
                uid, _, cmdline = line.partition("\t")
                found = re.search(r"--port[= ](\d+)", cmdline)
                port = int(found[1]) if found else (8000 if re.search(r"\bvllm\b.*\bserve\b", cmdline) else None)
                label = workers.get((host, port))
                if label and port not in override and uid in self.gpus and label not in self.gpus[uid].workers:
                    self.gpus[uid].workers.append(label)

    def cluster(self):
        """The GPUs that run the workers; every GPU if that could not be worked out."""
        mine = [g for g in self.gpus.values() if g.workers]
        return mine or list(self.gpus.values())

    def busy_now(self, seconds=1.0):
        now = time.monotonic()
        return mean([mean([s[0] for s in g.window(now - seconds, now)]) for g in self.cluster()])

    def measure(self, start, end, tokens, out_tokens):
        """GPU figures for one run."""
        gpus, per_gpu, roles = self.cluster(), {}, {}
        for g in gpus:
            samples = g.window(start, end)
            util = mean([s[0] for s in samples])
            if util is None:
                continue
            per_gpu[g.label] = {"util": util, "busy": mean([100.0 * (s[0] > 0) for s in samples if s[0] is not None]),
                                "power": mean([s[2] for s in samples]), "mem": max((s[3] or 0 for s in samples), default=0),
                                "bus": mean([s[1] for s in samples])}
            for label in g.workers or ["unassigned"]:
                roles.setdefault(label, []).append(util)
        power = [v["power"] for v in per_gpu.values()]
        watts = sum(power) if power and None not in power else None
        joules = watts * (end - start) if watts else None
        series = []
        for i in range(40):
            a, b = start + (end - start) * i / 40, start + (end - start) * (i + 1) / 40
            v = mean([s[0] for g in gpus for s in g.window(a, b)])
            series.append(v if v is not None else (series[-1] if series else 0.0))
        return {"gpu_util": mean([v["util"] for v in per_gpu.values()]),
                "gpu_busy": mean([v["busy"] for v in per_gpu.values()]),
                "gpu_watts": watts, "energy_j": joules,
                "tok_per_j": tokens / joules if joules else None,
                "out_tok_per_j": out_tokens / joules if joules else None,
                "per_gpu": per_gpu, "roles": {k: mean(v) for k, v in roles.items()}, "series": series}

    async def close(self):
        for p in self.processes:
            if p.returncode is None:
                p.terminate()
        for t in self.tasks:
            t.cancel()
        await asyncio.gather(*self.tasks, return_exceptions=True)
        for p in self.processes:
            await p.wait()


def local_names():
    names = {"127.0.0.1", "localhost", "::1", "0.0.0.0", socket.gethostname(), socket.getfqdn()}
    for name in (socket.gethostname(), socket.getfqdn()):
        try:
            names.update(info[4][0] for info in socket.getaddrinfo(name, None))
        except OSError:
            pass
    try:                                   # the address used to reach other machines
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("10.255.255.255", 1))
            names.add(s.getsockname()[0])
    except OSError:
        pass
    return names


def worker_address(url, mine):
    """(host or None for this machine, port) of a worker URL, or None if it is not usable."""
    try:
        parts = urlsplit(url.split("@")[0])
        host, port = parts.hostname, parts.port
    except ValueError:
        return None
    # the host ends up on an ssh command line, so accept nothing but plain names and addresses
    if not host or not port or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9.:-]*", host):
        return None
    return (None if host in mine else host), port


async def find_workers(session, urls, notes):
    mine = local_names()
    listed = await get_json(session, urls["vllm-router"] + "/list_workers") or {}
    state = await get_json(session, urls["pointsman"] + "/router/state") or {}
    theirs = {a for u in listed.get("urls", []) if (a := worker_address(u, mine))}
    ours = {}
    for node in state.get("nodes", []):
        if address := worker_address(node.get("url", ""), mine):
            ours[address] = f"{node.get('role', 'any')}:{address[1]}"
    if theirs and ours and theirs != set(ours):
        notes.append(f"The routers do not use the same workers: vllm-router has ports {sorted(p for _, p in theirs)}, "
                     f"Pointsman {sorted(p for _, p in ours)}. The comparison is not like for like.")
    return {**{a: f"worker:{a[1]}" for a in theirs}, **ours}


# ---------------------------------------------------------------- live view
class View:
    """What the terminal shows. Without rich, or when piped, it prints one line per run."""

    def __init__(self, args, monitor):
        self.args, self.monitor = args, monitor
        self.tui = Live is not None and not args.no_tui and sys.stdout.isatty()
        self.live = None
        self.status, self.name, self.total, self.done, self.failed, self.inflight = "starting", "", 0, 0, 0, 0
        self.tokens = deque()              # times of streamed chunks, for a live rate
        self.history = []                  # finished runs
        self.began = time.monotonic()

    def __enter__(self):
        if self.tui:
            self.live = Live(get_renderable=self.render, refresh_per_second=8, screen=True, console=Console())
            self.live.__enter__()
        return self

    def __exit__(self, *exc):
        if self.live:
            self.live.__exit__(*exc)

    def say(self, text):
        self.status = text
        if not self.tui:
            print(text, flush=True)

    def start(self, name, total, text):
        self.name, self.total, self.done, self.failed, self.inflight = name, total, 0, 0, 0
        self.status = text

    def finished(self, level, repeat, name, row):
        self.history.append((level, repeat, name, row))
        if not self.tui:
            gpu = "" if row["gpu_util"] is None else f"  gpu {row['gpu_util']:3.0f}%"
            print(f"c={level:<4} repeat {repeat}  {name:12} within {row['within']:6.1%}  "
                  f"ttft p95 {show(row['ttft95'], 'ms'):>12}  {row['out_tps']:8.0f} tok/s{gpu}  "
                  f"failed {row['failed']}/{row['requests']}", flush=True)

    def render(self):
        now = time.monotonic()
        while self.tokens and self.tokens[0] < now - 2:
            self.tokens.popleft()
        head = Text()
        head.append(f" {self.status}\n", style="bold")
        if self.total:
            width = 30
            filled = int(width * self.done / self.total)
            head.append(f" {self.name:12} ", style="cyan" if self.name == NAMES[0] else "magenta")
            head.append("█" * filled + "░" * (width - filled))
            head.append(f" {self.done}/{self.total}   in flight {self.inflight}   failed {self.failed}"
                        f"   ~{len(self.tokens) / 2:,.0f} chunks/s")
        head.append(f"\n elapsed {int(now - self.began) // 60}m{int(now - self.began) % 60:02d}s", style="dim")

        gpus = Table(expand=True)
        for column in ("GPU", "worker", "util", "", "last samples", "power", "memory"):
            gpus.add_column(column, no_wrap=True)
        for g in sorted(self.monitor.gpus.values(), key=lambda g: (g.host or "", g.index)):
            util, _, watts, used = g.samples[-1] if g.samples else (None, None, None, None)
            u = util or 0
            colour = "green" if u >= 70 else "yellow" if u >= 30 else "red"
            gpus.add_row(g.label, ", ".join(g.workers) or "-", "-" if util is None else f"{u:.0f}%",
                         Text("█" * int(u / 5) + "·" * (20 - int(u / 5)), style=colour), spark(g.recent),
                         "-" if watts is None else f"{watts:.0f} W",
                         "-" if used is None else f"{used / 1024:.1f}/{(g.mem_total or 0) / 1024:.0f} GB")

        runs = Table(expand=True, title="Finished runs")
        for column in ("conc.", "rep.", "router", "within", "p50 first", "p95 first", "tok/s", "GPU", "tok/J", "failed"):
            runs.add_column(column, justify="left" if column == "router" else "right", no_wrap=True)
        for level, repeat, name, r in self.history[-14:]:
            runs.add_row(str(level), str(repeat), Text(name, style="cyan" if name == NAMES[0] else "magenta"),
                         f"{r['within']:.0%}", show(r["ttft50"], "ms"), show(r["ttft95"], "ms"), f"{r['out_tps']:,.0f}",
                         show(r["gpu_util"], "util"), show(r["tok_per_j"], "num"), f"{r['failed']}/{r['requests']}")
        parts = [Panel(head, title="vllm-router vs Pointsman"), gpus, runs]
        if not self.monitor.gpus:
            parts[1] = Panel("No GPUs are being monitored. " + " ".join(self.monitor.problems))
        return Group(*parts)


# ---------------------------------------------------------------- load
def new_prompt(tokens):
    seed = uuid.uuid4().hex
    r = random.Random(seed)
    body = " ".join(r.choice(WORDS) for _ in range(max(1, int(tokens * 0.9))))
    return f"Note {seed}. {body}\n\nWrite a long, detailed story about these things."


async def request(session, url, args, view=None):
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
                        if view:
                            view.tokens.append(time.monotonic())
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


async def run(session, name, url, concurrency, args, monitor, view, label):
    """One router, one concurrency level, one repeat."""
    count = max(args.min_requests, concurrency * args.requests_per_seq)
    gate = asyncio.Semaphore(concurrency)
    view.start(name, count, label)

    async def one():
        async with gate:
            view.inflight += 1
            result = await request(session, url, args, view)
            view.inflight -= 1
            view.done += 1
            view.failed += "error" in result
            return result

    before, peak, watcher = None, [0], None
    if name == "pointsman":
        before = await get_json(session, url + "/router/state")
        watcher = asyncio.create_task(watch_queue(session, url, peak))
    began, mono = time.perf_counter(), time.monotonic()
    results = await asyncio.gather(*(one() for _ in range(count)))
    wall, mono_end = time.perf_counter() - began, time.monotonic()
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
    out_tokens = sum(r["out"] for r in ok)
    tokens = out_tokens + sum(r["in"] for r in ok)
    row = {"requests": count, "failed": count - len(ok), "errors": errors, "routes": routes,
           "peak_queue": peak[0], "within": good / count, "good_rps": good / wall, "wall": wall,
           "rps": len(ok) / wall, "out_tps": out_tokens / wall, "total_tps": tokens / wall,
           "prompt_tokens": median([r["in"] for r in ok])}
    for key in ("ttft", "tpot", "e2e"):
        for p in (50, 95, 99):
            row[f"{key}{p}"] = pct([r[key] for r in ok], p / 100)
    row.update(monitor.measure(mono, mono_end, tokens, out_tokens))
    return row


# ---------------------------------------------------------------- results
NESTED = ("errors", "routes", "per_gpu", "roles", "series")


def combine(rows):
    """Median of the repeats; failures and routes are added up."""
    out = {k: median([r[k] for r in rows]) for k in rows[0] if k not in NESTED}
    for key in ("requests", "failed"):
        out[key] = sum(r[key] for r in rows)
    out["peak_queue"] = max(r["peak_queue"] for r in rows)
    for key in ("errors", "routes"):
        out[key] = {}
        for r in rows:
            for name, value in r[key].items():
                out[key][name] = out[key].get(name, 0) + value
    out["roles"] = {k: median([r["roles"].get(k) for r in rows]) for r in rows for k in r["roles"]}
    out["per_gpu"] = {g: {f: median([r["per_gpu"].get(g, {}).get(f) for r in rows]) for f in v}
                      for r in rows for g, v in r["per_gpu"].items()}
    out["series"] = [median([r["series"][i] for r in rows]) for i in range(len(rows[0]["series"]))]
    return out


def winner(a_rows, b_rows, key, higher_is_better):
    """Name of the router that is ahead in every repeat by more than the margin, else None."""
    a, b = [r[key] for r in a_rows], [r[key] for r in b_rows]
    if len(a) < 2 or any(v is None for v in a + b):
        return None
    if not higher_is_better:
        a, b = [-v for v in a], [-v for v in b]
    for name, mine, other in ((NAMES[0], a, b), (NAMES[1], b, a)):
        if min(mine) > max(other) and min(mine) - max(other) > MARGIN * abs(max(other)):
            return name
    return None


QUESTIONS = (  # title, what decides it, ((label, key, higher is better), ...)
    ("Which is faster?", "speed", (("first token, p50", "ttft50", False), ("first token, p95", "ttft95", False),
                                   ("whole answer, p50", "e2e50", False), ("output tokens/s", "out_tps", True))),
    ("Which is more efficient?", "efficiency", (("tokens per joule", "tok_per_j", True),
                                                ("output tokens per joule", "out_tok_per_j", True))),
    ("Which copes better with load?", "load", (("requests within targets/s", "good_rps", True),
                                               ("failed requests", "failed", False))),
)

METRICS = (  # label, key, how to print
    ("Requests within targets", "within", "pct"),
    ("Requests within targets per second", "good_rps", "num"),
    ("Failed requests", "failed", "int"),
    ("Output tokens per second", "out_tps", "num"),
    ("Total tokens per second", "total_tps", "num"),
    ("Requests per second", "rps", "num"),
    ("Time to first token, p50", "ttft50", "ms"),
    ("Time to first token, p95", "ttft95", "ms"),
    ("Time to first token, p99", "ttft99", "ms"),
    ("Time per output token, p50", "tpot50", "ms"),
    ("Time per output token, p95", "tpot95", "ms"),
    ("Time per output token, p99", "tpot99", "ms"),
    ("End-to-end, p50", "e2e50", "ms"),
    ("End-to-end, p95", "e2e95", "ms"),
    ("GPU utilisation, average", "gpu_util", "util"),
    ("Time the GPUs were doing anything", "gpu_busy", "util"),
    ("GPU power, all cards", "gpu_watts", "watts"),
    ("Energy used", "energy_j", "kj"),
    ("Tokens per joule", "tok_per_j", "num"),
    ("Output tokens per joule", "out_tok_per_j", "num"),
)


def show(value, kind):
    if value is None:
        return "-"
    if kind == "pct":
        return f"{value:.1%}"
    if kind == "util":
        return f"{value:.0f}%"
    if kind == "int":
        return str(int(value))
    if kind == "ms":
        return f"{value * 1000:,.1f} ms"
    if kind == "watts":
        return f"{value:,.0f} W"
    if kind == "kj":
        return f"{value / 1000:,.1f} kJ"
    return f"{value:,.2f}" if value < 100 else f"{value:,.0f}"


def change(a, b):
    """How Pointsman differs from vllm-router."""
    if a is None or b is None or not a:
        return "-"
    return f"{(b - a) / a:+.0%}"


def scoreboard(results):
    """For each question and level: which router won more of its measures."""
    lines = ["## Verdict", "", "| Question | " + " | ".join(f"{level} concurrent" for level in results) + " | Overall |",
             "|---|" + "---|" * (len(results) + 1)]
    details = []
    for title, _, measures in QUESTIONS:
        cells, total = [], {name: 0 for name in NAMES}
        for level, runs in results.items():
            a, b = runs[NAMES[0]], runs[NAMES[1]]
            wins = [(label, key, w) for label, key, higher in measures if (w := winner(a, b, key, higher))]
            score = {name: sum(w == name for _, _, w in wins) for name in NAMES}
            known = any(a[0][key] is not None and b[0][key] is not None for _, key, _ in measures)
            if len(a) < 2 or not known:
                cells.append("not judged")
            elif score[NAMES[0]] == score[NAMES[1]]:
                cells.append("mixed" if wins else "tie")
            else:
                best = max(score, key=score.get)
                cells.append(f"**{best}**")
                total[best] += 1
            for label, key, w in wins:
                details.append(f"- {level} concurrent: **{w}** ahead on {label} "
                               f"({show(combine(a)[key], kind_of(key))} vs {show(combine(b)[key], kind_of(key))}, "
                               f"vllm-router first).")
        if total[NAMES[0]] != total[NAMES[1]]:
            best = max(total, key=total.get)
            overall = f"**{best}** ({total[best]} of {len(results)} levels)"
        else:
            overall = "not judged" if all(c == "not judged" for c in cells) else "no clear winner"
        lines.append(f"| {title} | " + " | ".join(cells) + f" | {overall} |")
    lines += ["", f"A measure is won only if one router is ahead in every repeat by more than {MARGIN:.0%}. "
                  "Efficiency is judged by tokens per joule, not by utilisation: a busier GPU is only better "
                  "if it gets more done.", ""]
    if details:
        lines += ["What the verdicts rest on:", ""] + details + [""]
    return lines


def kind_of(key):
    return next((kind for _, k, kind in METRICS if k == key), "num")


def gpu_section(a, b):
    if not a["per_gpu"] and not b["per_gpu"]:
        return []
    lines = ["**GPU utilisation over the run** (start to end, median of repeats)", "", "```",
             f"vllm-router  {spark(a['series'])}  avg {show(a['gpu_util'], 'util')}",
             f"pointsman    {spark(b['series'])}  avg {show(b['gpu_util'], 'util')}", "```", "",
             "| GPU | Worker | Util: vllm-router | Pointsman | Power: vllm-router | Pointsman |", "|---|---|---|---|---|---|"]
    for label, workers in gpu_workers.items():
        x, y = a["per_gpu"].get(label, {}), b["per_gpu"].get(label, {})
        if x or y:
            lines.append(f"| {label} | {workers} | {show(x.get('util'), 'util')} | {show(y.get('util'), 'util')} "
                         f"| {show(x.get('power'), 'watts')} | {show(y.get('power'), 'watts')} |")
    return lines + [""]


gpu_workers = {}          # label -> worker names, filled once the GPUs are known


def report(args, results, monitor, notes):
    lines = [
        "# vllm-router vs Pointsman", "",
        f"{time.strftime('%Y-%m-%d %H:%M')} · model `{args.model}` · {args.prompt_tokens} prompt tokens (approx.) · "
        f"{args.output_tokens} output tokens · {args.repeats} repeat(s) · "
        f"targets: first token {args.ttft} s, per token {args.tpot} s", "",
    ]
    for note in dict.fromkeys(notes + monitor.problems):
        lines.append(f"> ⚠️ {note}")
        lines.append("")
    lines += scoreboard(results)
    cluster = monitor.cluster()
    if cluster:
        lines += ["## Cluster", "", "| GPU | Model | Worker |", "|---|---|---|"]
        lines += [f"| {g.label} | {g.name} | {', '.join(g.workers) or 'not identified'} |"
                  for g in sorted(cluster, key=lambda g: (g.host or "", g.index))]
        lines.append("")
    lines += ["## Summary", "",
              "| Concurrent | Router | Within targets/s | p50 first token | p95 first token | Output tok/s | GPU util "
              "| Tokens per joule | Failed |", "|---|---|---|---|---|---|---|---|---|"]
    for level, runs in results.items():
        for name in NAMES:
            r = combine(runs[name])
            lines.append(f"| {level} | {name} | {show(r['good_rps'], 'num')} | {show(r['ttft50'], 'ms')} "
                         f"| {show(r['ttft95'], 'ms')} | {show(r['out_tps'], 'num')} | {show(r['gpu_util'], 'util')} "
                         f"| {show(r['tok_per_j'], 'num')} | {r['failed']}/{r['requests']} |")
    lines.append("")
    for level, runs in results.items():
        a, b = combine(runs[NAMES[0]]), combine(runs[NAMES[1]])
        lines += [f"## {level} concurrent", "",
                  "| Metric | vllm-router | Pointsman | Pointsman vs vllm-router |", "|---|---|---|---|"]
        for label, key, kind in METRICS:
            lines.append(f"| {label} | {show(a.get(key), kind)} | {show(b.get(key), kind)} "
                         f"| {change(a.get(key), b.get(key))} |")
        lines.append("")
        lines += gpu_section(a, b)
        routes = ", ".join(f"{k} {v}" for k, v in sorted(b["routes"].items())) or "not reported"
        lines.append(f"Pointsman routes: {routes}. Longest queue seen: {b['peak_queue']}.")
        for name, row in zip(NAMES, (a, b)):
            if row["errors"]:
                lines.append(f"{name} errors: " + ", ".join(f"{k} × {v}" for k, v in row["errors"].items()) + ".")
        lines.append("")
    routes = [combine(r[NAMES[1]]) for r in results.values()]
    if routes and all(set(r["routes"]) <= {"split"} and not r["peak_queue"] for r in routes):
        lines += ["## Note", "",
                  "Pointsman never queued a request or ran one on a single node, so these levels did not exercise "
                  "what makes it different. Try higher concurrency or longer outputs.", ""]
    lines += ["## How to read the GPU figures", "",
              "- Utilisation is nvidia-smi's: the share of time any kernel was running. It does not show how much "
              "of the chip was in use, so 100% can still have room to spare.",
              "- Energy is the sampled power of the worker GPUs over the run.", ""]
    with open(args.out, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def write_samples(path, monitor, started):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["seconds", "gpu", "workers", "util_pct", "memory_bus_pct", "watts", "memory_mib"])
        for g in monitor.gpus.values():
            workers = " ".join(g.workers)
            for when, sample in zip(g.times, g.samples):
                w.writerow([f"{when - started:.2f}", g.label, workers, *sample])


# ---------------------------------------------------------------- main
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


def gpu_map(text):
    """'18001=0,1;18002=2,3' -> {18001: {0, 1}, 18002: {2, 3}}"""
    try:
        return {int(port): {int(i) for i in ids.split(",")}
                for port, ids in (part.split("=") for part in text.split(";") if part)}
    except ValueError:
        raise argparse.ArgumentTypeError("write it as 18001=0,1;18002=2,3") from None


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
    ap.add_argument("--gpu-interval", type=int, default=100, help="milliseconds between GPU samples")
    ap.add_argument("--gpu-hosts", default="", help="extra ssh hosts with GPUs, comma separated")
    ap.add_argument("--gpu-map", type=gpu_map, default={}, help="only if detection fails: 18001=0,1;18002=2,3")
    ap.add_argument("--no-tui", action="store_true")
    ap.add_argument("--out", default="results.md")
    args = ap.parse_args()
    if args.vllm_router_port == args.pointsman_router_port:
        ap.error("the two ports must differ")
    if min(args.repeats, args.requests_per_seq, args.min_requests, args.prompt_tokens, args.output_tokens,
           args.gpu_interval) < 1:
        ap.error("counts must be 1 or more")
    args.gpu_hosts = [h.strip() for h in args.gpu_hosts.split(",") if h.strip()]
    if any(h.startswith("-") for h in args.gpu_hosts):
        ap.error("a host name cannot start with a dash")
    return args


async def benchmark(session, urls, args, monitor, view, results, notes):
    for level in args.concurrent_seqs:
        runs = {name: [] for name in NAMES}
        for repeat in range(args.repeats):
            order = NAMES if (repeat + len(results)) % 2 == 0 else NAMES[::-1]
            for name in order:
                view.start(name, 0, f"quiet before {name}")
                await asyncio.sleep(args.pause)
                idle = monitor.busy_now()
                if idle is not None and idle > 10:
                    notes.append(f"The GPUs were {idle:.0f}% busy before a run at {level} concurrent. "
                                 "Something else is using the cluster, so treat those figures with care.")
                label = f"{level} concurrent, repeat {repeat + 1} of {args.repeats}"
                row = await run(session, name, urls[name], level, args, monitor, view, label)
                runs[name].append(row)
                view.finished(level, repeat + 1, name, row)
        results[level] = runs
        report(args, results, monitor, notes)          # after every level, so a stop loses nothing
        if all(sum(r["failed"] for r in rows) > 0.5 * sum(r["requests"] for r in rows) for rows in runs.values()):
            notes.append(f"Stopped after {level} concurrent: more than half of all requests failed on both routers.")
            report(args, results, monitor, notes)
            return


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
        notes, results = [], {}
        monitor = GpuMonitor(args.gpu_interval)
        started = time.monotonic()
        samples = os.path.splitext(args.out)[0] + "_gpu.csv"
        try:
            workers = await find_workers(session, urls, notes)
            hosts = {host for host, _ in workers} | set(args.gpu_hosts) or {None}
            for host in sorted(hosts, key=lambda h: h or ""):
                await monitor.add_host(host)
            await monitor.assign(workers, args.gpu_map)
            gpu_workers.update({g.label: ", ".join(g.workers) or "-" for g in monitor.cluster()})
            if not monitor.gpus:
                notes.append("No GPU could be monitored, so there are no utilisation or efficiency figures.")
            elif not any(g.workers for g in monitor.gpus.values()):
                notes.append("Could not tell which GPUs run the workers, so every GPU is counted. "
                             "Use --gpu-map to say which.")
            elif missing := set(workers.values()) - {w for g in monitor.gpus.values() for w in g.workers}:
                notes.append(f"No GPU was matched to {', '.join(sorted(missing))}; its GPUs are not counted.")
            with View(args, monitor) as view:
                if not view.tui:
                    print(f"monitoring {len(monitor.cluster())} GPU(s)", flush=True)
                    for note in notes + monitor.problems:
                        print("warning:", note, flush=True)
                await benchmark(session, urls, args, monitor, view, results, notes)
        finally:
            await monitor.close()
            if monitor.gpus:
                write_samples(samples, monitor, started)
    if results:
        print("\n".join(scoreboard(results)[2:2 + 2 + len(QUESTIONS)]))
    print(f"Written to {args.out}" + (f" and {samples}" if monitor.gpus else ""))


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        sys.exit("stopped; results.md holds the finished levels")
