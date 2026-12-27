"""Poll each node's /health and /metrics."""
import asyncio
import logging

import aiohttp

log = logging.getLogger("pointsman")


def parse_metrics(text):
    """Return (KV usage 0..1, waiting requests). Engines of one server are combined."""
    kv, waiting = 0.0, 0
    for line in text.splitlines():
        if not line.startswith("vllm:"):
            continue
        name = line.split("{", 1)[0].split(" ", 1)[0]
        if name not in ("vllm:kv_cache_usage_perc", "vllm:num_requests_waiting"):
            continue
        try:
            value = float(line.rsplit("}", 1)[-1].split()[-1])
            if name == "vllm:kv_cache_usage_perc":
                kv = max(kv, value)
            else:
                waiting += int(value)
        except (ValueError, OverflowError, IndexError):
            continue
    return kv, waiting


async def poll(node, session, headers, clock):
    timeout = aiohttp.ClientTimeout(total=2)
    try:
        async with session.get(node.url + "/health", headers=headers, timeout=timeout) as r:
            healthy = r.status == 200
        if healthy:
            async with session.get(node.url + "/metrics", headers=headers, timeout=timeout) as r:
                if r.status == 200:
                    node.kv_used, node.waiting = parse_metrics(await r.text())
                    node.scraped = clock()
    except (aiohttp.ClientError, asyncio.TimeoutError, UnicodeError):
        healthy = False
    if healthy != node.healthy:
        log.warning("node %s is %s", node.url, "up" if healthy else "down")
        node.prefix.clear()
    node.healthy = healthy
    if not healthy:
        node.waiting = 0


async def run(nodes, session, cfg, clock, after):
    headers = {"Authorization": f"Bearer {cfg.api_key}"} if cfg.api_key else {}
    while True:
        await asyncio.gather(*(poll(n, session, headers, clock) for n in nodes))
        after()
        await asyncio.sleep(cfg.scrape_interval)
