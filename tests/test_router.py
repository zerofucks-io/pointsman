"""The router against fake vLLM servers, over real sockets."""
import asyncio
import json
from contextlib import asynccontextmanager

import aiohttp
import pytest
from aiohttp import web

from pointsman.config import Config, NodeSpec
from pointsman.monitor import parse_metrics
from pointsman.predict import BLOCK_CHARS, Lengths, PrefixIndex, blocks
from pointsman.server import ROUTER, make_app

from .fake_vllm import FakeVLLM

PROMPT = "a shared system prompt. " * 200


@asynccontextmanager
async def cluster(roles, **settings):
    fakes = [await FakeVLLM(f"{r}{i}").start() for i, r in enumerate(roles)]
    cfg = Config(nodes=[NodeSpec(f.url, r) for f, r in zip(fakes, roles)],
                 scrape_interval=0.05, **settings).validate()
    app = make_app(cfg)
    runner = web.AppRunner(app, handler_cancellation=True, shutdown_timeout=0.1)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    url = f"http://127.0.0.1:{site._server.sockets[0].getsockname()[1]}"
    try:
        async with aiohttp.ClientSession() as session:
            yield session, url, fakes, app[ROUTER]
    finally:
        await runner.cleanup()
        for f in fakes:
            await f.stop()


async def ask(session, url, stream=True, path="/v1/completions", **body):
    body = {"model": "m", "prompt": PROMPT, "max_tokens": 5, "stream": stream, **body}
    async with session.post(url + path, json=body) as r:
        return r.status, await r.text(), r.headers


async def settled(router):
    """Nothing may stay reserved once all requests are over."""
    for _ in range(100):
        if not any(n.tickets for n in router.nodes) and not router.scheduler.depth():
            break
        await asyncio.sleep(0.01)
    assert not router.scheduler.depth()
    for n in router.nodes:
        assert (n.tickets, n.pending, n.streams) == ({}, 0, 0), n.url


def run(coro):
    return asyncio.run(asyncio.wait_for(coro, 20))


@pytest.mark.parametrize("stream", [True, False])
def test_whole_request(stream):
    async def go():
        async with cluster(["any", "any"]) as (s, url, fakes, router):
            status, text, _ = await ask(s, url, stream)
            assert status == 200
            assert text.count('"text"') == (5 if stream else 1)
            status, _, _ = await ask(s, url, stream, "/v1/chat/completions",
                                     messages=[{"role": "user", "content": "hi"}])
            assert status == 200
            await settled(router)
    run(go())


def test_split_hands_kv_from_prefill_to_decode():
    async def go():
        async with cluster(["prefill", "decode"], whole_on_pd=False) as (s, url, (p, d), router):
            status, text, headers = await ask(s, url, max_tokens=7)
            assert status == 200 and headers["X-Pointsman-Route"] == "split"
            assert text.count('"text"') == 7 and '"decode1"' in text
            (_, to_p, hp), (_, to_d, hd) = p.requests[0], d.requests[0]
            assert to_p["max_tokens"] == to_p["min_tokens"] == 1 and to_p["stream"] is False
            assert to_p["kv_transfer_params"]["do_remote_decode"] is True
            assert to_d["max_tokens"] == 7 and to_d["stream"] is True
            assert to_d["kv_transfer_params"]["remote_engine_id"] == "prefill0"
            assert to_d["kv_transfer_params"]["transfer_id"] == to_p["kv_transfer_params"]["transfer_id"]
            assert hp["X-Request-Id"] == hd["X-Request-Id"]
            await settled(router)
    run(go())


def test_batch_prompts_are_not_split():
    async def go():
        async with cluster(["prefill", "decode"]) as (s, url, (p, d), router):
            assert (await ask(s, url, False, prompt=["one", "two"]))[0] == 200
            sent = p.requests + d.requests
            assert len(sent) == 1 and "kv_transfer_params" not in sent[0][1]
    run(go())


@pytest.mark.parametrize("fault", [500, 503, 429])
def test_retries_on_another_node(fault):
    async def go():
        async with cluster(["any", "any"]) as (s, url, fakes, router):
            fakes[0].fail_status = fault
            for i in range(8):
                assert (await ask(s, url, prompt=f"{i} {PROMPT}"))[0] == 200
            await settled(router)
    run(go())


def test_client_errors_are_passed_through_not_retried():
    async def go():
        async with cluster(["any", "any"]) as (s, url, fakes, router):
            for f in fakes:
                f.fail_status = 400
            status, text, _ = await ask(s, url)
            assert status == 400 and "scripted" in text
            assert sum(len(f.requests) for f in fakes) == 1
            await settled(router)
    run(go())


def test_all_nodes_failing_gives_their_status():
    async def go():
        async with cluster(["any", "any"]) as (s, url, fakes, router):
            for f in fakes:
                f.fail_status = 500
            assert (await ask(s, url))[0] in (500, 502)
            await settled(router)
    run(go())


def test_broken_stream_does_not_look_complete():
    async def go():
        async with cluster(["any"]) as (s, url, (f,), router):
            f.drop_after = 2
            with pytest.raises(aiohttp.ClientPayloadError):
                await ask(s, url)
            await settled(router)
    run(go())


def test_disconnect_cancels_upstream():
    async def go():
        async with cluster(["any"]) as (s, url, (f,), router):
            f.step = 0.05
            r = await s.post(url + "/v1/completions", json={"prompt": "hi", "max_tokens": 500, "stream": True})
            await r.content.readany()
            r.close()
            for _ in range(200):
                if f.cancelled:
                    break
                await asyncio.sleep(0.01)
            assert f.cancelled == 1 and f.active == 0
            await settled(router)
    run(go())


def test_burst_is_spread_and_fully_served():
    async def go():
        async with cluster(["any", "any", "any"], max_seqs=8) as (s, url, fakes, router):
            results = await asyncio.gather(*(ask(s, url, prompt=f"{i} " * 50, max_tokens=20) for i in range(120)))
            assert [r[0] for r in results] == [200] * 120
            assert all(len(f.requests) > 10 for f in fakes)
            await settled(router)
    run(go())


def test_prompts_are_prefilled_together_under_load():
    """vLLM batches prompts, so a slow-looking prefill must not make the router send them one by one."""
    async def go():
        async with cluster(["prefill", "decode"], whole_on_pd=False) as (s, url, (p, d), router):
            p.per_token = 1e-4                     # each prompt takes about 0.15 s, in parallel
            began = asyncio.get_running_loop().time()
            results = await asyncio.gather(*(ask(s, url, prompt=f"{i} " + "word " * 1200) for i in range(48)))
            assert [r[0] for r in results] == [200] * 48
            assert asyncio.get_running_loop().time() - began < 2       # one by one would take 7 s
            await settled(router)
    run(go())


def test_queue_limit_and_timeout():
    async def go():
        async with cluster(["any"], max_seqs=1, queue_limit=2, queue_timeout=0.3) as (s, url, (f,), router):
            f.step = 0.2
            results = await asyncio.gather(*(ask(s, url) for _ in range(6)))
            statuses = sorted(r[0] for r in results)
            assert statuses.count(429) >= 3 and 200 in statuses
            await settled(router)
    run(go())


def test_unhealthy_node_is_avoided_and_returns():
    async def go():
        async with cluster(["any", "any"]) as (s, url, (a, b), router):
            a.healthy = False
            await asyncio.sleep(0.2)
            for i in range(6):
                assert (await ask(s, url, prompt=str(i)))[0] == 200
            assert not a.requests
            b.healthy = False
            await asyncio.sleep(0.2)
            assert (await ask(s, url))[0] == 503
            async with s.get(url + "/health") as r:
                assert r.status == 503
            a.healthy = True
            await asyncio.sleep(0.2)
            assert (await ask(s, url))[0] == 200
    run(go())


@pytest.mark.parametrize("body", ["not json", "[]", "{}", '{"prompt": ""}', '{"prompt": "a", "max_tokens": -1}',
                                  '{"prompt": "a", "kv_transfer_params": {}}'])
def test_bad_requests(body):
    async def go():
        async with cluster(["any"]) as (s, url, (f,), router):
            async with s.post(url + "/v1/completions", data=body) as r:
                assert r.status == 400 and json.loads(await r.text())["error"]["message"]
            assert not f.requests
    run(go())


def test_readouts():
    async def go():
        async with cluster(["any"]) as (s, url, (f,), router):
            f.kv = 0.5
            await ask(s, url)
            await asyncio.sleep(0.15)
            async with s.get(url + "/router/state") as r:
                state = await r.json()
            assert state["nodes"][0]["kv"] == 0.5 and state["counts"]["route:whole"] == 1
            async with s.get(url + "/metrics") as r:
                assert 'pointsman_requests_total{route="whole"} 1' in await r.text()
            async with s.get(url + "/v1/models") as r:
                assert (await r.json())["data"][0]["id"] == "fake"
    run(go())


def test_parse_metrics():
    text = ('# HELP x\nvllm:kv_cache_usage_perc{engine="0"} 0.25\nvllm:kv_cache_usage_perc{engine="1"} 0.75\n'
            'vllm:num_requests_waiting{engine="0"} 3.0\nvllm:num_requests_waiting{engine="1"} NaN\n'
            'vllm:num_requests_waiting_by_reason{reason="capacity"} 9\n')
    assert parse_metrics(text) == (0.75, 3)


def test_prefix_index_and_lengths():
    text = "".join(str(i) for i in range(2000))
    index = PrefixIndex(10_000)
    index.add(blocks(text))
    assert index.match(blocks(text[:BLOCK_CHARS * 3] + "different" * 100)) == 3 * BLOCK_CHARS // 4
    assert index.match(blocks("z" + text)) == 0
    lengths = Lengths()
    for _ in range(100):
        lengths.add(200)
    assert lengths.remaining(50) == 150 and lengths.surely(50) == 150
