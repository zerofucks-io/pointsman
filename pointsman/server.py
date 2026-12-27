"""The HTTP front end: OpenAI-compatible routes, forwarded to vLLM."""
import asyncio
import json
import logging
import time
import uuid
from collections import Counter

import aiohttp
from aiohttp import web

from . import monitor
from .nodes import Node
from .planner import Planner, Request
from .predict import CHARS_PER_TOKEN, Lengths, blocks
from .scheduler import QueueFull, Scheduler

log = logging.getLogger("pointsman")
ROUTER = web.AppKey("router", object)
PATHS = ("/v1/completions", "/v1/chat/completions")
RETRY_STATUS = {408, 429, 500, 502, 503, 504}
ATTEMPTS = 3


class Upstream(Exception):
    """A node failed before anything reached the client, so another may try."""

    def __init__(self, node, status, message):
        super().__init__(message)
        self.node, self.status, self.message = node, status, message


def error(status, message):
    kind = "rate_limit_error" if status == 429 else "invalid_request_error" if status < 500 else "server_error"
    headers = {"Retry-After": "1"} if status == 429 else None
    return web.json_response({"error": {"message": message, "type": kind, "code": status}},
                             status=status, headers=headers)


def describe(body, path, rid, now):
    """Turn a request body into what the planner needs. Raises ValueError."""
    if path == "/v1/chat/completions":
        messages = body.get("messages")
        if not isinstance(messages, list) or not messages:
            raise ValueError("messages must be a non-empty list")
        text = json.dumps(messages, ensure_ascii=False, separators=(",", ":"))
        tokens = len(text) // CHARS_PER_TOKEN
    else:
        prompt = body.get("prompt")
        if isinstance(prompt, str) and prompt:
            text, tokens = prompt, len(prompt) // CHARS_PER_TOKEN
        elif isinstance(prompt, list) and prompt:
            text = json.dumps(prompt, separators=(",", ":"))
            ids = all(type(t) is int for t in prompt)
            tokens = len(prompt) if ids else len(text) // CHARS_PER_TOKEN
        else:
            raise ValueError("prompt must be a non-empty string or list")
    limit = body.get("max_completion_tokens") or body.get("max_tokens") or 4096
    if type(limit) is not int or limit < 1:
        raise ValueError("max_tokens must be a positive integer")
    # only single-answer requests can be handed from P to D
    single = body.get("n", 1) in (1, None) and body.get("best_of", 1) in (1, None)
    single = single and not body.get("echo") and not body.get("use_beam_search")
    prompt = body.get("prompt")
    if path == "/v1/completions" and isinstance(prompt, list):      # a batch of prompts stays whole
        single = single and all(type(t) is int for t in prompt)
    return Request(rid, now, max(1, tokens), limit, blocks(text), single)


def for_prefill(body, transfer_id):
    out = dict(body)
    out.update(max_tokens=1, min_tokens=1, stream=False,
               kv_transfer_params={"do_remote_decode": True, "do_remote_prefill": False,
                                   "remote_engine_id": None, "remote_block_ids": None,
                                   "remote_host": None, "remote_port": None, "transfer_id": transfer_id})
    if "max_completion_tokens" in out:
        out["max_completion_tokens"] = 1
    out.pop("stream_options", None)
    return out


class Router:
    def __init__(self, cfg):
        self.cfg = cfg
        self.clock = time.monotonic
        self.nodes = [Node(s, cfg) for s in cfg.nodes]
        self.lengths = Lengths()
        self.planner = Planner(cfg, self.lengths)
        self.scheduler = Scheduler(cfg, self.planner, self.nodes, self.clock)
        self.counts = Counter()
        self.session = None

    # ---- lifecycle
    async def run(self, app):
        timeout = aiohttp.ClientTimeout(total=None, sock_connect=5)
        connector = aiohttp.TCPConnector(limit=0)
        self.session = aiohttp.ClientSession(timeout=timeout, connector=connector)
        tasks = [asyncio.create_task(monitor.run(self.nodes, self.session, self.cfg, self.clock,
                                                 self.scheduler.pump)),
                 asyncio.create_task(self.tick())]
        yield
        for t in tasks:
            t.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        await self.session.close()

    async def tick(self):
        """Waiting requests are reconsidered even when nothing finishes."""
        while True:
            await asyncio.sleep(0.01)
            if self.scheduler.depth():
                try:
                    self.scheduler.pump()
                except Exception:
                    log.exception("scheduler pass failed")

    # ---- one request
    async def handle(self, request):
        try:
            body = await request.json()
            if not isinstance(body, dict):
                raise ValueError("the body must be a JSON object")
            if "kv_transfer_params" in body:
                raise ValueError("kv_transfer_params is set by the router")
            rid = request.headers.get("X-Request-Id") or uuid.uuid4().hex
            # the ledger key must be unique even if a client repeats its request id
            req = describe(body, request.path, f"{rid}-{uuid.uuid4().hex[:8]}", self.clock())
        except (ValueError, UnicodeError, RecursionError) as e:
            return error(400, str(e))
        headers = {"X-Request-Id": rid}
        if "Authorization" in request.headers:
            headers["Authorization"] = request.headers["Authorization"]
        failed = set()
        for attempt in range(ATTEMPTS):
            try:
                choice, ticket = await self.scheduler.route(req, frozenset(failed))
            except QueueFull:
                return error(429, "the router queue is full")
            except asyncio.TimeoutError:
                return error(429, "no node became free in time")
            except LookupError as e:
                return error(503 if not failed else 502, str(e) if not failed else "every node tried failed")
            try:
                if choice.action == "split":
                    return await self.split(request, body, req, choice, ticket, headers)
                return await self.forward(request, body, req, choice.node, ticket, headers, "whole")
            except Upstream as e:
                if e.status != 429:           # busy is not broken
                    e.node.failed(self.clock())
                failed.add(e.node.url)
                self.counts["retried"] += 1
                log.warning("attempt %d on %s failed: %s", attempt + 1, e.node.url, e.message)
                last = e
            finally:
                ticket.close()
                self.scheduler.pump()
        return error(last.status, last.message)

    async def split(self, request, body, req, choice, ticket, headers):
        p = choice.node
        transfer_id = f"xfer-{uuid.uuid4().hex}"
        try:
            async with self.session.post(p.url + request.path, json=for_prefill(body, transfer_id),
                                         headers=headers) as r:
                raw = await r.read()
                if r.status != 200:
                    if r.status in RETRY_STATUS:
                        raise Upstream(p, r.status, f"prefill returned {r.status}")
                    return web.Response(body=raw, status=r.status, content_type=r.content_type)
            params = json.loads(raw).get("kv_transfer_params")
        except (aiohttp.ClientError, asyncio.TimeoutError) as e:
            raise Upstream(p, 502, f"prefill failed: {type(e).__name__}") from None
        except (ValueError, AttributeError):
            raise Upstream(p, 502, "prefill returned an unreadable reply") from None
        if not isinstance(params, dict):
            raise Upstream(p, 502, "prefill returned no kv_transfer_params; is the NIXL connector on?")
        ticket.token(self.clock())
        ticket.close()
        usable = self.scheduler.usable()
        target = self.planner.pick_decode(req, p, usable, self.clock())
        if target is None:
            return error(503, "no decode node is available")
        d = target.node
        t2 = d.begin(req.id, req.tokens, 1, req.max_tokens, self.clock(), "stream")
        try:
            if target.action == "whole":          # keep it on P: its prefix cache has the prompt
                return await self.forward(request, body, req, d, t2, headers, "prefill-kept")
            out = dict(body, kv_transfer_params={**params, "transfer_id": transfer_id})
            return await self.forward(request, out, req, d, t2, headers, "split")
        finally:
            t2.close()

    async def forward(self, request, body, req, node, ticket, headers, route):
        """Send to one node and relay the answer. Retryable only until the first byte is sent."""
        stream = bool(body.get("stream"))
        if not stream:
            ticket.kind = "block"
        response = None
        try:
            async with self.session.post(node.url + request.path, json=body, headers=headers) as r:
                if r.status in RETRY_STATUS:
                    raise Upstream(node, r.status, f"node returned {r.status}")
                if r.status != 200 or not stream:
                    raw = await r.read()
                    if r.status == 200:
                        self.done(node, req, route, usage_tokens(raw))
                    return web.Response(body=raw, status=r.status, content_type=r.content_type)
                tokens, tail = 0, b""
                async for chunk in r.content.iter_any():
                    if response is None:
                        response = web.StreamResponse(headers={"Content-Type": r.headers.get(
                            "Content-Type", "text/event-stream"), "X-Pointsman-Route": route})
                        await response.prepare(request)
                    *lines, tail = (tail + chunk).split(b"\n")
                    new = sum(x.startswith(b"data:") and x[5:].strip() != b"[DONE]"
                              and b'"choices":[]' not in x for x in lines)
                    if new:
                        ticket.token(self.clock(), new)
                        tokens += new
                    await response.write(chunk)
                if response is None:
                    raise Upstream(node, 502, "node closed the stream without output")
                await response.write_eof()
                self.done(node, req, route, tokens)
                return response
        except (aiohttp.ClientError, asyncio.TimeoutError, ConnectionError) as e:
            if response is None:
                raise Upstream(node, 502, f"node failed: {type(e).__name__}") from None
            # the client already has part of the answer: cut the connection so it cannot look complete
            if request.transport is not None and not request.transport.is_closing():
                node.failed(self.clock())
                request.transport.close()
            self.counts["broken"] += 1
            return response

    def done(self, node, req, route, tokens):
        node.succeeded()
        if tokens:
            self.lengths.add(tokens)
        self.counts[f"route:{route}"] += 1

    # ---- read-outs
    async def health(self, _):
        ok = bool(self.scheduler.usable())
        return web.json_response({"healthy": ok}, status=200 if ok else 503)

    async def models(self, _):
        for n in self.scheduler.usable():
            try:
                async with self.session.get(n.url + "/v1/models") as r:
                    return web.Response(body=await r.read(), status=r.status, content_type=r.content_type)
            except (aiohttp.ClientError, asyncio.TimeoutError):
                continue
        return error(503, "no healthy node")

    async def state(self, _):
        now = self.clock()
        return web.json_response({
            "queued": len(self.scheduler.queue), "late": len(self.scheduler.late), "counts": dict(self.counts),
            "nodes": [{"url": n.url, "role": n.role, "healthy": n.usable(now), "inflight": len(n.tickets),
                       "pending_tokens": n.pending, "kv": round(n.kv(now, 5 * self.cfg.scrape_interval), 3),
                       "step_ms": round(1000 * n.speed.step(len(n.tickets)), 2),
                       "prompt_us_per_token": round(1e6 * n.speed.prompt, 1)} for n in self.nodes]})

    async def metrics(self, _):
        now = self.clock()
        lines = [f"pointsman_queue_depth {self.scheduler.depth()}"]
        for i, n in enumerate(self.nodes):
            label = f'{{node="{i}",role="{n.role}"}}'
            lines += [f"pointsman_node_healthy{label} {int(n.usable(now))}",
                      f"pointsman_node_inflight{label} {len(n.tickets)}"]
        for key, v in sorted(self.counts.items()):
            name, _, route = key.partition(":")
            lines.append(f'pointsman_requests_total{{route="{route}"}} {v}' if route
                         else f"pointsman_{name}_total {v}")
        return web.Response(text="\n".join(lines) + "\n")


def usage_tokens(raw):
    try:
        return int(json.loads(raw)["usage"]["completion_tokens"])
    except (ValueError, KeyError, TypeError, RecursionError):
        return 0


def make_app(cfg):
    router = Router(cfg)
    app = web.Application(client_max_size=64 * 1024 * 1024)
    app[ROUTER] = router
    app.cleanup_ctx.append(router.run)
    for path in PATHS:
        app.router.add_post(path, router.handle)
    app.router.add_get("/health", router.health)
    app.router.add_get("/v1/models", router.models)
    app.router.add_get("/metrics", router.metrics)
    app.router.add_get("/router/state", router.state)
    return app
