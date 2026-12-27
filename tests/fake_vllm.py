"""A stand-in for a vLLM server: the routes the router uses, with scripted timing and faults."""
import asyncio
import json

from aiohttp import web


class FakeVLLM:
    def __init__(self, name, step=0.001, prefill_per_token=2e-6):
        self.name, self.step, self.per_token = name, step, prefill_per_token
        self.requests = []            # (path, body, headers)
        self.fail_status = None       # answer every completion with this status
        self.drop_after = None        # cut the stream after this many tokens
        self.healthy = True
        self.cancelled = 0
        self.kv = 0.0
        self.active = 0

    async def start(self):
        app = web.Application(client_max_size=64 * 1024 * 1024)
        app.router.add_post("/v1/completions", self.complete)
        app.router.add_post("/v1/chat/completions", self.complete)
        app.router.add_get("/health", self.health)
        app.router.add_get("/metrics", self.metrics)
        app.router.add_get("/v1/models", self.models)
        self.runner = web.AppRunner(app, handler_cancellation=True, shutdown_timeout=0.1)
        await self.runner.setup()
        site = web.TCPSite(self.runner, "127.0.0.1", 0)
        await site.start()
        self.url = f"http://127.0.0.1:{site._server.sockets[0].getsockname()[1]}"
        return self

    async def stop(self):
        await self.runner.cleanup()

    async def health(self, _):
        return web.Response(status=200 if self.healthy else 500)

    async def metrics(self, _):
        return web.Response(text=f'vllm:kv_cache_usage_perc{{engine="0"}} {self.kv}\n'
                                 f'vllm:num_requests_waiting{{engine="0"}} 0\n')

    async def models(self, _):
        return web.json_response({"data": [{"id": "fake"}]})

    async def complete(self, request):
        body = await request.json()
        self.requests.append((request.path, body, dict(request.headers)))
        if self.fail_status:
            return web.json_response({"error": {"message": "scripted"}}, status=self.fail_status)
        prompt = json.dumps(body.get("prompt") or body.get("messages"))
        n = body.get("max_tokens") or 4
        self.active += 1
        try:
            await asyncio.sleep(len(prompt) / 4 * self.per_token)
            if not body.get("stream"):
                await asyncio.sleep(n * self.step)
                reply = {"choices": [{"text": "x" * n}], "usage": {"completion_tokens": n}, "served_by": self.name}
                params = body.get("kv_transfer_params")
                if params and params.get("do_remote_decode"):
                    reply["kv_transfer_params"] = {"do_remote_prefill": True, "do_remote_decode": False,
                                                   "remote_engine_id": self.name, "remote_block_ids": [1, 2],
                                                   "remote_host": "127.0.0.1", "remote_port": 1}
                return web.json_response(reply)
            response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
            await response.prepare(request)
            for i in range(n):
                if self.drop_after is not None and i >= self.drop_after:
                    request.transport.close()
                    return response
                await asyncio.sleep(self.step)
                chunk = {"choices": [{"text": "x"}], "served_by": self.name}
                await response.write(f"data: {json.dumps(chunk)}\n\n".encode())
            await response.write(b"data: [DONE]\n\n")
            return response
        except (asyncio.CancelledError, ConnectionError):
            self.cancelled += 1
            raise
        finally:
            self.active -= 1
