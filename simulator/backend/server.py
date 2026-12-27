"""Web server: one live simulation per browser tab, plus background comparison runs.

Start from the project root:  python -m simulator.backend.server
"""
import argparse
import asyncio
import json
import multiprocessing
import os
import time
import uuid
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from urllib.parse import urlsplit

from aiohttp import WSMsgType, web

from .compare import average, run_one, suggest_levels
from .hardware import GPUS, MODELS
from .routers import STRATEGIES
from .sim import DEFAULT, Sim, clean_config
from .workload import PRESETS

WEB = Path(__file__).resolve().parent.parent / "web"
NOTES = WEB.parent / "lab" / "notes.jsonl"
FRAME = 0.2       # seconds between snapshots sent to the browser
JOBS = web.AppKey("jobs", dict)
POOL = web.AppKey("pool", ProcessPoolExecutor)
LAB = web.AppKey("lab", dict)


def bad(message, status=400):
    return web.json_response({"error": message}, status=status)


@web.middleware
async def same_origin(request, handler):
    """Other websites open in the same browser must not drive this server."""
    origin = request.headers.get("Origin")
    if origin and urlsplit(origin).netloc != request.host:
        return bad("cross-origin request refused", 403)
    response = await handler(request)
    if not response.prepared:
        response.headers["Cache-Control"] = "no-cache"
    return response


async def meta(_):
    return web.json_response({
        "default": DEFAULT, "gpus": list(GPUS), "models": list(MODELS), "presets": PRESETS,
        "strategies": [{"id": k, "label": v[0], "family": v[1], "about": v[2]}
                       for k, v in STRATEGIES.items()]})


# ---- live view
async def live(request):
    ws = web.WebSocketResponse(heartbeat=20, max_msg_size=1 << 20)
    await ws.prepare(request)
    state = {"sim": None, "playing": True, "speed": 1.0, "real": 0.0}
    runner = asyncio.create_task(run_live(ws.send_json, state))
    try:
        async for msg in ws:
            if msg.type != WSMsgType.TEXT:
                continue
            try:
                data = json.loads(msg.data)
                reply = control(state, data)
            except (ValueError, KeyError, TypeError, AttributeError) as e:
                text = str(e) if isinstance(e, ValueError) else f"bad request: {e}"
                reply = {"type": "error", "message": text}
            if reply:
                await ws.send_json(reply)
    finally:
        runner.cancel()
    return ws


def control(state, data):
    kind, sim = data["type"], state["sim"]
    if kind == "start":
        state["sim"] = Sim(data["config"])
        return {"type": "ok", "config": state["sim"].cfg, "fresh": True}
    if kind == "run":
        state["playing"] = bool(data.get("playing", state["playing"]))
        state["speed"] = min(100.0, max(0.1, float(data.get("speed", state["speed"]))))
        return None
    if sim is None:
        raise ValueError("start a simulation first")
    if kind == "apply":
        sim.apply(data["config"])
        return {"type": "ok", "config": sim.cfg}
    if kind == "burst":
        sim.burst(min(5000, max(1, int(data["n"]))))
        return None
    if kind in ("kill", "restore", "drain"):
        if data["id"] not in sim.nodes:
            raise ValueError(f"no node called {data['id']}")
        if kind == "drain":
            sim.drain(data["id"], data["on"])
        else:
            getattr(sim, kind)(data["id"])
        return None
    raise ValueError(f"unknown message: {kind}")


async def run_live(send, state):
    last = time.monotonic()
    while True:
        await asyncio.sleep(max(0.01, last + FRAME - time.monotonic()))
        now = time.monotonic()
        gap, last = min(1.0, now - last), now
        sim = state["sim"]
        if sim is None:
            continue
        before = sim.now
        if state["playing"]:
            try:
                sim.run_until(sim.now + gap * state["speed"], now + 0.15, time.monotonic)
            except Exception as e:
                state["playing"] = False
                await send({"type": "error", "message": f"the simulation stopped: {e!r}"})
                raise
        snap = sim.snapshot()
        snap.update(type="snap", playing=state["playing"], real_speed=(sim.now - before) / gap)
        try:
            await send(snap)
        except ConnectionError:
            return


# ---- the lab: one shared simulation that a script drives and any number of people watch
async def lab_send(lab, message):
    for ws in list(lab["viewers"]):
        try:
            await asyncio.wait_for(ws.send_json(message), 2)
        except (ConnectionError, asyncio.TimeoutError):
            lab["viewers"].discard(ws)


async def lab_watch(request):
    lab = request.app[LAB]
    ws = web.WebSocketResponse(heartbeat=20, max_msg_size=1 << 12)
    await ws.prepare(request)
    await ws.send_json({"type": "notes", "notes": lab["notes"], "all": True})
    if lab["state"]["sim"]:
        await ws.send_json({"type": "ok", "config": lab["state"]["sim"].cfg, "fresh": True})
    lab["viewers"].add(ws)
    try:
        async for _ in ws:         # viewers only watch
            pass
    finally:
        lab["viewers"].discard(ws)
    return ws


async def lab_control(request):
    if request.remote not in ("127.0.0.1", "::1"):
        return bad("the lab can only be driven from this computer", 403)
    lab, data = request.app[LAB], await request.json()
    try:
        if data.get("type") == "note":
            note = {"at": time.time(), "title": str(data["title"])[:200], "text": str(data.get("text", ""))[:4000],
                    "table": data.get("table")}
            lab["notes"].append(note)
            NOTES.parent.mkdir(exist_ok=True)
            with NOTES.open("a") as f:
                f.write(json.dumps(note) + "\n")
            await lab_send(lab, {"type": "notes", "notes": [note]})
        else:
            reply = control(lab["state"], data)
            if reply:
                await lab_send(lab, reply)
            lab["state"]["runner"] = lab["state"].get("runner") or asyncio.create_task(
                run_live(lambda m: lab_send(lab, m), lab["state"]))
    except (ValueError, KeyError, TypeError, AttributeError) as e:
        return bad(str(e))
    sim = lab["state"]["sim"]
    return web.json_response({"ok": True, "snap": sim.snapshot() if sim else None})


# ---- comparison runs
async def suggest(request):
    try:
        cfg = clean_config((await request.json())["config"])
    except (ValueError, KeyError, TypeError) as e:
        return bad(str(e))
    loop = asyncio.get_running_loop()
    return web.json_response({"levels": await loop.run_in_executor(request.app[POOL], suggest_levels, cfg)})


async def compare_start(request):
    try:
        data = await request.json()
        cfg = clean_config(data["config"])
        names = list(dict.fromkeys(data["strategies"]))
        rates = sorted({float(r) for r in data["rates"]})
        seconds = min(600.0, max(10.0, float(data.get("seconds", 120))))
        repeats = min(5, max(1, int(data.get("repeats", 2))))
        if not names or any(n not in STRATEGIES for n in names):
            raise ValueError("choose at least one routing mechanism")
        if not rates or len(rates) > 12 or not all(0 < r <= 20000 for r in rates):
            raise ValueError("enter between 1 and 12 load levels above zero")
    except (ValueError, KeyError, TypeError) as e:
        return bad(str(e))
    jobs = request.app[JOBS]
    for job in jobs.values():
        cancel(job)
    while len(jobs) >= 10:
        jobs.pop(next(iter(jobs)))
    pool = request.app[POOL]
    cells = [(n, r) for r in rates for n in names]
    futures = {c: [pool.submit(run_one, cfg, c[0], c[1], seconds, s + 1) for s in range(repeats)]
               for c in cells}
    job_id = uuid.uuid4().hex
    jobs[job_id] = {"futures": futures, "cancelled": False}
    return web.json_response({"id": job_id})


def cancel(job):
    job["cancelled"] = True
    for fs in job["futures"].values():
        for f in fs:
            f.cancel()


async def compare_status(request):
    job = request.app[JOBS].get(request.match_info["id"])
    if job is None:
        return bad("that comparison is gone", 404)
    if request.method == "DELETE":
        cancel(job)
    rows, errors, done, total = [], [], 0, 0
    for fs in job["futures"].values():
        total += len(fs)
        ready = [f for f in fs if f.done()]
        done += len(ready)
        if len(ready) < len(fs) or any(f.cancelled() for f in fs):
            continue
        failed = [f.exception() for f in fs if f.exception()]
        if failed:
            errors.append(str(failed[0]))
        else:
            rows.append(average([f.result() for f in fs]))
    return web.json_response({"rows": rows, "done": done, "total": total,
                              "errors": sorted(set(errors)), "cancelled": job["cancelled"]})


def make_app():
    app = web.Application(middlewares=[same_origin])
    app[JOBS] = {}
    notes = [json.loads(x) for x in NOTES.read_text().splitlines() if x.strip()] if NOTES.exists() else []
    app[LAB] = {"state": {"sim": None, "playing": True, "speed": 1.0}, "viewers": set(), "notes": notes}

    async def pool(app):
        workers = max(1, (os.cpu_count() or 2) - 1)
        app[POOL] = ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn"))
        yield
        app[POOL].shutdown(wait=False, cancel_futures=True)

    app.cleanup_ctx.append(pool)
    app.router.add_get("/api/meta", meta)
    app.router.add_get("/api/live", live)
    app.router.add_get("/api/lab", lab_watch)
    app.router.add_post("/api/lab", lab_control)
    app.router.add_post("/api/suggest", suggest)
    app.router.add_post("/api/compare", compare_start)
    app.router.add_get("/api/compare/{id}", compare_status)
    app.router.add_delete("/api/compare/{id}", compare_status)

    async def index(_):
        return web.FileResponse(WEB / "index.html")

    app.router.add_get("/", index)
    app.router.add_static("/", WEB)
    return app


def main():
    ap = argparse.ArgumentParser(description="PD router simulator")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8900)
    args = ap.parse_args()
    print(f"Simulator: http://{args.host}:{args.port}")
    web.run_app(make_app(), host=args.host, port=args.port, print=None)


if __name__ == "__main__":
    main()
