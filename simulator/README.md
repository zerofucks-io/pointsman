# PD router simulator

A web app for testing how requests should be routed across prefill (P) and decode (D) vLLM nodes, without needing the GPUs.

## Start

From the folder that contains `simulator/`:

```bash
pip install -r simulator/requirements.txt
python -m simulator.backend.server        # http://127.0.0.1:8900
python -m pytest simulator/tests
```

## What you can do

- **Live cluster:** add, crash, drain or remove any number of P and D nodes (64 in total), give each its own GPU and limits, change the load, and switch router while it runs.
- **Lab:** watch a shared cluster driven by a script (`lab/drive.py`, this computer only) with a notebook of findings.
- **Compare routers:** send identical traffic through up to six routers at several load levels. "Good" requests are those that meet both latency targets.

## Routers

| Group | Behaviour |
|---|---|
| Pointsman v2 | Holds each request until a node can serve it on time, spends only the spare time running answers have, and compares routes in GPU-seconds. See `backend/pointsman.py` |
| Pointsman v1 | First version, kept for comparison |
| Dynamo-, Arrow-, TaiChi-, llm-d-style | Simplified from their public descriptions, **not** their real code. Arrow and TaiChi also need engine changes and any-to-any KV transfer that are not modelled |
| Normal vLLM, capped + queue | `kv_aware` plus a simple queue, to show what holding requests achieves on its own |
| PD + simple spill | `kv_aware`, but sends whole requests to P when every D is full |
| PD ... | Copies of the vllm-router policies and their default thresholds |
| Normal vLLM ... | No split: every node does both jobs. The baseline PD has to beat |

Routers see only what a real one could: their own requests, streamed tokens, and metrics up to 500 ms old. They never see how long an answer will be.

## What is modelled

- Continuous batching, chunked prefill, sequence and token limits per step
- KV memory, preemption with recompute, and shared-prefix caching
- KV transfer time and network queueing; P keeps the KV until D has read it
- Node crashes, retries before the first token, and draining

## The arena

`python -m simulator.lab.arena exam 18` scores routers on random clusters of 2 to 24 nodes. `dev` scenarios are for tuning (`lab/tune.py`), `exam` scenarios are for judging. Once you have tuned on a result, it no longer counts as an exam.

Every comparison starts with 20 seconds of light traffic that is not measured. Routers that predict times get a speed probe with up to 15% error when a node joins.

### Final exam

18 unseen scenarios, 4 load levels, simulated only. Score = average share of the best result in each test.

| Router | Score | 0.6x load | 0.9x | 1.2x | 1.8x |
|---|---|---|---|---|---|
| Pointsman v2, no PD | 99 | 99 | 99 | 99 | 100 |
| Pointsman v2 | 98 | 99 | 99 | 97 | 98 |
| llm-d-style | 43 | 94 | 61 | 14 | 2 |
| Normal vLLM, kv_aware | 43 | 94 | 61 | 14 | 1 |
| Arrow-style | 33 | 75 | 34 | 18 | 7 |
| Dynamo-style | 27 | 68 | 26 | 10 | 4 |
| PD kv_aware | 22 | 59 | 21 | 9 | 1 |

The price: requests that do miss their target wait much longer. At 0.9x load the median 99th-percentile first token was 27 s, against 2.5 s for llm-d-style. `LATE_SHARE` in `pointsman.py` sets how much capacity late requests get.

## Limits

- Step times come from GPU and model spec sheets, not measurements. **Trust the ranking of routers more than the absolute numbers**, and check close results on real hardware. To calibrate, change the constants in `backend/hardware.py`.
- Not modelled: speculative decoding, multi-turn history, KV offload to CPU, tokenizer and HTTP overhead, KV lease expiry.
- Prefix caching is per group: a prefix is either cached whole or not at all.
- The router reacts instantly. Real network and HTTP delays, usually a few milliseconds, are not modelled.
- Under overload, long prompts meet their targets less often than short ones. Compare shows both.
- The vllm-router copies are simplified. For example, `kv_aware` reads cache contents with no event delay.

## Code

`backend/engine.py` one vLLM node, `routers.py` routing, `sim.py` event loop, `workload.py` traffic, `compare.py` batch runs, `server.py` web server. `web/` has no build step.

To add a router, put it in `STRATEGIES` in `routers.py` and handle its name in `Router.choose` or a subclass.
