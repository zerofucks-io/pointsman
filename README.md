# Pointsman

A latency-target-aware router for [vLLM](https://github.com/vllm-project/vllm).

Most routers send every request to a server the moment it arrives. Under heavy load the servers accept everything, and almost every answer ends up late. Pointsman holds a request until a server can handle it on time, without making the answers already streaming late.

> **Status: early (0.1).** Tested against fake vLLM servers only. It has not yet run against real vLLM or real GPUs.

## Contents

- [The problem](#the-problem)
- [How it works](#how-it-works)
- [Quick start](#quick-start)
- [Configuration](#configuration)
- [API](#api)
- [Failure handling](#failure-handling)
- [Simulator](#simulator)
- [Limitations](#limitations)
- [Development](#development)

## The problem

You set two targets:

| Target | Meaning | Flag | Default |
|---|---|---|---|
| Time to first token | How long a user waits before the answer starts | `--ttft` | 2 s |
| Time per output token | How fast the answer then streams | `--tpot` | 0.05 s |

A vLLM server processes all its requests in shared steps. Each extra request makes the steps longer, and a long new prompt delays the answers already streaming. Sending too much to one server makes everyone on it miss both targets.

Prefill/decode (PD) deployments add a second problem. One set of servers reads prompts (prefill) and another writes answers (decode). The prefill servers often sit idle while the decode servers are full.

## How it works

```mermaid
flowchart LR
    C[Clients] -->|OpenAI API| Q[Queue]
    Q --> P{Planner}
    S[(Node state)] --> P
    P -->|whole request| N[Any node]
    P -->|1. prefill| PF[Prefill node]
    PF -->|2. pick again| D[Decode node]
    PF -.->|or keep the request| PF
    M[Monitor] -->|health and metrics| S
```

### 1. Each request is sized

- **Prompt tokens:** counted exactly if you send token ids, otherwise estimated as characters ÷ 4.
- **Answer length:** predicted from recent answers, capped by `max_tokens`.
- **Cached prefix:** the router remembers what it recently sent to each node, so requests sharing a system prompt tend to go to the same place.

### 2. The planner looks for a safe node

A node is skipped when:

- it is unhealthy, or has failed repeatedly;
- it is out of request slots (`--max-seqs`) or KV memory (`--kv-tokens`);
- enough prompt work is already queued on it;
- adding this prompt would pause its streaming answers longer than they can afford.

That last rule is the core idea. An answer streaming faster than its target has spare time, and can absorb a short pause while a new prompt is read. The router tracks that spare time and spends no more than that.

An idle node is always allowed to take a request.

### 3. It picks the cheapest route

Each safe option is scored on the GPU time it uses, how full the node already is, how soon this request gets its tokens, and how much it delays others.

| Route | What happens | When it is possible |
|---|---|---|
| Whole | One node reads the prompt and writes the answer | Any node, including P and D nodes unless `--no-whole-on-pd` is set |
| Split | A prefill node reads the prompt, a decode node writes the answer | You have both `--prefill` and `--decode` nodes, and the request wants a single answer |

A split must look clearly better than staying whole, because it adds a transfer between servers.

### 4. No safe node means waiting

The request stays in the router's queue, tightest deadline first, and is reconsidered every 10 ms and whenever a request finishes. If it can no longer meet the first-token target, it moves to a second queue. That queue gets one in every 4 dispatches (`--late-share`), and everything spare when the main queue is empty.

### 5. A split request is decided twice

```mermaid
sequenceDiagram
    participant C as Client
    participant R as Pointsman
    participant P as Prefill node
    participant D as Decode node
    C->>R: request
    R->>P: same request, max_tokens 1
    P-->>R: kv_transfer_params
    R->>R: choose the best decode node now
    alt decode node has room
        R->>D: original request with kv_transfer_params
        D->>P: pull the KV cache (NIXL)
        D-->>C: answer
    else decode is full
        R->>P: original request
        P-->>C: answer
    end
```

The decode node is chosen after prefill finishes, using current load. The prefill node can keep the request instead, since it already holds the prompt.

### 6. It learns as it runs

| What | Learned from |
|---|---|
| Time per step on each node | Gaps between streamed tokens |
| Time per prompt token | Time to first token on prompts of 256 tokens or more |
| Typical answer length | Finished requests |
| KV memory in use | Its own count of requests, and each node's `/metrics` |

It starts with built-in guesses, so early decisions are rougher than later ones.

The equations are in [docs/DESIGN.md](docs/DESIGN.md).

## Quick start

You need Python 3.10 or newer and one or more running vLLM servers that serve the same model.

```bash
pip install -e .
```

**Ordinary vLLM servers:**

```bash
pointsman --node http://10.0.0.1:8000 --node http://10.0.0.2:8000
```

**Prefill/decode servers** using vLLM's NIXL connector in pull mode:

```bash
pointsman \
  --prefill http://10.0.0.1:8000 \
  --decode  http://10.0.0.2:8000 \
  --decode  http://10.0.0.3:8000
```

Then send requests to the router as you would to vLLM:

```bash
curl http://127.0.0.1:8800/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model": "YOUR_MODEL", "messages": [{"role": "user", "content": "Hello"}], "stream": true}'
```

Use `"stream": true` where you can. The router learns a node's speed and spare time from streamed tokens.

**Watch what it is doing:**

```bash
curl http://127.0.0.1:8800/router/state
```

## Configuration

| Flag | Default | Meaning |
|---|---|---|
| `--node URL` | | Ordinary vLLM server. Repeat for more |
| `--prefill URL` | | Prefill server. Repeat for more |
| `--decode URL` | | Decode server. Repeat for more |
| `--ttft` | 2.0 | Target seconds to first token |
| `--tpot` | 0.05 | Target seconds per output token |
| `--max-seqs` | 256 | Request limit per node. Match vLLM's `--max-num-seqs` |
| `--kv-tokens` | 200000 | KV cache size per node, in tokens. vLLM reports it at startup |
| `--batch-tokens` | 16384 | Prompt tokens a node may have in flight before the router paces it. Match vLLM's `--max-num-batched-tokens` |
| `--late-share` | 4 | One in this many dispatches goes to a request that already missed its first-token target. Higher favours on-time requests but makes late ones wait longer |
| `--queue-limit` | 2000 | Waiting requests before new ones get a 429 |
| `--queue-timeout` | 600 | Seconds a request may wait before a 429 |
| `--scrape-interval` | 0.5 | Seconds between health and metrics checks |
| `--no-whole-on-pd` | off | Always split on P/D servers. Requests that cannot be split still run whole |
| `--host` | 127.0.0.1 | Listen address |
| `--port` | 8800 | Listen port |

`--max-seqs` and `--kv-tokens` apply to every node, so use similar hardware for now. Set them correctly: the router relies on them to avoid overloading a server.

If your vLLM servers need an API key for `/metrics`, set `VLLM_API_KEY` in the router's environment.

## API

| Route | Purpose |
|---|---|
| `POST /v1/completions` | OpenAI-style completions |
| `POST /v1/chat/completions` | OpenAI-style chat |
| `GET /v1/models` | Passed through from a healthy node |
| `GET /health` | 200 if at least one node is usable, else 503 |
| `GET /metrics` | Prometheus metrics for the router |
| `GET /router/state` | Queue lengths and per-node estimates as JSON |

Streamed responses carry an `X-Pointsman-Route` header: `whole`, `split` or `prefill-kept`.

**The router has no authentication of its own.** It forwards the `Authorization` header of completion requests to vLLM. Do not expose it to an untrusted network.

## Failure handling

| Event | What the router does |
|---|---|
| A node errors (408, 429, 500, 502, 503, 504 or connection failure) before any output | Tries another node, up to 3 attempts |
| A node rejects the request (for example 400) | Passes the error to the client |
| Three failures in a row on one node | Stops using it for 10 seconds. A 429 does not count |
| A stream breaks partway | Closes the connection, so the answer cannot look complete |
| The client disconnects | Cancels the request on the node |
| A node fails its health check | Takes no new requests until it recovers |

## Simulator

`simulator/` is a web app for comparing routing strategies on simulated clusters, with no GPUs needed.

```bash
pip install -r simulator/requirements.txt
python -m simulator.backend.server    # http://127.0.0.1:8900
```

In its final test (18 unseen clusters, four load levels) the simulated Pointsman strategy scored 98 out of 100, against 43 for the best rival.

Read that number with care:

- It measures the **simulator's** version of the algorithm, not this router, which has less information to work with.
- The rivals are simplified versions written from public descriptions.
- Requests that did miss their target waited much longer than with other routers.
- Splitting prefill and decode added nothing: the same strategy without it scored 99.

Details are in [simulator/README.md](simulator/README.md).

## Limitations

- Not yet run against real vLLM. Whether a prefill server will serve whole requests is unverified; if yours will not, use `--no-whole-on-pd`.
- Token counts for text and chat are rough estimates. Large inline images inflate them badly.
- The cached-prefix guess does not see what vLLM has evicted.
- `GET /v1/models` does not forward your `Authorization` header, so it fails if vLLM requires a key.
- Only NIXL pull mode. No Mooncake, NIXL push or service discovery.
- Run one router process. Several would not know about each other's requests and could overload a node.

## Development

```bash
pip install -e ".[test]"
python -m pytest
```

Router tests run against the fake server in `tests/fake_vllm.py`.

| Path | Contents |
|---|---|
| `pointsman/server.py` | HTTP routes, prefill/decode handover, streaming, retries |
| `pointsman/scheduler.py` | The waiting queues |
| `pointsman/planner.py` | Route choice and its tuning constants |
| `pointsman/nodes.py` | Per-node state, learned speeds, spare time |
| `pointsman/predict.py` | Answer length and cached-prefix estimates |
| `pointsman/monitor.py` | Health and metrics polling |
| `pointsman/config.py` | Command-line settings |
| `simulator/` | Simulator and its web app |
| `tests/` | Router tests |
| `docs/DESIGN.md` | Design and equations |
