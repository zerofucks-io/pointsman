# Pointsman router design

Pointsman is a router for vLLM that holds each request until a node can serve it within its latency targets. Version 0.1 exists and passes tests against fake vLLM servers. It has **not** yet run against real vLLM.

## Status

| Part | State |
|---|---|
| OpenAI-compatible completions and chat, streaming and not | Built, tested on fake servers |
| Routing to ordinary nodes, and NIXL pull prefill/decode | Built, tested on fake servers |
| Queue, retries, circuit breaker, cancellation, metrics | Built, tested on fake servers |
| Run against real vLLM and real GPUs | Not done |
| vLLM KV events, tokenizer, Mooncake, NIXL push, discovery | Not done |

## Architecture

```mermaid
flowchart LR
    C[Clients] -->|OpenAI API| A[HTTP front end]
    A --> S[Scheduler and queue]
    S --> P[Planner]
    P --> L[(Node ledger and estimates)]
    M[Monitor] --> L
    A -->|stream timings| L
    A -->|whole request| N[Ordinary nodes]
    A -->|1. prefill| PF[Prefill nodes]
    PF -.->|KV over NIXL| D[Decode nodes]
    A -->|2. decode| D
    M -->|health and metrics| N
    M --> PF
    M --> D
```

| Module | Job |
|---|---|
| `server.py` | HTTP routes, prefill/decode handshake, streaming, retries |
| `scheduler.py` | Queue of waiting requests |
| `planner.py` | Chooses a route; no I/O |
| `nodes.py` | Per-node ledger, learned speeds, circuit breaker |
| `predict.py` | Answer-length distribution and prefix guess |
| `monitor.py` | Polls `/health` and `/metrics` |

## Request lifecycle

```mermaid
sequenceDiagram
    participant C as Client
    participant R as Router
    participant P as Prefill node
    participant D as Decode node
    C->>R: request
    R->>R: queue until a route is safe
    alt whole request
        R->>D: forward unchanged
        D-->>C: tokens, relayed by the router
    else split
        R->>P: max_tokens 1, do_remote_decode
        P-->>R: kv_transfer_params
        R->>R: choose decode again, or keep on P
        R->>D: original request with kv_transfer_params
        D->>P: pull KV
        D-->>C: tokens, relayed by the router
    end
```

## Routing algorithm

A node's time per step grows with its number of running streams $n$:

$$t_{step}(n) = t_0 + n\,t_s$$

Each answer with a per-token target $\tau$ can absorb a pause. With $g$ tokens sent, $\ell$ tokens it will almost surely still produce, and $e$ seconds since its first token:

$$\sigma = \tau\,(g+\ell) - e - \ell\,t_{step}$$

The node's slack $\Sigma$ is the 1st percentile of positive $\sigma$. A prompt is only added when its prefill time fits inside it: $(q + u)\,c_p \le \Sigma$, where $q$ is pending prompt tokens, $u$ the uncached tokens of the new prompt and $c_p$ seconds per prompt token.

A node's price rises steeply as it fills, with $\lambda$ the larger of $t_{step}/\tau$ and KV usage:

$$\pi(\lambda) = 1 + \left(\frac{\min(\lambda, 1.5)}{0.9}\right)^{12}$$

Staying whole on node $i$, with expected output $o$, costs:

$$J_i = \pi_i\,\frac{u_i c_{p,i} + o\,t_{s,i}}{W_{min}} + 1.5\left(\delta_i + \frac{T_i}{T^*} + \frac{t_{step,i}}{\tau}\right)$$

$W_{min}$ is the least work the request could cost anywhere, $T_i$ the predicted time to first token, $T^*$ its target, and $\delta_i$ the delay caused to running answers. A split prices prefill and decode separately and is multiplied by 1.3, so it must look clearly better. The lowest cost wins. If no node is safe, the request waits.

Requests that can no longer meet $T^*$ move to a second queue and get every 4th dispatch.

## Estimates

| Quantity | Source |
|---|---|
| $t_0, t_s$ | Least-squares fit of gaps between streamed tokens |
| $c_p$ | Times to first token of prompts of 256 tokens or more |
| Prompt tokens | Token ids if sent, else characters ÷ 4 |
| Output length | Recent answers, capped by `max_tokens` |
| Cached prefix | Hash chain of what was sent to each node; a guess |
| KV usage | Larger of the router's ledger and `vllm:kv_cache_usage_perc` |

## Failures

- A node failing before the first byte is retried elsewhere, up to 3 attempts. Errors such as 400 pass through unchanged.
- Three failures in a row open that node's circuit for 10 s. A 429 does not count.
- A stream that breaks midway is cut, so it cannot look complete.
- A client disconnect cancels the request on the node.

## Interface and settings

Routes: `POST /v1/completions`, `POST /v1/chat/completions`, `GET /v1/models`, `/health`, `/metrics`, `/router/state`. There is no authentication of its own; the `Authorization` header is forwarded to vLLM.

| Flag | Default |
|---|---|
| `--node`, `--prefill`, `--decode` | repeatable URLs |
| `--ttft`, `--tpot` | 2.0 s, 0.05 s |
| `--max-seqs`, `--kv-tokens` | 256, 200000 |
| `--batch-tokens`, `--late-share` | 16384, 4 |
| `--queue-limit`, `--queue-timeout` | 2000, 600 s |
| `--no-whole-on-pd` | off |

## Evidence

These numbers come from the **simulator's** implementation (`simulator/backend/pointsman.py`). The router's planner is an adaptation with rougher inputs, and has not been scored.

On 18 unseen simulated clusters at four load levels, the score is the average share of the best result per test.

| Router | Score |
|---|---|
| Pointsman v2 without splitting | 99 |
| Pointsman v2 | 98 |
| llm-d-style | 43 |
| Ordinary vLLM with `kv_aware` | 43 |
| `kv_aware` prefill/decode | 22 |

The rivals are simplified versions written from public descriptions. Requests that miss their target wait far longer than with other routers. Splitting added nothing in simulation.

## Limits and next steps

1. Run against real vLLM. Check in particular that prefill nodes can serve whole requests; this is unverified.
2. Run the router's own planner inside the simulator and score it.
3. Read vLLM KV events for real cache contents, and use a real tokenizer.
4. Add authentication, more connectors and service discovery.

One router process holds all state, so running several would let them overload the same node.
