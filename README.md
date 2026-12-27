# Pointsman

A latency-target-aware router for vLLM. It holds each request until a node can serve it on time, instead of accepting everything and letting everything run late.

**Status: early (0.1).** Tested against fake vLLM servers, not yet against real vLLM. See [docs/DESIGN.md](docs/DESIGN.md).

## Run

```bash
pip install -e ".[test]"

# ordinary vLLM servers
pointsman --node http://10.0.0.1:8000 --node http://10.0.0.2:8000

# prefill/decode servers using the NIXL connector
pointsman --prefill http://10.0.0.1:8000 --decode http://10.0.0.2:8000

python -m pytest
```

It listens on `127.0.0.1:8800`. Set `--kv-tokens` and `--max-seqs` to match your vLLM servers, and `--ttft` / `--tpot` to your targets.

## Layout

| Path | What it is |
|---|---|
| `pointsman/` | The router |
| `tests/` | Router tests with a fake vLLM server |
| `simulator/` | Web simulator for comparing routing strategies ([README](simulator/README.md)) |
| `docs/DESIGN.md` | Design, equations, evidence and limits |
