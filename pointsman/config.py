"""Settings. Every value has a default except the list of nodes."""
import argparse
import os
from dataclasses import dataclass, field

ROLES = ("any", "prefill", "decode")


@dataclass
class NodeSpec:
    url: str
    role: str = "any"


@dataclass
class Config:
    nodes: list = field(default_factory=list)
    ttft: float = 2.0             # first-token target, seconds
    tpot: float = 0.05            # per-output-token target, seconds
    host: str = "127.0.0.1"
    port: int = 8800
    max_seqs: int = 256           # match vLLM --max-num-seqs
    kv_tokens: int = 200_000      # KV capacity of one node, in tokens (vLLM prints it at start)
    batch_tokens: int = 16384     # prompt tokens a node may have in flight before pacing starts
    late_share: int = 4           # every n-th dispatch goes to a request that already missed its target
    queue_limit: int = 2000
    queue_timeout: float = 600.0
    scrape_interval: float = 0.5
    whole_on_pd: bool = True      # let P and D nodes serve a whole request
    api_key: str | None = None    # sent to workers on health and metrics probes

    def validate(self):
        if not self.nodes:
            raise ValueError("give at least one --node, or --prefill and --decode")
        urls = [n.url for n in self.nodes]
        if len(set(urls)) != len(urls):
            raise ValueError("a node URL is listed twice")
        for n in self.nodes:
            if n.role not in ROLES or not n.url.startswith(("http://", "https://")):
                raise ValueError(f"bad node: {n.role} {n.url}")
        roles = {n.role for n in self.nodes}
        if ("prefill" in roles) != ("decode" in roles) and not self.whole_on_pd:
            raise ValueError("splitting needs both prefill and decode nodes")
        for name in ("ttft", "tpot", "max_seqs", "kv_tokens", "scrape_interval", "queue_timeout", "batch_tokens",
                     "late_share"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be above zero")
        return self


def parse(argv=None):
    ap = argparse.ArgumentParser(prog="pointsman", description="Latency-target-aware router for vLLM")
    for role, flag in (("any", "--node"), ("prefill", "--prefill"), ("decode", "--decode")):
        ap.add_argument(flag, action="append", default=[], metavar="URL",
                        help=f"vLLM server ({role}); repeat for more")
    d = Config()
    for name in ("ttft", "tpot", "max_seqs", "kv_tokens", "batch_tokens", "late_share", "queue_limit", "queue_timeout",
                 "scrape_interval", "host", "port"):
        default = getattr(d, name)
        ap.add_argument("--" + name.replace("_", "-"), type=type(default), default=default)
    ap.add_argument("--no-whole-on-pd", action="store_true", help="P and D nodes only take split requests")
    a = vars(ap.parse_args(argv))
    nodes = [NodeSpec(u.rstrip("/"), role) for role, key in
             (("any", "node"), ("prefill", "prefill"), ("decode", "decode")) for u in a.pop(key)]
    whole = not a.pop("no_whole_on_pd")
    try:
        return Config(nodes=nodes, whole_on_pd=whole, api_key=os.environ.get("VLLM_API_KEY"), **a).validate()
    except ValueError as e:
        ap.error(str(e))
