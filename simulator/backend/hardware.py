"""GPU and model presets, and the step-time model built from them.

Numbers are public spec-sheet values, rounded. Step times are first-order estimates:
good for comparing routers under equal conditions, not for quoting absolute speeds.
"""
from dataclasses import dataclass

# dense FP16/BF16 teraflops, memory bandwidth TB/s, memory GB
GPUS = {
    "RTX 4090": (330, 1.01, 24),
    "L40S": (362, 0.86, 48),
    "A100 80GB": (312, 2.04, 80),
    "H100 80GB": (989, 3.35, 80),
    "H200 141GB": (989, 4.8, 141),
}
# parameters in billions, weight GB at FP16, KV-cache bytes per token
MODELS = {
    "Llama 3.1 8B": (8.0, 16.1, 131072),
    "Qwen3 32B": (32.8, 65.5, 262144),
    "Llama 3.1 70B": (70.6, 141.0, 327680),
}
COMPUTE_EFF = 0.45   # share of peak flops reached while prefilling
MEMORY_EFF = 0.65    # share of peak bandwidth reached while decoding
MULTI_GPU_EFF = 0.90 # tensor-parallel scaling loss
MEMORY_UTIL = 0.90   # vLLM --gpu-memory-utilization
STEP_OVERHEAD = 0.002


@dataclass(frozen=True)
class Speed:
    base: float         # seconds per step: overhead + one read of the weights
    per_token: float    # seconds of compute per token processed
    per_context: float  # seconds per context token read while decoding
    kv_capacity: int    # tokens of KV cache
    kv_bytes: int       # bytes per KV token

    def step(self, prefill_tokens, decoding, context):
        return (self.base + (prefill_tokens + decoding) * self.per_token
                + context * self.per_context)


def speed_of(model, gpu, count):
    """Return the Speed of a node, or raise ValueError if the model does not fit."""
    params, weights, kv_bytes = MODELS[model]
    tflops, bandwidth, memory = GPUS[gpu]
    scale = count * (MULTI_GPU_EFF if count > 1 else 1.0)
    room = memory * count * MEMORY_UTIL - weights - 1.5 * count
    if room < 1:
        raise ValueError(f"{model} needs more memory than {count} x {gpu}")
    bw = bandwidth * 1e12 * scale * MEMORY_EFF
    return Speed(
        base=STEP_OVERHEAD + weights * 1e9 / bw,
        per_token=2 * params * 1e9 / (tflops * 1e12 * scale * COMPUTE_EFF),
        per_context=kv_bytes / bw,
        kv_capacity=int(room * 1e9 / kv_bytes),
        kv_bytes=kv_bytes,
    )
