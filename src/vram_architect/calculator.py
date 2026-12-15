"""Exact VRAM, GQA/MQA KV-cache, Diffusion, Roofline, and OOM calculations."""

from dataclasses import dataclass
import math
from typing import Literal

GIB_BYTES: int = 1024**3
GB_BYTES: int = 10**9

DEFAULT_RUNTIME_OVERHEAD_GIB: float = 0.45
DECODE_BW_EFFICIENCY: float = 0.80
DECODE_COMPUTE_EFFICIENCY: float = 0.60
MULTI_BATCH_SATURATION: float = 1.25

OomRisk = Literal["SAFE", "TIGHT", "CRITICAL", "OOM"]
BottleneckKind = Literal["memory-bandwidth", "compute"]

BPW_MAP: dict[str, float] = {
    "FP32": 32.0,
    "FP16": 16.0,
    "BF16": 16.0,
    "FP8": 8.0,
    "Q8_0": 8.5,
    "Q6_K": 6.5625,
    "Q5_K_M": 5.67,
    "Q4_K_M": 4.85,
    "Q4_0": 4.5,
    "INT4": 4.25,
}

KV_BYTES_PER_ELEM: dict[str, float] = {
    "fp16": 2.0,
    "bf16": 2.0,
    "fp8": 1.0,
    "q8_0": 1.0625,
    "q4_0": 0.5625,
}


@dataclass(frozen=True, slots=True)
class LLMEstimate:
    weights_GiB: float
    kv_GiB: float
    activations_GiB: float
    runtime_overhead_GiB: float
    total_vram_GiB: float
    available_vram_GiB: float
    headroom_GiB: float
    utilization: float
    oom_risk: OomRisk
    kv_bytes: float
    active_weight_plus_kv_GB: float
    bw_tok_s: float
    compute_tok_s: float
    est_tok_s: float
    per_seq_tok_s: float
    bottleneck: BottleneckKind
    arithmetic_intensity: float
    ridge_point: float
    suggested_gpu_layers: int
    max_layers: int


@dataclass(frozen=True, slots=True)
class DiffusionEstimate:
    dit_unet_GiB: float
    text_encoders_GiB: float
    vae_GiB: float
    latent_activations_GiB: float
    runtime_overhead_GiB: float
    total_vram_GiB: float
    available_vram_GiB: float
    headroom_GiB: float
    utilization: float
    oom_risk: OomRisk
    h_lat: float
    w_lat: float
    t_lat: int
    tile_factor: float


def classify_oom_risk(utilization: float) -> OomRisk:
    if utilization <= 0.80:
        return "SAFE"
    if utilization <= 0.95:
        return "TIGHT"
    if utilization <= 1.00:
        return "CRITICAL"
    return "OOM"


def resolve_bpw(quant: str) -> float:
    key = quant.strip().upper()
    if key not in BPW_MAP:
        raise ValueError(f"Unsupported weight quantization: {quant!r}. Valid: {sorted(BPW_MAP)}")
    return BPW_MAP[key]


def resolve_kv_bytes_per_elem(kv_quant: str) -> float:
    key = kv_quant.strip().lower()
    if key not in KV_BYTES_PER_ELEM:
        raise ValueError(f"Unsupported KV-cache quantization: {kv_quant!r}. Valid: {sorted(KV_BYTES_PER_ELEM)}")
    return KV_BYTES_PER_ELEM[key]


def calculate_llm_vram(
    *,
    total_params_B: float,
    active_params_B: float,
    num_layers: int,
    num_kv_heads: int,
    head_dim: int,
    hidden_dim: int,
    gpu_vram_GiB: float,
    memory_bandwidth_GBps: float,
    peak_fp16_tflops: float,
    os_reserve_GiB: float = 0.5,
    quant: str = "Q4_K_M",
    kv_quant: str = "fp16",
    ctx_len: int = 8192,
    batch_size: int = 1,
    runtime_overhead_GiB: float = DEFAULT_RUNTIME_OVERHEAD_GIB,
) -> LLMEstimate:
    if total_params_B <= 0 or active_params_B <= 0:
        raise ValueError("Model parameters must be positive.")
    if num_layers <= 0 or num_kv_heads <= 0 or head_dim <= 0 or hidden_dim <= 0:
        raise ValueError("Model architectural dimensions must be positive.")
    if ctx_len <= 0 or batch_size <= 0:
        raise ValueError("Context length and batch size must be positive.")
    if gpu_vram_GiB <= 0 or memory_bandwidth_GBps <= 0 or peak_fp16_tflops <= 0:
        raise ValueError("GPU specs must be positive.")

    bpw = resolve_bpw(quant)
    kv_bpe = resolve_kv_bytes_per_elem(kv_quant)

    weights_GiB = (total_params_B * 1e9 * bpw) / (8.0 * GIB_BYTES)

    kv_bytes = float(2 * num_layers * num_kv_heads * head_dim * ctx_len * batch_size) * kv_bpe
    kv_GiB = kv_bytes / GIB_BYTES

    chunk_len = min(ctx_len, 512)
    activations_GiB = (batch_size * chunk_len * hidden_dim * 6.0 * 2.0) / GIB_BYTES

    total_vram_GiB = weights_GiB + kv_GiB + activations_GiB + runtime_overhead_GiB
    available_vram_GiB = max(0.1, gpu_vram_GiB - os_reserve_GiB)
    headroom_GiB = available_vram_GiB - total_vram_GiB
    utilization = total_vram_GiB / available_vram_GiB
    oom_risk = classify_oom_risk(utilization)

    kv_bytes_b1 = float(2 * num_layers * num_kv_heads * head_dim * ctx_len) * kv_bpe
    active_weight_plus_kv_GB = ((active_params_B * 1e9 * bpw / 8.0) + kv_bytes_b1) / GB_BYTES

    bw_tok_s_b1 = (memory_bandwidth_GBps * DECODE_BW_EFFICIENCY) / active_weight_plus_kv_GB
    compute_tok_s_b1 = (peak_fp16_tflops * 1e12 * DECODE_COMPUTE_EFFICIENCY) / (2.0 * active_params_B * 1e9)

    if batch_size == 1:
        bw_tok_s = bw_tok_s_b1
        compute_tok_s = compute_tok_s_b1
        est_tok_s = min(compute_tok_s, bw_tok_s)
    else:
        bw_tok_s = batch_size * min(compute_tok_s_b1, bw_tok_s_b1)
        compute_tok_s = compute_tok_s_b1 * MULTI_BATCH_SATURATION
        est_tok_s = min(compute_tok_s, bw_tok_s)

    per_seq_tok_s = est_tok_s / batch_size
    bottleneck: BottleneckKind = "memory-bandwidth" if bw_tok_s <= compute_tok_s else "compute"

    arithmetic_intensity = (2.0 * active_params_B * 1e9) / (active_weight_plus_kv_GB * GB_BYTES)
    ridge_point = (peak_fp16_tflops * 1e12 * DECODE_COMPUTE_EFFICIENCY) / (
        memory_bandwidth_GBps * DECODE_BW_EFFICIENCY * GB_BYTES
    )

    if total_vram_GiB <= available_vram_GiB:
        suggested_gpu_layers = num_layers
    else:
        non_weight_non_kv_GiB = activations_GiB + runtime_overhead_GiB
        fit_budget_GiB = max(0.0, available_vram_GiB - non_weight_non_kv_GiB)
        per_layer_GiB = (weights_GiB + kv_GiB) / num_layers
        suggested_gpu_layers = max(0, min(num_layers, int(math.floor(fit_budget_GiB / per_layer_GiB))))

    return LLMEstimate(
        weights_GiB=weights_GiB,
        kv_GiB=kv_GiB,
        activations_GiB=activations_GiB,
        runtime_overhead_GiB=runtime_overhead_GiB,
        total_vram_GiB=total_vram_GiB,
        available_vram_GiB=available_vram_GiB,
        headroom_GiB=headroom_GiB,
        utilization=utilization,
        oom_risk=oom_risk,
        kv_bytes=kv_bytes,
        active_weight_plus_kv_GB=active_weight_plus_kv_GB,
        bw_tok_s=bw_tok_s,
        compute_tok_s=compute_tok_s,
        est_tok_s=est_tok_s,
        per_seq_tok_s=per_seq_tok_s,
        bottleneck=bottleneck,
        arithmetic_intensity=arithmetic_intensity,
        ridge_point=ridge_point,
        suggested_gpu_layers=suggested_gpu_layers,
        max_layers=num_layers,
    )


def calculate_diffusion_vram(
    *,
    dit_unet_params_B: float,
    text_encoders_GiB: float,
    vae_GiB: float,
    gpu_vram_GiB: float,
    os_reserve_GiB: float = 0.5,
    quant: str = "FP16",
    width: int = 1024,
    height: int = 1024,
    frames: int = 1,
    batch_size: int = 1,
    tiled_vae: bool = False,
    offload_text_encoder: bool = False,
    runtime_overhead_GiB: float = DEFAULT_RUNTIME_OVERHEAD_GIB,
) -> DiffusionEstimate:
    if dit_unet_params_B <= 0 or width <= 0 or height <= 0 or batch_size <= 0:
        raise ValueError("Diffusion dimensions and parameters must be positive.")

    bpw = resolve_bpw(quant)
    dit_unet_GiB = (dit_unet_params_B * 1e9 * bpw) / (8.0 * GIB_BYTES)

    h_lat = height / 8.0
    w_lat = width / 8.0
    t_lat = 1 if frames <= 1 else max(1, math.ceil(frames / 4))
    tile_factor = 0.35 if tiled_vae else 1.0

    latent_activations_GiB = (
        batch_size * t_lat * h_lat * w_lat * 16.0 * 2.0 * 12.0 * tile_factor
    ) / GIB_BYTES

    text_enc_used = 0.0 if offload_text_encoder else text_encoders_GiB
    total_vram_GiB = dit_unet_GiB + text_enc_used + vae_GiB + latent_activations_GiB + runtime_overhead_GiB
    available_vram_GiB = max(0.1, gpu_vram_GiB - os_reserve_GiB)
    headroom_GiB = available_vram_GiB - total_vram_GiB
    utilization = total_vram_GiB / available_vram_GiB
    oom_risk = classify_oom_risk(utilization)

    return DiffusionEstimate(
        dit_unet_GiB=dit_unet_GiB,
        text_encoders_GiB=text_enc_used,
        vae_GiB=vae_GiB,
        latent_activations_GiB=latent_activations_GiB,
        runtime_overhead_GiB=runtime_overhead_GiB,
        total_vram_GiB=total_vram_GiB,
        available_vram_GiB=available_vram_GiB,
        headroom_GiB=headroom_GiB,
        utilization=utilization,
        oom_risk=oom_risk,
        h_lat=h_lat,
        w_lat=w_lat,
        t_lat=t_lat,
        tile_factor=tile_factor,
    )


def find_max_context_length(
    *,
    total_params_B: float,
    active_params_B: float,
    num_layers: int,
    num_kv_heads: int,
    head_dim: int,
    hidden_dim: int,
    gpu_vram_GiB: float,
    memory_bandwidth_GBps: float,
    peak_fp16_tflops: float,
    os_reserve_GiB: float = 0.5,
    quant: str = "Q4_K_M",
    kv_quant: str = "fp16",
    batch_size: int = 1,
    max_model_ctx: int = 131072,
    runtime_overhead_GiB: float = DEFAULT_RUNTIME_OVERHEAD_GIB,
    target_utilization: float = 0.95,
) -> int:
    """Binary search the largest context length fitting within target_utilization."""
    low = 128
    high = max_model_ctx
    best = 0

    while low <= high:
        mid = (low + high) // 2
        est = calculate_llm_vram(
            total_params_B=total_params_B,
            active_params_B=active_params_B,
            num_layers=num_layers,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            hidden_dim=hidden_dim,
            gpu_vram_GiB=gpu_vram_GiB,
            memory_bandwidth_GBps=memory_bandwidth_GBps,
            peak_fp16_tflops=peak_fp16_tflops,
            os_reserve_GiB=os_reserve_GiB,
            quant=quant,
            kv_quant=kv_quant,
            ctx_len=mid,
            batch_size=batch_size,
            runtime_overhead_GiB=runtime_overhead_GiB,
        )
        if est.utilization <= target_utilization:
            best = mid
            low = mid + 1
        else:
            high = mid - 1

    return best
