"""Unit tests and cross-runtime parity checks for vram_architect."""

from __future__ import annotations

import json
import math
import pytest

from vram_architect.calculator import (
    BPW_MAP,
    GIB_BYTES,
    KV_BYTES_PER_ELEM,
    calculate_diffusion_vram,
    calculate_llm_vram,
    classify_oom_risk,
    find_max_context_length,
)
from vram_architect.cli import main as cli_main
from vram_architect.commands import generate_all_commands
from vram_architect.presets import DIFFUSION_PRESETS, GPU_PRESETS, LLM_PRESETS


def test_oom_risk_boundaries() -> None:
    assert classify_oom_risk(0.50) == "SAFE"
    assert classify_oom_risk(0.80) == "SAFE"
    assert classify_oom_risk(0.80001) == "TIGHT"
    assert classify_oom_risk(0.95) == "TIGHT"
    assert classify_oom_risk(0.95001) == "CRITICAL"
    assert classify_oom_risk(1.00) == "CRITICAL"
    assert classify_oom_risk(1.00001) == "OOM"


def test_llm_exact_formula_rtx4060_llama8b() -> None:
    gpu = GPU_PRESETS["rtx-4060-8g"]
    model = LLM_PRESETS["llama-3.1-8b"]
    est = calculate_llm_vram(
        total_params_B=model.total_params_B,
        active_params_B=model.active_params_B,
        num_layers=model.num_layers,
        num_kv_heads=model.num_kv_heads,
        head_dim=model.head_dim,
        hidden_dim=model.hidden_dim,
        gpu_vram_GiB=gpu.vram_GiB,
        memory_bandwidth_GBps=gpu.memory_bandwidth_GBps,
        peak_fp16_tflops=gpu.peak_fp16_tflops,
        os_reserve_GiB=gpu.os_reserve_GiB,
        quant="Q4_K_M",
        kv_quant="fp16",
        ctx_len=8192,
        batch_size=1,
    )

    expected_weights = (8.03 * 1e9 * 4.85) / (8.0 * GIB_BYTES)
    expected_kv = (2 * 32 * 8 * 128 * 8192 * 1 * 2.0) / GIB_BYTES
    expected_act = (1 * 512 * 4096 * 6.0 * 2.0) / GIB_BYTES
    expected_total = expected_weights + expected_kv + expected_act + 0.45

    assert math.isclose(est.weights_GiB, expected_weights, rel_tol=1e-12)
    assert math.isclose(est.kv_GiB, expected_kv, rel_tol=1e-12)
    assert math.isclose(est.activations_GiB, expected_act, rel_tol=1e-12)
    assert math.isclose(est.total_vram_GiB, expected_total, rel_tol=1e-12)
    assert math.isclose(est.available_vram_GiB, 7.5, rel_tol=1e-12)
    assert est.oom_risk == "TIGHT"
    assert est.bottleneck == "memory-bandwidth"
    assert est.suggested_gpu_layers == 32


def test_gqa_reduces_kv_cache_proportionally() -> None:
    gqa = calculate_llm_vram(
        total_params_B=8.0,
        active_params_B=8.0,
        num_layers=32,
        num_kv_heads=8,
        head_dim=128,
        hidden_dim=4096,
        gpu_vram_GiB=24.0,
        memory_bandwidth_GBps=1008.0,
        peak_fp16_tflops=82.6,
        ctx_len=16384,
    )
    mha = calculate_llm_vram(
        total_params_B=8.0,
        active_params_B=8.0,
        num_layers=32,
        num_kv_heads=32,
        head_dim=128,
        hidden_dim=4096,
        gpu_vram_GiB=24.0,
        memory_bandwidth_GBps=1008.0,
        peak_fp16_tflops=82.6,
        ctx_len=16384,
    )
    assert math.isclose(mha.kv_GiB / gqa.kv_GiB, 4.0, rel_tol=1e-9)


def test_moe_active_params_vs_total_params_roofline() -> None:
    gpu = GPU_PRESETS["rtx-4090-24g"]
    mixtral = LLM_PRESETS["mixtral-8x7b"]
    est = calculate_llm_vram(
        total_params_B=mixtral.total_params_B,
        active_params_B=mixtral.active_params_B,
        num_layers=mixtral.num_layers,
        num_kv_heads=mixtral.num_kv_heads,
        head_dim=mixtral.head_dim,
        hidden_dim=mixtral.hidden_dim,
        gpu_vram_GiB=gpu.vram_GiB,
        memory_bandwidth_GBps=gpu.memory_bandwidth_GBps,
        peak_fp16_tflops=gpu.peak_fp16_tflops,
        os_reserve_GiB=gpu.os_reserve_GiB,
        quant="Q4_K_M",
        kv_quant="q8_0",
        ctx_len=8192,
    )
    # Weights must reflect total_params_B (46.7B), so it OOMs a 24GB GPU
    assert est.weights_GiB > 25.0
    assert est.oom_risk == "OOM"
    assert est.suggested_gpu_layers < mixtral.num_layers
    # Roofline bandwidth bytes use active_params_B (12.9B), not 46.7B
    assert est.active_weight_plus_kv_GB < 10.0


def test_diffusion_tiled_vae_and_text_offload() -> None:
    gpu = GPU_PRESETS["rtx-4070-ti-super-16g"]
    flux = DIFFUSION_PRESETS["flux-1-dev"]

    full = calculate_diffusion_vram(
        dit_unet_params_B=flux.dit_unet_params_B,
        text_encoders_GiB=flux.text_encoders_GiB,
        vae_GiB=flux.vae_GiB,
        gpu_vram_GiB=gpu.vram_GiB,
        os_reserve_GiB=gpu.os_reserve_GiB,
        quant="FP8",
        width=1024,
        height=1024,
        frames=1,
        batch_size=1,
        tiled_vae=False,
        offload_text_encoder=False,
    )
    offloaded = calculate_diffusion_vram(
        dit_unet_params_B=flux.dit_unet_params_B,
        text_encoders_GiB=flux.text_encoders_GiB,
        vae_GiB=flux.vae_GiB,
        gpu_vram_GiB=gpu.vram_GiB,
        os_reserve_GiB=gpu.os_reserve_GiB,
        quant="FP8",
        width=1024,
        height=1024,
        frames=1,
        batch_size=1,
        tiled_vae=True,
        offload_text_encoder=True,
    )
    assert full.oom_risk == "OOM"
    assert offloaded.text_encoders_GiB == 0.0
    assert math.isclose(offloaded.latent_activations_GiB / full.latent_activations_GiB, 0.35, rel_tol=1e-9)
    assert offloaded.oom_risk in ("SAFE", "TIGHT")


def test_video_diffusion_temporal_latents() -> None:
    wan = DIFFUSION_PRESETS["wan-2.1-14b"]
    gpu = GPU_PRESETS["a100-80g"]
    est = calculate_diffusion_vram(
        dit_unet_params_B=wan.dit_unet_params_B,
        text_encoders_GiB=wan.text_encoders_GiB,
        vae_GiB=wan.vae_GiB,
        gpu_vram_GiB=gpu.vram_GiB,
        os_reserve_GiB=gpu.os_reserve_GiB,
        quant="BF16",
        width=832,
        height=480,
        frames=81,
        batch_size=1,
    )
    assert est.t_lat == math.ceil(81 / 4)
    assert est.h_lat == 480 / 8.0
    assert est.w_lat == 832 / 8.0


def test_multi_batch_roofline_scaling_and_cap() -> None:
    gpu = GPU_PRESETS["rtx-4090-24g"]
    qwen = LLM_PRESETS["qwen-2.5-7b"]
    b1 = calculate_llm_vram(
        total_params_B=qwen.total_params_B,
        active_params_B=qwen.active_params_B,
        num_layers=qwen.num_layers,
        num_kv_heads=qwen.num_kv_heads,
        head_dim=qwen.head_dim,
        hidden_dim=qwen.hidden_dim,
        gpu_vram_GiB=gpu.vram_GiB,
        memory_bandwidth_GBps=gpu.memory_bandwidth_GBps,
        peak_fp16_tflops=gpu.peak_fp16_tflops,
        os_reserve_GiB=gpu.os_reserve_GiB,
        quant="Q4_K_M",
        kv_quant="fp16",
        ctx_len=4096,
        batch_size=1,
    )
    b64 = calculate_llm_vram(
        total_params_B=qwen.total_params_B,
        active_params_B=qwen.active_params_B,
        num_layers=qwen.num_layers,
        num_kv_heads=qwen.num_kv_heads,
        head_dim=qwen.head_dim,
        hidden_dim=qwen.hidden_dim,
        gpu_vram_GiB=gpu.vram_GiB,
        memory_bandwidth_GBps=gpu.memory_bandwidth_GBps,
        peak_fp16_tflops=gpu.peak_fp16_tflops,
        os_reserve_GiB=gpu.os_reserve_GiB,
        quant="Q4_K_M",
        kv_quant="fp16",
        ctx_len=4096,
        batch_size=64,
    )
    assert b64.est_tok_s > b1.est_tok_s
    assert b64.est_tok_s <= b64.compute_tok_s
    assert b64.bottleneck == "compute"


def test_find_max_context_length_binary_search() -> None:
    gpu = GPU_PRESETS["rtx-4060-8g"]
    model = LLM_PRESETS["llama-3.1-8b"]
    max_ctx = find_max_context_length(
        total_params_B=model.total_params_B,
        active_params_B=model.active_params_B,
        num_layers=model.num_layers,
        num_kv_heads=model.num_kv_heads,
        head_dim=model.head_dim,
        hidden_dim=model.hidden_dim,
        gpu_vram_GiB=gpu.vram_GiB,
        memory_bandwidth_GBps=gpu.memory_bandwidth_GBps,
        peak_fp16_tflops=gpu.peak_fp16_tflops,
        os_reserve_GiB=gpu.os_reserve_GiB,
        quant="Q4_K_M",
        kv_quant="q8_0",
        max_model_ctx=model.max_context,
    )
    assert max_ctx > 8192
    at_max = calculate_llm_vram(
        total_params_B=model.total_params_B,
        active_params_B=model.active_params_B,
        num_layers=model.num_layers,
        num_kv_heads=model.num_kv_heads,
        head_dim=model.head_dim,
        hidden_dim=model.hidden_dim,
        gpu_vram_GiB=gpu.vram_GiB,
        memory_bandwidth_GBps=gpu.memory_bandwidth_GBps,
        peak_fp16_tflops=gpu.peak_fp16_tflops,
        os_reserve_GiB=gpu.os_reserve_GiB,
        quant="Q4_K_M",
        kv_quant="q8_0",
        ctx_len=max_ctx,
    )
    assert at_max.utilization <= 0.95


def test_command_generators_and_cli_json(capsys: pytest.CaptureFixture[str]) -> None:
    gpu = GPU_PRESETS["rtx-4090-24g"]
    model = LLM_PRESETS["qwen-2.5-14b"]
    est = calculate_llm_vram(
        total_params_B=model.total_params_B,
        active_params_B=model.active_params_B,
        num_layers=model.num_layers,
        num_kv_heads=model.num_kv_heads,
        head_dim=model.head_dim,
        hidden_dim=model.hidden_dim,
        gpu_vram_GiB=gpu.vram_GiB,
        memory_bandwidth_GBps=gpu.memory_bandwidth_GBps,
        peak_fp16_tflops=gpu.peak_fp16_tflops,
        os_reserve_GiB=gpu.os_reserve_GiB,
        quant="Q4_K_M",
        kv_quant="q8_0",
        ctx_len=16384,
    )
    cmds = generate_all_commands(model, est, ctx_len=16384, kv_quant="q8_0")
    assert "OLLAMA_KV_CACHE_TYPE=q8_0" in cmds["ollama"]
    assert "OLLAMA_FLASH_ATTENTION=1" in cmds["ollama"]
    assert "--cache-type-k q8_0 --cache-type-v q8_0 -fa" in cmds["llama_cpp"]
    assert "--max-model-len 16384" in cmds["vllm"]

    rc = cli_main(["plan", "--gpu", "rtx-4090-24g", "--model", "qwen-2.5-14b", "--ctx", "16384", "--json"])
    assert rc == 0
    captured = capsys.readouterr()
    parsed = json.loads(captured.out)
    assert parsed["estimate"]["oom_risk"] == "SAFE"
    assert len(BPW_MAP) == 10
    assert len(KV_BYTES_PER_ELEM) == 5
