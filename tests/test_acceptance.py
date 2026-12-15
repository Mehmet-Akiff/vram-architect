"""Black-box acceptance tests for vram-architect Python core & CLI."""

from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path

import pytest

from vram_architect import (
    DIFFUSION_PRESETS,
    GPU_PRESETS,
    LLM_PRESETS,
    calculate_diffusion_vram,
    calculate_llm_vram,
    classify_oom_risk,
    find_max_context_length,
    generate_all_commands,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_gqa_mqa_kv_cache_scaling_and_quantization() -> None:
    base_kwargs = dict(
        total_params_B=8.03,
        active_params_B=8.03,
        num_layers=32,
        head_dim=128,
        hidden_dim=4096,
        gpu_vram_GiB=80.0,
        memory_bandwidth_GBps=2039.0,
        peak_fp16_tflops=312.0,
        os_reserve_GiB=0.0,
        quant="Q4_K_M",
        ctx_len=16384,
        batch_size=2,
    )
    mqa = calculate_llm_vram(**base_kwargs, num_kv_heads=1, kv_quant="fp16")
    gqa = calculate_llm_vram(**base_kwargs, num_kv_heads=8, kv_quant="fp16")
    mha = calculate_llm_vram(**base_kwargs, num_kv_heads=32, kv_quant="fp16")
    gqa_fp8 = calculate_llm_vram(**base_kwargs, num_kv_heads=8, kv_quant="fp8")
    gqa_q4 = calculate_llm_vram(**base_kwargs, num_kv_heads=8, kv_quant="q4_0")

    assert math.isclose(gqa.kv_GiB / mqa.kv_GiB, 8.0, rel_tol=1e-9)
    assert math.isclose(mha.kv_GiB / gqa.kv_GiB, 4.0, rel_tol=1e-9)
    assert math.isclose(gqa_fp8.kv_GiB / gqa.kv_GiB, 0.5, rel_tol=1e-9)
    assert math.isclose(gqa_q4.kv_GiB / gqa.kv_GiB, 0.5625 / 2.0, rel_tol=1e-9)


def test_oom_threshold_boundaries_end_to_end() -> None:
    # Probe OOM classification directly via calculate_llm_vram utilization boundaries
    probe = calculate_llm_vram(
        total_params_B=7.62,
        active_params_B=7.62,
        num_layers=28,
        num_kv_heads=4,
        head_dim=128,
        hidden_dim=3584,
        gpu_vram_GiB=24.0,
        memory_bandwidth_GBps=1008.0,
        peak_fp16_tflops=82.6,
        os_reserve_GiB=0.5,
        quant="Q4_K_M",
        kv_quant="fp16",
        ctx_len=4096,
    )
    total = probe.total_vram_GiB

    cases = [
        (total / 0.80 + 0.5, "SAFE"),
        (total / 0.8005 + 0.5, "TIGHT"),
        (total / 0.95 + 0.5, "TIGHT"),
        (total / 0.9505 + 0.5, "CRITICAL"),
        (total / 1.00 + 0.5, "CRITICAL"),
        (total / 1.0005 + 0.5, "OOM"),
    ]
    for gpu_vram, expected_risk in cases:
        est = calculate_llm_vram(
            total_params_B=7.62,
            active_params_B=7.62,
            num_layers=28,
            num_kv_heads=4,
            head_dim=128,
            hidden_dim=3584,
            gpu_vram_GiB=gpu_vram,
            memory_bandwidth_GBps=1008.0,
            peak_fp16_tflops=82.6,
            os_reserve_GiB=0.5,
            quant="Q4_K_M",
            kv_quant="fp16",
            ctx_len=4096,
        )
        assert est.oom_risk == expected_risk
        assert classify_oom_risk(est.utilization) == expected_risk


def test_diffusion_tiled_vs_nontiled_vae_and_video_latents() -> None:
    wan = DIFFUSION_PRESETS["wan-2.1-14b"]
    gpu = GPU_PRESETS["a100-40g"]
    untiled = calculate_diffusion_vram(
        dit_unet_params_B=wan.dit_unet_params_B,
        text_encoders_GiB=wan.text_encoders_GiB,
        vae_GiB=wan.vae_GiB,
        gpu_vram_GiB=gpu.vram_GiB,
        os_reserve_GiB=gpu.os_reserve_GiB,
        quant="FP8",
        width=832,
        height=480,
        frames=81,
        batch_size=1,
        tiled_vae=False,
    )
    tiled = calculate_diffusion_vram(
        dit_unet_params_B=wan.dit_unet_params_B,
        text_encoders_GiB=wan.text_encoders_GiB,
        vae_GiB=wan.vae_GiB,
        gpu_vram_GiB=gpu.vram_GiB,
        os_reserve_GiB=gpu.os_reserve_GiB,
        quant="FP8",
        width=832,
        height=480,
        frames=81,
        batch_size=1,
        tiled_vae=True,
    )
    assert untiled.tile_factor == 1.0
    assert tiled.tile_factor == 0.35
    assert math.isclose(tiled.latent_activations_GiB / untiled.latent_activations_GiB, 0.35, rel_tol=1e-9)
    assert tiled.total_vram_GiB < untiled.total_vram_GiB


def test_roofline_bottleneck_transitions_and_parity_reference_values() -> None:
    # Deterministic reference values verified 1:1 against web/src/engine.ts
    gpu = GPU_PRESETS["rtx-4090-24g"]
    llama8b = LLM_PRESETS["llama-3.1-8b"]
    b1 = calculate_llm_vram(
        total_params_B=llama8b.total_params_B,
        active_params_B=llama8b.active_params_B,
        num_layers=llama8b.num_layers,
        num_kv_heads=llama8b.num_kv_heads,
        head_dim=llama8b.head_dim,
        hidden_dim=llama8b.hidden_dim,
        gpu_vram_GiB=gpu.vram_GiB,
        memory_bandwidth_GBps=gpu.memory_bandwidth_GBps,
        peak_fp16_tflops=gpu.peak_fp16_tflops,
        os_reserve_GiB=gpu.os_reserve_GiB,
        quant="Q4_K_M",
        kv_quant="fp16",
        ctx_len=8192,
        batch_size=1,
    )
    assert b1.bottleneck == "memory-bandwidth"
    assert math.isclose(b1.weights_GiB, 4.533852916210889, abs_tol=1e-9)
    assert math.isclose(b1.kv_GiB, 1.0, abs_tol=1e-9)
    assert math.isclose(b1.total_vram_GiB, 6.007290416210889, abs_tol=1e-9)
    assert math.isclose(b1.est_tok_s, 135.71349573999075, abs_tol=1e-6)

    # Large batch on same GPU saturates compute roofline
    b64 = calculate_llm_vram(
        total_params_B=llama8b.total_params_B,
        active_params_B=llama8b.active_params_B,
        num_layers=llama8b.num_layers,
        num_kv_heads=llama8b.num_kv_heads,
        head_dim=llama8b.head_dim,
        hidden_dim=llama8b.hidden_dim,
        gpu_vram_GiB=gpu.vram_GiB,
        memory_bandwidth_GBps=gpu.memory_bandwidth_GBps,
        peak_fp16_tflops=gpu.peak_fp16_tflops,
        os_reserve_GiB=gpu.os_reserve_GiB,
        quant="Q4_K_M",
        kv_quant="fp16",
        ctx_len=2048,
        batch_size=64,
    )
    assert b64.bottleneck == "compute"
    assert b64.est_tok_s <= b64.compute_tok_s


def test_cli_end_to_end_commands_and_runtime_flags() -> None:
    # 1. LLM plan JSON + ollama/llama.cpp/vLLM command outputs
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "vram_architect.cli",
            "plan",
            "--mode",
            "llm",
            "--gpu",
            "rtx-4070-12g",
            "--model",
            "gemma-2-9b",
            "--quant",
            "Q4_K_M",
            "--kv-quant",
            "q8_0",
            "--ctx",
            "4096",
            "--batch",
            "2",
            "--json",
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    payload = json.loads(proc.stdout)
    cmds = payload["commands"]
    assert "OLLAMA_KV_CACHE_TYPE=q8_0" in cmds["ollama"]
    assert "OLLAMA_FLASH_ATTENTION=1" in cmds["ollama"]
    assert "num_ctx 4096" in cmds["ollama"]
    assert "llama-server" in cmds["llama_cpp"]
    assert "--cache-type-k q8_0 --cache-type-v q8_0 -fa" in cmds["llama_cpp"]
    assert "vllm serve google/gemma-2-9b-it" in cmds["vllm"]
    assert "--max-model-len 4096" in cmds["vllm"]
    assert "--max-num-seqs 2" in cmds["vllm"]

    # 2. Diffusion plan JSON
    diff_proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "vram_architect.cli",
            "plan",
            "--mode",
            "diffusion",
            "--gpu",
            "rtx-4070-ti-super-16g",
            "--model",
            "flux-1-dev",
            "--quant",
            "FP8",
            "--tiled-vae",
            "--offload-text-encoder",
            "--json",
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    diff_data = json.loads(diff_proc.stdout)
    assert diff_data["mode"] == "diffusion"
    assert diff_data["estimate"]["tile_factor"] == 0.35
    assert diff_data["estimate"]["text_encoders_GiB"] == 0.0

    # 3. max-ctx and presets subcommands
    ctx_proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "vram_architect.cli",
            "max-ctx",
            "--gpu",
            "rtx-4060-8g",
            "--model",
            "llama-3.1-8b",
            "--json",
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    assert json.loads(ctx_proc.stdout)["max_ctx"] > 0

    presets_proc = subprocess.run(
        [sys.executable, "-m", "vram_architect.cli", "presets"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    presets_data = json.loads(presets_proc.stdout)
    assert set(presets_data.keys()) == {"gpus", "llms", "diffusion"}

    # 4. Unknown preset returns non-zero exit code 2
    bad_proc = subprocess.run(
        [sys.executable, "-m", "vram_architect.cli", "plan", "--model", "does-not-exist"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
    )
    assert bad_proc.returncode == 2


def test_self_contained_web_assets_no_cdn() -> None:
    index_html = (REPO_ROOT / "index.html").read_text(encoding="utf-8")
    assert "http://" not in index_html
    assert "https://" not in index_html
    assert find_max_context_length(
        total_params_B=8.03,
        active_params_B=8.03,
        num_layers=32,
        num_kv_heads=8,
        head_dim=128,
        hidden_dim=4096,
        gpu_vram_GiB=8.0,
        memory_bandwidth_GBps=272.0,
        peak_fp16_tflops=15.1,
    ) > 0
    _ = generate_all_commands(
        LLM_PRESETS["llama-3.1-8b"],
        calculate_llm_vram(
            total_params_B=8.03,
            active_params_B=8.03,
            num_layers=32,
            num_kv_heads=8,
            head_dim=128,
            hidden_dim=4096,
            gpu_vram_GiB=24.0,
            memory_bandwidth_GBps=1008.0,
            peak_fp16_tflops=82.6,
        ),
        ctx_len=8192,
        kv_quant="fp8",
    )
