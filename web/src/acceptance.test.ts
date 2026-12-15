import { describe, expect, it } from "vitest";
import {
  DIFFUSION_PRESETS,
  GPU_PRESETS,
  LLM_PRESETS,
  calculateDiffusionVram,
  calculateLlmVram,
  classifyOomRisk,
  generateRuntimeCommands,
} from "./engine";

describe("vram-architect black-box acceptance & Python parity", () => {
  it("matches Python reference values within 1e-6 for GQA, roofline, and OOM", () => {
    const gpu = GPU_PRESETS["rtx-4090-24g"];
    const llama8b = LLM_PRESETS["llama-3.1-8b"];
    const b1 = calculateLlmVram({
      total_params_B: llama8b.total_params_B,
      active_params_B: llama8b.active_params_B,
      num_layers: llama8b.num_layers,
      num_kv_heads: llama8b.num_kv_heads,
      head_dim: llama8b.head_dim,
      hidden_dim: llama8b.hidden_dim,
      gpu_vram_GiB: gpu.vram_GiB,
      memory_bandwidth_GBps: gpu.memory_bandwidth_GBps,
      peak_fp16_tflops: gpu.peak_fp16_tflops,
      os_reserve_GiB: gpu.os_reserve_GiB,
      quant: "Q4_K_M",
      kv_quant: "fp16",
      ctx_len: 8192,
      batch_size: 1,
    });

    expect(b1.bottleneck).toBe("memory-bandwidth");
    expect(Math.abs(b1.weights_GiB - 4.533852916210889)).toBeLessThan(1e-6);
    expect(Math.abs(b1.kv_GiB - 1.0)).toBeLessThan(1e-6);
    expect(Math.abs(b1.total_vram_GiB - 6.007290416210889)).toBeLessThan(1e-6);
    expect(Math.abs(b1.est_tok_s - 135.71349573999075)).toBeLessThan(1e-6);

    const b64 = calculateLlmVram({
      total_params_B: llama8b.total_params_B,
      active_params_B: llama8b.active_params_B,
      num_layers: llama8b.num_layers,
      num_kv_heads: llama8b.num_kv_heads,
      head_dim: llama8b.head_dim,
      hidden_dim: llama8b.hidden_dim,
      gpu_vram_GiB: gpu.vram_GiB,
      memory_bandwidth_GBps: gpu.memory_bandwidth_GBps,
      peak_fp16_tflops: gpu.peak_fp16_tflops,
      os_reserve_GiB: gpu.os_reserve_GiB,
      quant: "Q4_K_M",
      kv_quant: "fp16",
      ctx_len: 2048,
      batch_size: 64,
    });
    expect(b64.bottleneck).toBe("compute");
    expect(b64.est_tok_s).toBeLessThanOrEqual(b64.compute_tok_s);
  });

  it("enforces exact 0.80 / 0.95 / 1.00 OOM thresholds end-to-end", () => {
    const probe = calculateLlmVram({
      total_params_B: 7.62,
      active_params_B: 7.62,
      num_layers: 28,
      num_kv_heads: 4,
      head_dim: 128,
      hidden_dim: 3584,
      gpu_vram_GiB: 24.0,
      memory_bandwidth_GBps: 1008.0,
      peak_fp16_tflops: 82.6,
      os_reserve_GiB: 0.5,
      quant: "Q4_K_M",
      kv_quant: "fp16",
      ctx_len: 4096,
    });
    const total = probe.total_vram_GiB;
    const cases: Array<[number, string]> = [
      [total / 0.8 + 0.5, "SAFE"],
      [total / 0.8005 + 0.5, "TIGHT"],
      [total / 0.95 + 0.5, "TIGHT"],
      [total / 0.9505 + 0.5, "CRITICAL"],
      [total / 1.0 + 0.5, "CRITICAL"],
      [total / 1.0005 + 0.5, "OOM"],
    ];

    for (const [vram, expected] of cases) {
      const est = calculateLlmVram({
        total_params_B: 7.62,
        active_params_B: 7.62,
        num_layers: 28,
        num_kv_heads: 4,
        head_dim: 128,
        hidden_dim: 3584,
        gpu_vram_GiB: vram,
        memory_bandwidth_GBps: 1008.0,
        peak_fp16_tflops: 82.6,
        os_reserve_GiB: 0.5,
        quant: "Q4_K_M",
        kv_quant: "fp16",
        ctx_len: 4096,
      });
      expect(est.oom_risk).toBe(expected);
      expect(classifyOomRisk(est.utilization)).toBe(expected);
    }
  });

  it("validates diffusion tiled vs non-tiled VAE and all runtime command generators", () => {
    const wan = DIFFUSION_PRESETS["wan-2.1-14b"];
    const a100 = GPU_PRESETS["a100-40g"];
    const untiled = calculateDiffusionVram({
      dit_unet_params_B: wan.dit_unet_params_B,
      text_encoders_GiB: wan.text_encoders_GiB,
      vae_GiB: wan.vae_GiB,
      gpu_vram_GiB: a100.vram_GiB,
      os_reserve_GiB: a100.os_reserve_GiB,
      quant: "FP8",
      width: 832,
      height: 480,
      frames: 81,
      tiled_vae: false,
    });
    const tiled = calculateDiffusionVram({
      dit_unet_params_B: wan.dit_unet_params_B,
      text_encoders_GiB: wan.text_encoders_GiB,
      vae_GiB: wan.vae_GiB,
      gpu_vram_GiB: a100.vram_GiB,
      os_reserve_GiB: a100.os_reserve_GiB,
      quant: "FP8",
      width: 832,
      height: 480,
      frames: 81,
      tiled_vae: true,
    });
    expect(tiled.tile_factor).toBe(0.35);
    expect(tiled.latent_activations_GiB / untiled.latent_activations_GiB).toBeCloseTo(0.35, 9);

    const gemma = LLM_PRESETS["gemma-2-9b"];
    const rtx4070 = GPU_PRESETS["rtx-4070-12g"];
    const est = calculateLlmVram({
      total_params_B: gemma.total_params_B,
      active_params_B: gemma.active_params_B,
      num_layers: gemma.num_layers,
      num_kv_heads: gemma.num_kv_heads,
      head_dim: gemma.head_dim,
      hidden_dim: gemma.hidden_dim,
      gpu_vram_GiB: rtx4070.vram_GiB,
      memory_bandwidth_GBps: rtx4070.memory_bandwidth_GBps,
      peak_fp16_tflops: rtx4070.peak_fp16_tflops,
      os_reserve_GiB: rtx4070.os_reserve_GiB,
      quant: "Q4_K_M",
      kv_quant: "fp8",
      ctx_len: 4096,
      batch_size: 2,
    });
    const cmds = generateRuntimeCommands(gemma, est, 4096, "fp8", 2, false);
    expect(cmds.ollama).toContain("OLLAMA_FLASH_ATTENTION=0");
    expect(cmds.ollama).toContain("OLLAMA_KV_CACHE_TYPE=q8_0");
    expect(cmds.llama_cpp).not.toContain("-fa");
    expect(cmds.vllm).toContain("--kv-cache-dtype fp8");
    expect(cmds.vllm).toContain("--max-num-seqs 2");
  });
});
