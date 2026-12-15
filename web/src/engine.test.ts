import { describe, expect, it } from "vitest";
import {
  BPW_MAP,
  DIFFUSION_PRESETS,
  GIB_BYTES,
  GPU_PRESETS,
  KV_BYTES_PER_ELEM,
  LLM_PRESETS,
  calculateDiffusionVram,
  calculateLlmVram,
  classifyOomRisk,
  findMaxContextLength,
  generateRuntimeCommands,
} from "./engine";

describe("vram-architect pure TS engine", () => {
  it("classifies OOM risk thresholds accurately", () => {
    expect(classifyOomRisk(0.8)).toBe("SAFE");
    expect(classifyOomRisk(0.80001)).toBe("TIGHT");
    expect(classifyOomRisk(0.95)).toBe("TIGHT");
    expect(classifyOomRisk(0.95001)).toBe("CRITICAL");
    expect(classifyOomRisk(1.0)).toBe("CRITICAL");
    expect(classifyOomRisk(1.00001)).toBe("OOM");
  });

  it("matches exact Python formulas for Llama 3.1 8B on RTX 4060", () => {
    const gpu = GPU_PRESETS["rtx-4060-8g"];
    const model = LLM_PRESETS["llama-3.1-8b"];
    const est = calculateLlmVram({
      total_params_B: model.total_params_B,
      active_params_B: model.active_params_B,
      num_layers: model.num_layers,
      num_kv_heads: model.num_kv_heads,
      head_dim: model.head_dim,
      hidden_dim: model.hidden_dim,
      gpu_vram_GiB: gpu.vram_GiB,
      memory_bandwidth_GBps: gpu.memory_bandwidth_GBps,
      peak_fp16_tflops: gpu.peak_fp16_tflops,
      os_reserve_GiB: gpu.os_reserve_GiB,
      quant: "Q4_K_M",
      kv_quant: "fp16",
      ctx_len: 8192,
      batch_size: 1,
    });

    const expectedWeights = (8.03 * 1e9 * 4.85) / (8 * GIB_BYTES);
    const expectedKv = (2 * 32 * 8 * 128 * 8192 * 2.0) / GIB_BYTES;
    const expectedAct = (1 * 512 * 4096 * 6 * 2) / GIB_BYTES;
    const expectedTotal = expectedWeights + expectedKv + expectedAct + 0.45;

    expect(Math.abs(est.weights_GiB - expectedWeights)).toBeLessThan(1e-9);
    expect(Math.abs(est.kv_GiB - expectedKv)).toBeLessThan(1e-9);
    expect(Math.abs(est.activations_GiB - expectedAct)).toBeLessThan(1e-9);
    expect(Math.abs(est.total_vram_GiB - expectedTotal)).toBeLessThan(1e-9);
    expect(est.oom_risk).toBe("TIGHT");
    expect(est.bottleneck).toBe("memory-bandwidth");
  });

  it("handles MoE active parameters vs total weights correctly", () => {
    const gpu = GPU_PRESETS["rtx-4090-24g"];
    const mixtral = LLM_PRESETS["mixtral-8x7b"];
    const est = calculateLlmVram({
      total_params_B: mixtral.total_params_B,
      active_params_B: mixtral.active_params_B,
      num_layers: mixtral.num_layers,
      num_kv_heads: mixtral.num_kv_heads,
      head_dim: mixtral.head_dim,
      hidden_dim: mixtral.hidden_dim,
      gpu_vram_GiB: gpu.vram_GiB,
      memory_bandwidth_GBps: gpu.memory_bandwidth_GBps,
      peak_fp16_tflops: gpu.peak_fp16_tflops,
      os_reserve_GiB: gpu.os_reserve_GiB,
      quant: "Q4_K_M",
      kv_quant: "q8_0",
      ctx_len: 8192,
    });

    expect(est.weights_GiB).toBeGreaterThan(25.0);
    expect(est.oom_risk).toBe("OOM");
    expect(est.active_weight_plus_kv_GB).toBeLessThan(10.0);
    expect(est.suggested_gpu_layers).toBeLessThan(mixtral.num_layers);
  });

  it("computes Diffusion tiled VAE and text encoder offload accurately", () => {
    const gpu = GPU_PRESETS["rtx-4070-ti-super-16g"];
    const flux = DIFFUSION_PRESETS["flux-1-dev"];

    const full = calculateDiffusionVram({
      dit_unet_params_B: flux.dit_unet_params_B,
      text_encoders_GiB: flux.text_encoders_GiB,
      vae_GiB: flux.vae_GiB,
      gpu_vram_GiB: gpu.vram_GiB,
      os_reserve_GiB: gpu.os_reserve_GiB,
      quant: "FP8",
      width: 1024,
      height: 1024,
      frames: 1,
      tiled_vae: false,
      offload_text_encoder: false,
    });

    const offloaded = calculateDiffusionVram({
      dit_unet_params_B: flux.dit_unet_params_B,
      text_encoders_GiB: flux.text_encoders_GiB,
      vae_GiB: flux.vae_GiB,
      gpu_vram_GiB: gpu.vram_GiB,
      os_reserve_GiB: gpu.os_reserve_GiB,
      quant: "FP8",
      width: 1024,
      height: 1024,
      frames: 1,
      tiled_vae: true,
      offload_text_encoder: true,
    });

    expect(full.oom_risk).toBe("OOM");
    expect(offloaded.text_encoders_GiB).toBe(0);
    expect(offloaded.latent_activations_GiB / full.latent_activations_GiB).toBeCloseTo(0.35, 9);
  });

  it("finds max context length and generates runtime commands", () => {
    const gpu = GPU_PRESETS["rtx-4090-24g"];
    const qwen = LLM_PRESETS["qwen-2.5-14b"];
    const maxCtx = findMaxContextLength(
      {
        total_params_B: qwen.total_params_B,
        active_params_B: qwen.active_params_B,
        num_layers: qwen.num_layers,
        num_kv_heads: qwen.num_kv_heads,
        head_dim: qwen.head_dim,
        hidden_dim: qwen.hidden_dim,
        gpu_vram_GiB: gpu.vram_GiB,
        memory_bandwidth_GBps: gpu.memory_bandwidth_GBps,
        peak_fp16_tflops: gpu.peak_fp16_tflops,
        os_reserve_GiB: gpu.os_reserve_GiB,
        quant: "Q4_K_M",
        kv_quant: "q8_0",
      },
      qwen.max_context,
    );
    expect(maxCtx).toBeGreaterThan(32768);

    const est = calculateLlmVram({
      total_params_B: qwen.total_params_B,
      active_params_B: qwen.active_params_B,
      num_layers: qwen.num_layers,
      num_kv_heads: qwen.num_kv_heads,
      head_dim: qwen.head_dim,
      hidden_dim: qwen.hidden_dim,
      gpu_vram_GiB: gpu.vram_GiB,
      memory_bandwidth_GBps: gpu.memory_bandwidth_GBps,
      peak_fp16_tflops: gpu.peak_fp16_tflops,
      os_reserve_GiB: gpu.os_reserve_GiB,
      quant: "Q4_K_M",
      kv_quant: "q8_0",
      ctx_len: 16384,
    });
    const cmds = generateRuntimeCommands(qwen, est, 16384, "q8_0");
    expect(cmds.ollama).toContain("OLLAMA_KV_CACHE_TYPE=q8_0");
    expect(cmds.llama_cpp).toContain("--cache-type-k q8_0");
    expect(cmds.vllm).toContain("--max-model-len 16384");
    expect(Object.keys(BPW_MAP).length).toBe(10);
    expect(Object.keys(KV_BYTES_PER_ELEM).length).toBe(5);
  });
});
