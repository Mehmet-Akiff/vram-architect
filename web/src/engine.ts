/**
 * Pure TypeScript VRAM, GQA/MQA KV-Cache, Diffusion, Roofline & OOM Engine.
 * Matches src/vram_architect/calculator.py & presets.py within < 1e-6.
 */

export const GIB_BYTES = 1024 ** 3;
export const GB_BYTES = 10 ** 9;

export const DEFAULT_RUNTIME_OVERHEAD_GIB = 0.45;
export const DECODE_BW_EFFICIENCY = 0.80;
export const DECODE_COMPUTE_EFFICIENCY = 0.60;
export const MULTI_BATCH_SATURATION = 1.25;

export type OomRisk = "SAFE" | "TIGHT" | "CRITICAL" | "OOM";
export type BottleneckKind = "memory-bandwidth" | "compute";
export type WeightQuant =
  | "FP32"
  | "FP16"
  | "BF16"
  | "FP8"
  | "Q8_0"
  | "Q6_K"
  | "Q5_K_M"
  | "Q4_K_M"
  | "Q4_0"
  | "INT4";
export type KvQuant = "fp16" | "bf16" | "fp8" | "q8_0" | "q4_0";

export const BPW_MAP: Record<WeightQuant, number> = {
  FP32: 32.0,
  FP16: 16.0,
  BF16: 16.0,
  FP8: 8.0,
  Q8_0: 8.5,
  Q6_K: 6.5625,
  Q5_K_M: 5.67,
  Q4_K_M: 4.85,
  Q4_0: 4.5,
  INT4: 4.25,
};

export const KV_BYTES_PER_ELEM: Record<KvQuant, number> = {
  fp16: 2.0,
  bf16: 2.0,
  fp8: 1.0,
  q8_0: 1.0625,
  q4_0: 0.5625,
};

export interface GpuPreset {
  id: string;
  name: string;
  vram_GiB: number;
  memory_bandwidth_GBps: number;
  peak_fp16_tflops: number;
  os_reserve_GiB: number;
  is_desktop: boolean;
  architecture: string;
}

export interface LlmPreset {
  id: string;
  name: string;
  total_params_B: number;
  active_params_B: number;
  num_layers: number;
  num_attention_heads: number;
  num_kv_heads: number;
  head_dim: number;
  hidden_dim: number;
  max_context: number;
  ollama_tag: string;
  hf_repo: string;
  gguf_file: string;
  is_moe: boolean;
}

export interface DiffusionPreset {
  id: string;
  name: string;
  dit_unet_params_B: number;
  text_encoders_GiB: number;
  vae_GiB: number;
  default_width: number;
  default_height: number;
  default_frames: number;
  is_video: boolean;
}

export const GPU_PRESETS: Record<string, GpuPreset> = {
  "rtx-4060-8g": {
    id: "rtx-4060-8g",
    name: "NVIDIA RTX 4060 (8 GB)",
    vram_GiB: 8.0,
    memory_bandwidth_GBps: 272.0,
    peak_fp16_tflops: 15.1,
    os_reserve_GiB: 0.5,
    is_desktop: true,
    architecture: "Ada Lovelace",
  },
  "rtx-4070-12g": {
    id: "rtx-4070-12g",
    name: "NVIDIA RTX 4070 (12 GB)",
    vram_GiB: 12.0,
    memory_bandwidth_GBps: 504.0,
    peak_fp16_tflops: 29.1,
    os_reserve_GiB: 0.5,
    is_desktop: true,
    architecture: "Ada Lovelace",
  },
  "rtx-4070-ti-super-16g": {
    id: "rtx-4070-ti-super-16g",
    name: "NVIDIA RTX 4070 Ti Super (16 GB)",
    vram_GiB: 16.0,
    memory_bandwidth_GBps: 672.0,
    peak_fp16_tflops: 44.1,
    os_reserve_GiB: 0.5,
    is_desktop: true,
    architecture: "Ada Lovelace",
  },
  "rtx-3090-24g": {
    id: "rtx-3090-24g",
    name: "NVIDIA RTX 3090 (24 GB)",
    vram_GiB: 24.0,
    memory_bandwidth_GBps: 936.0,
    peak_fp16_tflops: 35.6,
    os_reserve_GiB: 0.5,
    is_desktop: true,
    architecture: "Ampere",
  },
  "rtx-4090-24g": {
    id: "rtx-4090-24g",
    name: "NVIDIA RTX 4090 (24 GB)",
    vram_GiB: 24.0,
    memory_bandwidth_GBps: 1008.0,
    peak_fp16_tflops: 82.6,
    os_reserve_GiB: 0.5,
    is_desktop: true,
    architecture: "Ada Lovelace",
  },
  "rtx-5090-32g": {
    id: "rtx-5090-32g",
    name: "NVIDIA RTX 5090 (32 GB)",
    vram_GiB: 32.0,
    memory_bandwidth_GBps: 1792.0,
    peak_fp16_tflops: 104.8,
    os_reserve_GiB: 0.5,
    is_desktop: true,
    architecture: "Blackwell",
  },
  "a100-40g": {
    id: "a100-40g",
    name: "NVIDIA A100 PCIe (40 GB)",
    vram_GiB: 40.0,
    memory_bandwidth_GBps: 1555.0,
    peak_fp16_tflops: 312.0,
    os_reserve_GiB: 0.0,
    is_desktop: false,
    architecture: "Ampere",
  },
  "a100-80g": {
    id: "a100-80g",
    name: "NVIDIA A100 SXM (80 GB)",
    vram_GiB: 80.0,
    memory_bandwidth_GBps: 2039.0,
    peak_fp16_tflops: 312.0,
    os_reserve_GiB: 0.0,
    is_desktop: false,
    architecture: "Ampere",
  },
  "h100-80g": {
    id: "h100-80g",
    name: "NVIDIA H100 SXM (80 GB)",
    vram_GiB: 80.0,
    memory_bandwidth_GBps: 3350.0,
    peak_fp16_tflops: 989.0,
    os_reserve_GiB: 0.0,
    is_desktop: false,
    architecture: "Hopper",
  },
  "m3-max-64g": {
    id: "m3-max-64g",
    name: "Apple M3 Max (64 GB Unified)",
    vram_GiB: 48.0,
    memory_bandwidth_GBps: 400.0,
    peak_fp16_tflops: 28.0,
    os_reserve_GiB: 0.5,
    is_desktop: true,
    architecture: "Apple Silicon",
  },
};

export const LLM_PRESETS: Record<string, LlmPreset> = {
  "llama-3.1-8b": {
    id: "llama-3.1-8b",
    name: "Llama 3.1 8B Instruct",
    total_params_B: 8.03,
    active_params_B: 8.03,
    num_layers: 32,
    num_attention_heads: 32,
    num_kv_heads: 8,
    head_dim: 128,
    hidden_dim: 4096,
    max_context: 131072,
    ollama_tag: "llama3.1:8b",
    hf_repo: "meta-llama/Llama-3.1-8B-Instruct",
    gguf_file: "Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf",
    is_moe: false,
  },
  "qwen-2.5-7b": {
    id: "qwen-2.5-7b",
    name: "Qwen 2.5 7B Instruct",
    total_params_B: 7.62,
    active_params_B: 7.62,
    num_layers: 28,
    num_attention_heads: 28,
    num_kv_heads: 4,
    head_dim: 128,
    hidden_dim: 3584,
    max_context: 131072,
    ollama_tag: "qwen2.5:7b",
    hf_repo: "Qwen/Qwen2.5-7B-Instruct",
    gguf_file: "qwen2.5-7b-instruct-q4_k_m.gguf",
    is_moe: false,
  },
  "qwen-2.5-14b": {
    id: "qwen-2.5-14b",
    name: "Qwen 2.5 14B Instruct",
    total_params_B: 14.77,
    active_params_B: 14.77,
    num_layers: 48,
    num_attention_heads: 40,
    num_kv_heads: 8,
    head_dim: 128,
    hidden_dim: 5120,
    max_context: 131072,
    ollama_tag: "qwen2.5:14b",
    hf_repo: "Qwen/Qwen2.5-14B-Instruct",
    gguf_file: "qwen2.5-14b-instruct-q4_k_m.gguf",
    is_moe: false,
  },
  "qwen-2.5-32b": {
    id: "qwen-2.5-32b",
    name: "Qwen 2.5 32B Instruct",
    total_params_B: 32.76,
    active_params_B: 32.76,
    num_layers: 64,
    num_attention_heads: 40,
    num_kv_heads: 8,
    head_dim: 128,
    hidden_dim: 5120,
    max_context: 131072,
    ollama_tag: "qwen2.5:32b",
    hf_repo: "Qwen/Qwen2.5-32B-Instruct",
    gguf_file: "qwen2.5-32b-instruct-q4_k_m.gguf",
    is_moe: false,
  },
  "gemma-2-9b": {
    id: "gemma-2-9b",
    name: "Gemma 2 9B Instruct",
    total_params_B: 9.24,
    active_params_B: 9.24,
    num_layers: 42,
    num_attention_heads: 16,
    num_kv_heads: 8,
    head_dim: 256,
    hidden_dim: 3584,
    max_context: 8192,
    ollama_tag: "gemma2:9b",
    hf_repo: "google/gemma-2-9b-it",
    gguf_file: "gemma-2-9b-it-Q4_K_M.gguf",
    is_moe: false,
  },
  "llama-3.1-70b": {
    id: "llama-3.1-70b",
    name: "Llama 3.1 70B Instruct",
    total_params_B: 70.55,
    active_params_B: 70.55,
    num_layers: 80,
    num_attention_heads: 64,
    num_kv_heads: 8,
    head_dim: 128,
    hidden_dim: 8192,
    max_context: 131072,
    ollama_tag: "llama3.1:70b",
    hf_repo: "meta-llama/Llama-3.1-70B-Instruct",
    gguf_file: "Meta-Llama-3.1-70B-Instruct-Q4_K_M.gguf",
    is_moe: false,
  },
  "mixtral-8x7b": {
    id: "mixtral-8x7b",
    name: "Mixtral 8x7B MoE",
    total_params_B: 46.7,
    active_params_B: 12.9,
    num_layers: 32,
    num_attention_heads: 32,
    num_kv_heads: 8,
    head_dim: 128,
    hidden_dim: 4096,
    max_context: 32768,
    ollama_tag: "mixtral:8x7b",
    hf_repo: "mistralai/Mixtral-8x7B-Instruct-v0.1",
    gguf_file: "mixtral-8x7b-instruct-v0.1.Q4_K_M.gguf",
    is_moe: true,
  },
  "deepseek-v3-lite-16b": {
    id: "deepseek-v3-lite-16b",
    name: "DeepSeek-V2-Lite 16B MoE",
    total_params_B: 15.7,
    active_params_B: 2.4,
    num_layers: 27,
    num_attention_heads: 16,
    num_kv_heads: 16,
    head_dim: 64,
    hidden_dim: 2048,
    max_context: 131072,
    ollama_tag: "deepseek-v2:16b",
    hf_repo: "deepseek-ai/DeepSeek-V2-Lite-Chat",
    gguf_file: "DeepSeek-V2-Lite-Chat-Q4_K_M.gguf",
    is_moe: true,
  },
};

export const DIFFUSION_PRESETS: Record<string, DiffusionPreset> = {
  "flux-1-dev": {
    id: "flux-1-dev",
    name: "FLUX.1-dev (12B DiT)",
    dit_unet_params_B: 11.9,
    text_encoders_GiB: 9.2,
    vae_GiB: 0.32,
    default_width: 1024,
    default_height: 1024,
    default_frames: 1,
    is_video: false,
  },
  "sdxl-1.0": {
    id: "sdxl-1.0",
    name: "Stable Diffusion XL 1.0",
    dit_unet_params_B: 2.57,
    text_encoders_GiB: 1.55,
    vae_GiB: 0.32,
    default_width: 1024,
    default_height: 1024,
    default_frames: 1,
    is_video: false,
  },
  "sd-3.5-large": {
    id: "sd-3.5-large",
    name: "Stable Diffusion 3.5 Large (8B MMDiT)",
    dit_unet_params_B: 8.1,
    text_encoders_GiB: 9.1,
    vae_GiB: 0.32,
    default_width: 1024,
    default_height: 1024,
    default_frames: 1,
    is_video: false,
  },
  "wan-2.1-14b": {
    id: "wan-2.1-14b",
    name: "Wan 2.1 T2V 14B Video",
    dit_unet_params_B: 14.0,
    text_encoders_GiB: 4.8,
    vae_GiB: 0.65,
    default_width: 832,
    default_height: 480,
    default_frames: 81,
    is_video: true,
  },
};

export interface LLMCalcInput {
  total_params_B: number;
  active_params_B: number;
  num_layers: number;
  num_kv_heads: number;
  head_dim: number;
  hidden_dim: number;
  gpu_vram_GiB: number;
  memory_bandwidth_GBps: number;
  peak_fp16_tflops: number;
  os_reserve_GiB?: number;
  quant?: WeightQuant;
  kv_quant?: KvQuant;
  ctx_len?: number;
  batch_size?: number;
  runtime_overhead_GiB?: number;
}

export interface LLMEstimate {
  weights_GiB: number;
  kv_GiB: number;
  activations_GiB: number;
  runtime_overhead_GiB: number;
  total_vram_GiB: number;
  available_vram_GiB: number;
  headroom_GiB: number;
  utilization: number;
  oom_risk: OomRisk;
  kv_bytes: number;
  active_weight_plus_kv_GB: number;
  bw_tok_s: number;
  compute_tok_s: number;
  est_tok_s: number;
  per_seq_tok_s: number;
  bottleneck: BottleneckKind;
  arithmetic_intensity: number;
  ridge_point: number;
  suggested_gpu_layers: number;
  max_layers: number;
}

export interface DiffusionCalcInput {
  dit_unet_params_B: number;
  text_encoders_GiB: number;
  vae_GiB: number;
  gpu_vram_GiB: number;
  os_reserve_GiB?: number;
  quant?: WeightQuant;
  width?: number;
  height?: number;
  frames?: number;
  batch_size?: number;
  tiled_vae?: boolean;
  offload_text_encoder?: boolean;
  runtime_overhead_GiB?: number;
}

export interface DiffusionEstimate {
  dit_unet_GiB: number;
  text_encoders_GiB: number;
  vae_GiB: number;
  latent_activations_GiB: number;
  runtime_overhead_GiB: number;
  total_vram_GiB: number;
  available_vram_GiB: number;
  headroom_GiB: number;
  utilization: number;
  oom_risk: OomRisk;
  h_lat: number;
  w_lat: number;
  t_lat: number;
  tile_factor: number;
}

export function classifyOomRisk(utilization: number): OomRisk {
  if (utilization <= 0.80) return "SAFE";
  if (utilization <= 0.95) return "TIGHT";
  if (utilization <= 1.00) return "CRITICAL";
  return "OOM";
}

export function calculateLlmVram(input: LLMCalcInput): LLMEstimate {
  const {
    total_params_B,
    active_params_B,
    num_layers,
    num_kv_heads,
    head_dim,
    hidden_dim,
    gpu_vram_GiB,
    memory_bandwidth_GBps,
    peak_fp16_tflops,
    os_reserve_GiB = 0.5,
    quant = "Q4_K_M",
    kv_quant = "fp16",
    ctx_len = 8192,
    batch_size = 1,
    runtime_overhead_GiB = DEFAULT_RUNTIME_OVERHEAD_GIB,
  } = input;

  if (total_params_B <= 0 || active_params_B <= 0) {
    throw new Error("Model parameters must be positive.");
  }
  if (num_layers <= 0 || num_kv_heads <= 0 || head_dim <= 0 || hidden_dim <= 0) {
    throw new Error("Model architectural dimensions must be positive.");
  }
  if (ctx_len <= 0 || batch_size <= 0) {
    throw new Error("Context length and batch size must be positive.");
  }
  if (gpu_vram_GiB <= 0 || memory_bandwidth_GBps <= 0 || peak_fp16_tflops <= 0) {
    throw new Error("GPU specs must be positive.");
  }

  const bpw = BPW_MAP[quant];
  const kv_bpe = KV_BYTES_PER_ELEM[kv_quant];

  const weights_GiB = (total_params_B * 1e9 * bpw) / (8.0 * GIB_BYTES);

  const kv_bytes = 2 * num_layers * num_kv_heads * head_dim * ctx_len * batch_size * kv_bpe;
  const kv_GiB = kv_bytes / GIB_BYTES;

  const chunk_len = Math.min(ctx_len, 512);
  const activations_GiB = (batch_size * chunk_len * hidden_dim * 6.0 * 2.0) / GIB_BYTES;

  const total_vram_GiB = weights_GiB + kv_GiB + activations_GiB + runtime_overhead_GiB;
  const available_vram_GiB = Math.max(0.1, gpu_vram_GiB - os_reserve_GiB);
  const headroom_GiB = available_vram_GiB - total_vram_GiB;
  const utilization = total_vram_GiB / available_vram_GiB;
  const oom_risk = classifyOomRisk(utilization);

  const kv_bytes_b1 = 2 * num_layers * num_kv_heads * head_dim * ctx_len * kv_bpe;
  const active_weight_plus_kv_GB = (active_params_B * 1e9 * bpw / 8.0 + kv_bytes_b1) / GB_BYTES;

  const bw_tok_s_b1 = (memory_bandwidth_GBps * DECODE_BW_EFFICIENCY) / active_weight_plus_kv_GB;
  const compute_tok_s_b1 =
    (peak_fp16_tflops * 1e12 * DECODE_COMPUTE_EFFICIENCY) / (2.0 * active_params_B * 1e9);

  let bw_tok_s: number;
  let compute_tok_s: number;
  let est_tok_s: number;

  if (batch_size === 1) {
    bw_tok_s = bw_tok_s_b1;
    compute_tok_s = compute_tok_s_b1;
    est_tok_s = Math.min(compute_tok_s, bw_tok_s);
  } else {
    bw_tok_s = batch_size * Math.min(compute_tok_s_b1, bw_tok_s_b1);
    compute_tok_s = compute_tok_s_b1 * MULTI_BATCH_SATURATION;
    est_tok_s = Math.min(compute_tok_s, bw_tok_s);
  }

  const per_seq_tok_s = est_tok_s / batch_size;
  const bottleneck: BottleneckKind = bw_tok_s <= compute_tok_s ? "memory-bandwidth" : "compute";

  const arithmetic_intensity = (2.0 * active_params_B * 1e9) / (active_weight_plus_kv_GB * GB_BYTES);
  const ridge_point =
    (peak_fp16_tflops * 1e12 * DECODE_COMPUTE_EFFICIENCY) /
    (memory_bandwidth_GBps * DECODE_BW_EFFICIENCY * GB_BYTES);

  let suggested_gpu_layers: number;
  if (total_vram_GiB <= available_vram_GiB) {
    suggested_gpu_layers = num_layers;
  } else {
    const nonWeightNonKv = activations_GiB + runtime_overhead_GiB;
    const fitBudget = Math.max(0.0, available_vram_GiB - nonWeightNonKv);
    const perLayer = (weights_GiB + kv_GiB) / num_layers;
    suggested_gpu_layers = Math.max(0, Math.min(num_layers, Math.floor(fitBudget / perLayer)));
  }

  return {
    weights_GiB,
    kv_GiB,
    activations_GiB,
    runtime_overhead_GiB,
    total_vram_GiB,
    available_vram_GiB,
    headroom_GiB,
    utilization,
    oom_risk,
    kv_bytes,
    active_weight_plus_kv_GB,
    bw_tok_s,
    compute_tok_s,
    est_tok_s,
    per_seq_tok_s,
    bottleneck,
    arithmetic_intensity,
    ridge_point,
    suggested_gpu_layers,
    max_layers: num_layers,
  };
}

export function calculateDiffusionVram(input: DiffusionCalcInput): DiffusionEstimate {
  const {
    dit_unet_params_B,
    text_encoders_GiB,
    vae_GiB,
    gpu_vram_GiB,
    os_reserve_GiB = 0.5,
    quant = "FP16",
    width = 1024,
    height = 1024,
    frames = 1,
    batch_size = 1,
    tiled_vae = false,
    offload_text_encoder = false,
    runtime_overhead_GiB = DEFAULT_RUNTIME_OVERHEAD_GIB,
  } = input;

  if (dit_unet_params_B <= 0 || width <= 0 || height <= 0 || batch_size <= 0) {
    throw new Error("Diffusion dimensions and parameters must be positive.");
  }

  const bpw = BPW_MAP[quant];
  const dit_unet_GiB = (dit_unet_params_B * 1e9 * bpw) / (8.0 * GIB_BYTES);

  const h_lat = height / 8.0;
  const w_lat = width / 8.0;
  const t_lat = frames <= 1 ? 1 : Math.max(1, Math.ceil(frames / 4));
  const tile_factor = tiled_vae ? 0.35 : 1.0;

  const latent_activations_GiB =
    (batch_size * t_lat * h_lat * w_lat * 16.0 * 2.0 * 12.0 * tile_factor) / GIB_BYTES;

  const text_enc_used = offload_text_encoder ? 0.0 : text_encoders_GiB;
  const total_vram_GiB =
    dit_unet_GiB + text_enc_used + vae_GiB + latent_activations_GiB + runtime_overhead_GiB;
  const available_vram_GiB = Math.max(0.1, gpu_vram_GiB - os_reserve_GiB);
  const headroom_GiB = available_vram_GiB - total_vram_GiB;
  const utilization = total_vram_GiB / available_vram_GiB;
  const oom_risk = classifyOomRisk(utilization);

  return {
    dit_unet_GiB,
    text_encoders_GiB: text_enc_used,
    vae_GiB,
    latent_activations_GiB,
    runtime_overhead_GiB,
    total_vram_GiB,
    available_vram_GiB,
    headroom_GiB,
    utilization,
    oom_risk,
    h_lat,
    w_lat,
    t_lat,
    tile_factor,
  };
}

export function findMaxContextLength(
  input: Omit<LLMCalcInput, "ctx_len">,
  maxModelCtx = 131072,
  targetUtilization = 0.95,
): number {
  let low = 128;
  let high = maxModelCtx;
  let best = 0;

  while (low <= high) {
    const mid = Math.floor((low + high) / 2);
    const est = calculateLlmVram({ ...input, ctx_len: mid });
    if (est.utilization <= targetUtilization) {
      best = mid;
      low = mid + 1;
    } else {
      high = mid - 1;
    }
  }
  return best;
}

function mapOllamaKv(kvQuant: KvQuant): string {
  if (kvQuant === "fp16" || kvQuant === "bf16") return "f16";
  if (kvQuant === "q8_0") return "q8_0";
  if (kvQuant === "q4_0") return "q4_0";
  return "q8_0";
}

function mapLlamaCppKv(kvQuant: KvQuant): string {
  if (kvQuant === "fp16") return "f16";
  if (kvQuant === "bf16") return "bf16";
  if (kvQuant === "fp8" || kvQuant === "q8_0") return "q8_0";
  return "q4_0";
}

export function generateRuntimeCommands(
  model: LlmPreset,
  estimate: LLMEstimate,
  ctxLen: number,
  kvQuant: KvQuant,
  batchSize = 1,
  flashAttention = true,
): { ollama: string; llama_cpp: string; vllm: string } {
  const faVal = flashAttention ? "1" : "0";
  const ollamaKv = mapOllamaKv(kvQuant);
  const ollama =
    `OLLAMA_FLASH_ATTENTION=${faVal} OLLAMA_KV_CACHE_TYPE=${ollamaKv} ` +
    `ollama run ${model.ollama_tag} # set /parameter num_ctx ${ctxLen} and num_gpu ${estimate.suggested_gpu_layers}`;

  const llamaKv = mapLlamaCppKv(kvQuant);
  const faFlag = flashAttention ? " -fa" : "";
  const llama_cpp =
    `llama-server -m ${model.gguf_file} -c ${ctxLen} -ngl ${estimate.suggested_gpu_layers} ` +
    `-np ${batchSize} --cache-type-k ${llamaKv} --cache-type-v ${llamaKv}${faFlag}`;

  const kvDtype = kvQuant === "fp8" ? "fp8" : "auto";
  const util = Math.min(0.95, Math.max(0.5, Math.round((estimate.utilization + 0.04) * 100) / 100));
  const vllm =
    `vllm serve ${model.hf_repo} --max-model-len ${ctxLen} ` +
    `--max-num-seqs ${batchSize} --gpu-memory-utilization ${util.toFixed(2)} --kv-cache-dtype ${kvDtype}`;

  return { ollama, llama_cpp, vllm };
}
