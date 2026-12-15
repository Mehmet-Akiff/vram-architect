"""Hardware GPU, LLM architecture, and Diffusion model presets."""

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class GpuPreset:
    id: str
    name: str
    vram_GiB: float
    memory_bandwidth_GBps: float
    peak_fp16_tflops: float
    os_reserve_GiB: float
    is_desktop: bool
    architecture: str


@dataclass(frozen=True, slots=True)
class LlmPreset:
    id: str
    name: str
    total_params_B: float
    active_params_B: float
    num_layers: int
    num_attention_heads: int
    num_kv_heads: int
    head_dim: int
    hidden_dim: int
    max_context: int
    ollama_tag: str
    hf_repo: str
    gguf_file: str
    is_moe: bool = False


@dataclass(frozen=True, slots=True)
class DiffusionPreset:
    id: str
    name: str
    dit_unet_params_B: float
    text_encoders_GiB: float
    vae_GiB: float
    default_width: int
    default_height: int
    default_frames: int
    is_video: bool = False


GPU_PRESETS: dict[str, GpuPreset] = {
    "rtx-4060-8g": GpuPreset(
        id="rtx-4060-8g",
        name="NVIDIA RTX 4060 (8 GB)",
        vram_GiB=8.0,
        memory_bandwidth_GBps=272.0,
        peak_fp16_tflops=15.1,
        os_reserve_GiB=0.5,
        is_desktop=True,
        architecture="Ada Lovelace",
    ),
    "rtx-4070-12g": GpuPreset(
        id="rtx-4070-12g",
        name="NVIDIA RTX 4070 (12 GB)",
        vram_GiB=12.0,
        memory_bandwidth_GBps=504.0,
        peak_fp16_tflops=29.1,
        os_reserve_GiB=0.5,
        is_desktop=True,
        architecture="Ada Lovelace",
    ),
    "rtx-4070-ti-super-16g": GpuPreset(
        id="rtx-4070-ti-super-16g",
        name="NVIDIA RTX 4070 Ti Super (16 GB)",
        vram_GiB=16.0,
        memory_bandwidth_GBps=672.0,
        peak_fp16_tflops=44.1,
        os_reserve_GiB=0.5,
        is_desktop=True,
        architecture="Ada Lovelace",
    ),
    "rtx-3090-24g": GpuPreset(
        id="rtx-3090-24g",
        name="NVIDIA RTX 3090 (24 GB)",
        vram_GiB=24.0,
        memory_bandwidth_GBps=936.0,
        peak_fp16_tflops=35.6,
        os_reserve_GiB=0.5,
        is_desktop=True,
        architecture="Ampere",
    ),
    "rtx-4090-24g": GpuPreset(
        id="rtx-4090-24g",
        name="NVIDIA RTX 4090 (24 GB)",
        vram_GiB=24.0,
        memory_bandwidth_GBps=1008.0,
        peak_fp16_tflops=82.6,
        os_reserve_GiB=0.5,
        is_desktop=True,
        architecture="Ada Lovelace",
    ),
    "rtx-5090-32g": GpuPreset(
        id="rtx-5090-32g",
        name="NVIDIA RTX 5090 (32 GB)",
        vram_GiB=32.0,
        memory_bandwidth_GBps=1792.0,
        peak_fp16_tflops=104.8,
        os_reserve_GiB=0.5,
        is_desktop=True,
        architecture="Blackwell",
    ),
    "a100-40g": GpuPreset(
        id="a100-40g",
        name="NVIDIA A100 PCIe (40 GB)",
        vram_GiB=40.0,
        memory_bandwidth_GBps=1555.0,
        peak_fp16_tflops=312.0,
        os_reserve_GiB=0.0,
        is_desktop=False,
        architecture="Ampere",
    ),
    "a100-80g": GpuPreset(
        id="a100-80g",
        name="NVIDIA A100 SXM (80 GB)",
        vram_GiB=80.0,
        memory_bandwidth_GBps=2039.0,
        peak_fp16_tflops=312.0,
        os_reserve_GiB=0.0,
        is_desktop=False,
        architecture="Ampere",
    ),
    "h100-80g": GpuPreset(
        id="h100-80g",
        name="NVIDIA H100 SXM (80 GB)",
        vram_GiB=80.0,
        memory_bandwidth_GBps=3350.0,
        peak_fp16_tflops=989.0,
        os_reserve_GiB=0.0,
        is_desktop=False,
        architecture="Hopper",
    ),
    "m3-max-64g": GpuPreset(
        id="m3-max-64g",
        name="Apple M3 Max (64 GB Unified)",
        vram_GiB=48.0,
        memory_bandwidth_GBps=400.0,
        peak_fp16_tflops=28.0,
        os_reserve_GiB=0.5,
        is_desktop=True,
        architecture="Apple Silicon",
    ),
}


LLM_PRESETS: dict[str, LlmPreset] = {
    "llama-3.1-8b": LlmPreset(
        id="llama-3.1-8b",
        name="Llama 3.1 8B Instruct",
        total_params_B=8.03,
        active_params_B=8.03,
        num_layers=32,
        num_attention_heads=32,
        num_kv_heads=8,
        head_dim=128,
        hidden_dim=4096,
        max_context=131072,
        ollama_tag="llama3.1:8b",
        hf_repo="meta-llama/Llama-3.1-8B-Instruct",
        gguf_file="Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf",
    ),
    "qwen-2.5-7b": LlmPreset(
        id="qwen-2.5-7b",
        name="Qwen 2.5 7B Instruct",
        total_params_B=7.62,
        active_params_B=7.62,
        num_layers=28,
        num_attention_heads=28,
        num_kv_heads=4,
        head_dim=128,
        hidden_dim=3584,
        max_context=131072,
        ollama_tag="qwen2.5:7b",
        hf_repo="Qwen/Qwen2.5-7B-Instruct",
        gguf_file="qwen2.5-7b-instruct-q4_k_m.gguf",
    ),
    "qwen-2.5-14b": LlmPreset(
        id="qwen-2.5-14b",
        name="Qwen 2.5 14B Instruct",
        total_params_B=14.77,
        active_params_B=14.77,
        num_layers=48,
        num_attention_heads=40,
        num_kv_heads=8,
        head_dim=128,
        hidden_dim=5120,
        max_context=131072,
        ollama_tag="qwen2.5:14b",
        hf_repo="Qwen/Qwen2.5-14B-Instruct",
        gguf_file="qwen2.5-14b-instruct-q4_k_m.gguf",
    ),
    "qwen-2.5-32b": LlmPreset(
        id="qwen-2.5-32b",
        name="Qwen 2.5 32B Instruct",
        total_params_B=32.76,
        active_params_B=32.76,
        num_layers=64,
        num_attention_heads=40,
        num_kv_heads=8,
        head_dim=128,
        hidden_dim=5120,
        max_context=131072,
        ollama_tag="qwen2.5:32b",
        hf_repo="Qwen/Qwen2.5-32B-Instruct",
        gguf_file="qwen2.5-32b-instruct-q4_k_m.gguf",
    ),
    "gemma-2-9b": LlmPreset(
        id="gemma-2-9b",
        name="Gemma 2 9B Instruct",
        total_params_B=9.24,
        active_params_B=9.24,
        num_layers=42,
        num_attention_heads=16,
        num_kv_heads=8,
        head_dim=256,
        hidden_dim=3584,
        max_context=8192,
        ollama_tag="gemma2:9b",
        hf_repo="google/gemma-2-9b-it",
        gguf_file="gemma-2-9b-it-Q4_K_M.gguf",
    ),
    "llama-3.1-70b": LlmPreset(
        id="llama-3.1-70b",
        name="Llama 3.1 70B Instruct",
        total_params_B=70.55,
        active_params_B=70.55,
        num_layers=80,
        num_attention_heads=64,
        num_kv_heads=8,
        head_dim=128,
        hidden_dim=8192,
        max_context=131072,
        ollama_tag="llama3.1:70b",
        hf_repo="meta-llama/Llama-3.1-70B-Instruct",
        gguf_file="Meta-Llama-3.1-70B-Instruct-Q4_K_M.gguf",
    ),
    "mixtral-8x7b": LlmPreset(
        id="mixtral-8x7b",
        name="Mixtral 8x7B MoE",
        total_params_B=46.70,
        active_params_B=12.90,
        num_layers=32,
        num_attention_heads=32,
        num_kv_heads=8,
        head_dim=128,
        hidden_dim=4096,
        max_context=32768,
        ollama_tag="mixtral:8x7b",
        hf_repo="mistralai/Mixtral-8x7B-Instruct-v0.1",
        gguf_file="mixtral-8x7b-instruct-v0.1.Q4_K_M.gguf",
        is_moe=True,
    ),
    "deepseek-v3-lite-16b": LlmPreset(
        id="deepseek-v3-lite-16b",
        name="DeepSeek-V2-Lite 16B MoE",
        total_params_B=15.70,
        active_params_B=2.40,
        num_layers=27,
        num_attention_heads=16,
        num_kv_heads=16,
        head_dim=64,
        hidden_dim=2048,
        max_context=131072,
        ollama_tag="deepseek-v2:16b",
        hf_repo="deepseek-ai/DeepSeek-V2-Lite-Chat",
        gguf_file="DeepSeek-V2-Lite-Chat-Q4_K_M.gguf",
        is_moe=True,
    ),
}


DIFFUSION_PRESETS: dict[str, DiffusionPreset] = {
    "flux-1-dev": DiffusionPreset(
        id="flux-1-dev",
        name="FLUX.1-dev (12B DiT)",
        dit_unet_params_B=11.9,
        text_encoders_GiB=9.2,
        vae_GiB=0.32,
        default_width=1024,
        default_height=1024,
        default_frames=1,
        is_video=False,
    ),
    "sdxl-1.0": DiffusionPreset(
        id="sdxl-1.0",
        name="Stable Diffusion XL 1.0",
        dit_unet_params_B=2.57,
        text_encoders_GiB=1.55,
        vae_GiB=0.32,
        default_width=1024,
        default_height=1024,
        default_frames=1,
        is_video=False,
    ),
    "sd-3.5-large": DiffusionPreset(
        id="sd-3.5-large",
        name="Stable Diffusion 3.5 Large (8B MMDiT)",
        dit_unet_params_B=8.1,
        text_encoders_GiB=9.1,
        vae_GiB=0.32,
        default_width=1024,
        default_height=1024,
        default_frames=1,
        is_video=False,
    ),
    "wan-2.1-14b": DiffusionPreset(
        id="wan-2.1-14b",
        name="Wan 2.1 T2V 14B Video",
        dit_unet_params_B=14.0,
        text_encoders_GiB=4.8,
        vae_GiB=0.65,
        default_width=832,
        default_height=480,
        default_frames=81,
        is_video=True,
    ),
}
