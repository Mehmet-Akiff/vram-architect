"""vram-architect: Local LLM & Diffusion GPU VRAM, roofline & OOM planner."""

from .calculator import (
    BPW_MAP,
    GIB_BYTES,
    GB_BYTES,
    KV_BYTES_PER_ELEM,
    DiffusionEstimate,
    LLMEstimate,
    OomRisk,
    calculate_diffusion_vram,
    calculate_llm_vram,
    classify_oom_risk,
    find_max_context_length,
)
from .commands import generate_all_commands, generate_llama_cpp_command, generate_ollama_command, generate_vllm_command
from .presets import DIFFUSION_PRESETS, GPU_PRESETS, LLM_PRESETS, DiffusionPreset, GpuPreset, LlmPreset

__all__ = [
    "BPW_MAP",
    "GIB_BYTES",
    "GB_BYTES",
    "KV_BYTES_PER_ELEM",
    "DiffusionEstimate",
    "LLMEstimate",
    "OomRisk",
    "calculate_diffusion_vram",
    "calculate_llm_vram",
    "classify_oom_risk",
    "find_max_context_length",
    "generate_all_commands",
    "generate_llama_cpp_command",
    "generate_ollama_command",
    "generate_vllm_command",
    "DIFFUSION_PRESETS",
    "GPU_PRESETS",
    "LLM_PRESETS",
    "DiffusionPreset",
    "GpuPreset",
    "LlmPreset",
]
