"""Command generators for Ollama, llama.cpp, and vLLM."""

from .calculator import LLMEstimate
from .presets import LlmPreset


def _map_ollama_kv_type(kv_quant: str) -> str:
    key = kv_quant.strip().lower()
    if key in ("fp16", "bf16"):
        return "f16"
    if key == "q8_0":
        return "q8_0"
    if key == "q4_0":
        return "q4_0"
    # Ollama supports f16 / q8_0 / q4_0; map fp8 -> q8_0 as closest 8-bit KV cache
    return "q8_0"


def _map_llama_cpp_kv_type(kv_quant: str) -> str:
    key = kv_quant.strip().lower()
    mapping = {
        "fp16": "f16",
        "bf16": "bf16",
        "fp8": "q8_0",
        "q8_0": "q8_0",
        "q4_0": "q4_0",
    }
    return mapping.get(key, "f16")


def _map_vllm_kv_dtype(kv_quant: str) -> str:
    key = kv_quant.strip().lower()
    if key == "fp8":
        return "fp8"
    return "auto"


def generate_ollama_command(
    model: LlmPreset,
    estimate: LLMEstimate,
    *,
    ctx_len: int,
    kv_quant: str,
    flash_attention: bool = True,
) -> str:
    kv_type = _map_ollama_kv_type(kv_quant)
    fa_val = "1" if flash_attention else "0"
    num_gpu = estimate.suggested_gpu_layers
    return (
        f"OLLAMA_FLASH_ATTENTION={fa_val} "
        f"OLLAMA_KV_CACHE_TYPE={kv_type} "
        f"ollama run {model.ollama_tag} "
        f"# set /parameter num_ctx {ctx_len} and num_gpu {num_gpu}"
    )


def generate_llama_cpp_command(
    model: LlmPreset,
    estimate: LLMEstimate,
    *,
    ctx_len: int,
    kv_quant: str,
    batch_size: int = 1,
    flash_attention: bool = True,
) -> str:
    kv_type = _map_llama_cpp_kv_type(kv_quant)
    ngl = estimate.suggested_gpu_layers
    fa_flag = " -fa" if flash_attention else ""
    return (
        f"llama-server -m {model.gguf_file} "
        f"-c {ctx_len} -ngl {ngl} -np {batch_size} "
        f"--cache-type-k {kv_type} --cache-type-v {kv_type}{fa_flag}"
    )


def generate_vllm_command(
    model: LlmPreset,
    estimate: LLMEstimate,
    *,
    ctx_len: int,
    kv_quant: str,
    batch_size: int = 1,
) -> str:
    kv_dtype = _map_vllm_kv_dtype(kv_quant)
    util = min(0.95, max(0.50, round(estimate.utilization + 0.04, 2)))
    return (
        f"vllm serve {model.hf_repo} "
        f"--max-model-len {ctx_len} "
        f"--max-num-seqs {batch_size} "
        f"--gpu-memory-utilization {util:.2f} "
        f"--kv-cache-dtype {kv_dtype}"
    )


def generate_all_commands(
    model: LlmPreset,
    estimate: LLMEstimate,
    *,
    ctx_len: int,
    kv_quant: str,
    batch_size: int = 1,
    flash_attention: bool = True,
) -> dict[str, str]:
    return {
        "ollama": generate_ollama_command(
            model,
            estimate,
            ctx_len=ctx_len,
            kv_quant=kv_quant,
            flash_attention=flash_attention,
        ),
        "llama_cpp": generate_llama_cpp_command(
            model,
            estimate,
            ctx_len=ctx_len,
            kv_quant=kv_quant,
            batch_size=batch_size,
            flash_attention=flash_attention,
        ),
        "vllm": generate_vllm_command(
            model,
            estimate,
            ctx_len=ctx_len,
            kv_quant=kv_quant,
            batch_size=batch_size,
        ),
    }
