"""Command-line interface for vram-architect."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import sys
from typing import Sequence

from .calculator import (
    BPW_MAP,
    KV_BYTES_PER_ELEM,
    calculate_diffusion_vram,
    calculate_llm_vram,
    find_max_context_length,
)
from .commands import generate_all_commands
from .presets import DIFFUSION_PRESETS, GPU_PRESETS, LLM_PRESETS


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="vram-architect",
        description="Local LLM & Diffusion GPU VRAM, KV-cache, roofline, and OOM planner.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    plan = sub.add_parser("plan", help="Estimate VRAM, throughput roofline, OOM risk, and runtimes.")
    plan.add_argument("--mode", choices=["llm", "diffusion"], default="llm")
    plan.add_argument("--gpu", default="rtx-4060-8g", choices=sorted(GPU_PRESETS))
    plan.add_argument("--model", default=None, help="Preset ID for LLM or Diffusion model.")
    plan.add_argument("--quant", default="Q4_K_M", choices=sorted(BPW_MAP))
    plan.add_argument("--kv-quant", default="fp16", choices=sorted(KV_BYTES_PER_ELEM))
    plan.add_argument("--ctx", type=int, default=8192)
    plan.add_argument("--batch", type=int, default=1)
    plan.add_argument("--width", type=int, default=None)
    plan.add_argument("--height", type=int, default=None)
    plan.add_argument("--frames", type=int, default=None)
    plan.add_argument("--tiled-vae", action="store_true")
    plan.add_argument("--offload-text-encoder", action="store_true")
    plan.add_argument("--json", action="store_true", dest="as_json")

    max_ctx = sub.add_parser("max-ctx", help="Find max context length fitting within target VRAM utilization.")
    max_ctx.add_argument("--gpu", default="rtx-4060-8g", choices=sorted(GPU_PRESETS))
    max_ctx.add_argument("--model", default="llama-3.1-8b", choices=sorted(LLM_PRESETS))
    max_ctx.add_argument("--quant", default="Q4_K_M", choices=sorted(BPW_MAP))
    max_ctx.add_argument("--kv-quant", default="fp16", choices=sorted(KV_BYTES_PER_ELEM))
    max_ctx.add_argument("--batch", type=int, default=1)
    max_ctx.add_argument("--target-util", type=float, default=0.95)
    max_ctx.add_argument("--json", action="store_true", dest="as_json")

    sub.add_parser("presets", help="List available GPU, LLM, and Diffusion presets.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.command == "presets":
        payload = {
            "gpus": {k: asdict(v) for k, v in GPU_PRESETS.items()},
            "llms": {k: asdict(v) for k, v in LLM_PRESETS.items()},
            "diffusion": {k: asdict(v) for k, v in DIFFUSION_PRESETS.items()},
        }
        print(json.dumps(payload, indent=2))
        return 0

    gpu = GPU_PRESETS[args.gpu]

    if args.command == "max-ctx":
        model = LLM_PRESETS[args.model]
        max_len = find_max_context_length(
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
            quant=args.quant,
            kv_quant=args.kv_quant,
            batch_size=args.batch,
            max_model_ctx=model.max_context,
            target_utilization=args.target_util,
        )
        if args.as_json:
            print(json.dumps({"gpu": gpu.id, "model": model.id, "max_ctx": max_len}, indent=2))
        else:
            print(f"{model.name} on {gpu.name} ({args.quant}, KV {args.kv_quant}): max_ctx = {max_len}")
        return 0

    if args.mode == "llm":
        model_id = args.model or "llama-3.1-8b"
        if model_id not in LLM_PRESETS:
            print(f"Unknown LLM preset {model_id!r}. Valid: {sorted(LLM_PRESETS)}", file=sys.stderr)
            return 2
        model = LLM_PRESETS[model_id]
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
            quant=args.quant,
            kv_quant=args.kv_quant,
            ctx_len=args.ctx,
            batch_size=args.batch,
        )
        cmds = generate_all_commands(model, est, ctx_len=args.ctx, kv_quant=args.kv_quant, batch_size=args.batch)
        if args.as_json:
            print(
                json.dumps(
                    {
                        "mode": "llm",
                        "gpu": asdict(gpu),
                        "model": asdict(model),
                        "estimate": asdict(est),
                        "commands": cmds,
                    },
                    indent=2,
                )
            )
        else:
            print(f"=== {model.name} on {gpu.name} ===")
            print(f"Quant: {args.quant} | KV: {args.kv_quant} | Context: {args.ctx} | Batch: {args.batch}")
            print(
                f"VRAM: {est.total_vram_GiB:.2f} / {est.available_vram_GiB:.2f} GiB "
                f"({est.utilization * 100:.1f}%) -> [{est.oom_risk}]"
            )
            print(
                f"  Weights: {est.weights_GiB:.2f} GiB | KV-Cache: {est.kv_GiB:.2f} GiB | "
                f"Activations: {est.activations_GiB:.2f} GiB | Overhead: {est.runtime_overhead_GiB:.2f} GiB"
            )
            print(
                f"Roofline: {est.est_tok_s:.1f} tok/s (BW={est.bw_tok_s:.1f}, "
                f"Compute={est.compute_tok_s:.1f}, Bottleneck={est.bottleneck})"
            )
            print("\nCommands:")
            for name, cmd in cmds.items():
                print(f"  [{name}] {cmd}")
        return 0

    diff_id = args.model or "flux-1-dev"
    if diff_id not in DIFFUSION_PRESETS:
        print(f"Unknown Diffusion preset {diff_id!r}. Valid: {sorted(DIFFUSION_PRESETS)}", file=sys.stderr)
        return 2
    diff = DIFFUSION_PRESETS[diff_id]
    width = args.width or diff.default_width
    height = args.height or diff.default_height
    frames = args.frames or diff.default_frames
    quant = args.quant if args.model else (args.quant if args.quant != "Q4_K_M" else "FP16")
    est = calculate_diffusion_vram(
        dit_unet_params_B=diff.dit_unet_params_B,
        text_encoders_GiB=diff.text_encoders_GiB,
        vae_GiB=diff.vae_GiB,
        gpu_vram_GiB=gpu.vram_GiB,
        os_reserve_GiB=gpu.os_reserve_GiB,
        quant=quant,
        width=width,
        height=height,
        frames=frames,
        batch_size=args.batch,
        tiled_vae=args.tiled_vae,
        offload_text_encoder=args.offload_text_encoder,
    )
    if args.as_json:
        print(
            json.dumps(
                {
                    "mode": "diffusion",
                    "gpu": asdict(gpu),
                    "model": asdict(diff),
                    "estimate": asdict(est),
                },
                indent=2,
            )
        )
    else:
        print(f"=== {diff.name} on {gpu.name} ===")
        print(f"Resolution: {width}x{height} x {frames}f | Quant: {quant} | Tiled VAE: {args.tiled_vae}")
        print(
            f"VRAM: {est.total_vram_GiB:.2f} / {est.available_vram_GiB:.2f} GiB "
            f"({est.utilization * 100:.1f}%) -> [{est.oom_risk}]"
        )
        print(
            f"  DiT/UNet: {est.dit_unet_GiB:.2f} GiB | TextEnc: {est.text_encoders_GiB:.2f} GiB | "
            f"VAE: {est.vae_GiB:.2f} GiB | Latents: {est.latent_activations_GiB:.2f} GiB"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
