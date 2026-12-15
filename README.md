# VRAM Architect

[![CI](https://github.com/Mehmet-Akiff/vram-architect/actions/workflows/ci.yml/badge.svg)](https://github.com/Mehmet-Akiff/vram-architect/actions/workflows/ci.yml)
[![Pages](https://github.com/Mehmet-Akiff/vram-architect/actions/workflows/pages.yml/badge.svg)](https://mehmet-akiff.github.io/vram-architect/)
[![License: MIT](https://img.shields.io/badge/License-MIT-cyan.svg)](LICENSE)

**Exact Local LLM & Diffusion GPU VRAM, GQA/MQA KV-Cache, Quantization, Roofline & OOM Planner** — engineered with 1:1 parity across a zero-dependency Python 3.12 core/CLI and an interactive TypeScript + Vite web planner.

**Live Interactive Web Planner:** https://mehmet-akiff.github.io/vram-architect/

## Architecture

```mermaid
flowchart LR
    P[GPU / LLM / Diffusion Presets] --> PY[Python Core: vram_architect.calculator]
    P --> TS[TypeScript Kernel: web/src/engine.ts]
    PY --> CLI[vram-architect CLI & JSON Planner]
    PY --> CMD[Ollama / llama.cpp / vLLM Command Generator]
    TS --> UI[Interactive Dark Neon Planner + Canvas Roofline]
    PY -. "1e-6 Parity" .- TS
```

## Mathematical Model

### 1. Weight & GQA/MQA KV-Cache Footprint (`1 GiB = 1024^3 bytes`)
- **Model Weights**:
  $$\text{Weights}_{\text{GiB}} = \frac{P_{\text{total}} \cdot 10^9 \cdot \text{bpw}}{8 \cdot 1024^3}$$
  where $\text{bpw} \in \{32.0, 16.0, 8.5, 8.0, 6.5625, 5.67, 4.85, 4.5, 4.25\}$ across `FP32` through `INT4`.
- **GQA/MQA KV-Cache**:
  $$\text{KV}_{\text{bytes}} = 2 \cdot L \cdot H_{\text{kv}} \cdot D_{\text{head}} \cdot C \cdot B \cdot b_{\text{kv}}$$
- **Activations & Available Budget**:
  $$\text{Act}_{\text{GiB}} = \frac{B \cdot \min(C, 512) \cdot D_{\text{hidden}} \cdot 6 \cdot 2}{1024^3}, \quad \text{Avail}_{\text{GiB}} = \max(0.1, \text{VRAM}_{\text{GPU}} - \text{OS}_{\text{reserve}})$$
- **OOM Classification** ($\rho = \text{Total}_{\text{GiB}} / \text{Avail}_{\text{GiB}}$): `SAFE` ($\le 0.80$), `TIGHT` ($0.80 < \rho \le 0.95$), `CRITICAL` ($0.95 < \rho \le 1.00$), `OOM` ($> 1.00$).

### 2. Memory-Bandwidth vs Compute Roofline (`1 GB = 10^9 bytes`)
For Mixture-of-Experts (MoE) and dense models, decode speed uses **active parameters** $P_{\text{active}}$:
$$\text{BW}_{\text{tok/s}} = \frac{\text{BW}_{\text{GB/s}} \cdot 0.80}{\left(\frac{P_{\text{active}} \cdot 10^9 \cdot \text{bpw}}{8} + \text{KV}_{\text{bytes}, B=1}\right) / 10^9}, \quad \text{Compute}_{\text{tok/s}} = \frac{\text{TFLOPS}_{\text{FP16}} \cdot 10^{12} \cdot 0.60}{2 \cdot P_{\text{active}} \cdot 10^9}$$
$$\text{Est}_{\text{tok/s}} = \min(\text{Compute}_{\text{tok/s}}, \text{BW}_{\text{tok/s}})$$

### 3. Image & Video Diffusion Mode
$$h_{\text{lat}} = \frac{H}{8}, \quad w_{\text{lat}} = \frac{W}{8}, \quad t_{\text{lat}} = \begin{cases} 1 & F \le 1 \\ \lceil F / 4 \rceil & F > 1 \end{cases}$$
$$\text{Latents}_{\text{GiB}} = \frac{B \cdot t_{\text{lat}} \cdot h_{\text{lat}} \cdot w_{\text{lat}} \cdot 16 \cdot 2 \cdot 12 \cdot \tau_{\text{tile}}}{1024^3}$$
where $\tau_{\text{tile}} = 0.35$ when Tiled VAE is enabled, and text encoders can be optionally offloaded to host RAM.

## Quickstart (Python CLI)

```bash
python -m pip install --no-build-isolation -e ".[dev]"
vram-architect plan --gpu rtx-4060-8g --model llama-3.1-8b --quant Q4_K_M --kv-quant q8_0 --ctx 16384
vram-architect max-ctx --gpu rtx-4060-8g --model llama-3.1-8b --quant Q4_K_M --kv-quant q8_0
vram-architect plan --mode diffusion --gpu rtx-4070-ti-super-16g --model flux-1-dev --quant FP8 --tiled-vae --offload-text-encoder
```

## Development & Testing

```bash
# Python tests
python -m pytest -v

# TypeScript / Vite web planner tests & production build
npm install
npm test
npm run build
```

## License

MIT License — Copyright (c) 2026 Mehmet Akif Ürey.
