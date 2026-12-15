import "./style.css";
import {
  BPW_MAP,
  DIFFUSION_PRESETS,
  GPU_PRESETS,
  KV_BYTES_PER_ELEM,
  LLM_PRESETS,
  calculateDiffusionVram,
  calculateLlmVram,
  findMaxContextLength,
  generateRuntimeCommands,
  type KvQuant,
  type WeightQuant,
} from "./engine";

type AppMode = "llm" | "diffusion";
type CmdTab = "ollama" | "llama_cpp" | "vllm";

interface State {
  mode: AppMode;
  gpuId: string;
  gpuVramGiB: number;
  gpuBwGBps: number;
  gpuTflops: number;
  gpuOsReserveGiB: number;
  llmId: string;
  quant: WeightQuant;
  kvQuant: KvQuant;
  ctxLen: number;
  batchSize: number;
  flashAttention: boolean;
  diffId: string;
  diffQuant: WeightQuant;
  width: number;
  height: number;
  frames: number;
  tiledVae: boolean;
  offloadTextEncoder: boolean;
  cmdTab: CmdTab;
}

const initialGpu = GPU_PRESETS["rtx-4060-8g"];
const initialDiff = DIFFUSION_PRESETS["flux-1-dev"];

const state: State = {
  mode: "llm",
  gpuId: initialGpu.id,
  gpuVramGiB: initialGpu.vram_GiB,
  gpuBwGBps: initialGpu.memory_bandwidth_GBps,
  gpuTflops: initialGpu.peak_fp16_tflops,
  gpuOsReserveGiB: initialGpu.os_reserve_GiB,
  llmId: "llama-3.1-8b",
  quant: "Q4_K_M",
  kvQuant: "fp16",
  ctxLen: 8192,
  batchSize: 1,
  flashAttention: true,
  diffId: initialDiff.id,
  diffQuant: "FP8",
  width: initialDiff.default_width,
  height: initialDiff.default_height,
  frames: initialDiff.default_frames,
  tiledVae: false,
  offloadTextEncoder: false,
  cmdTab: "ollama",
};

function el<K extends keyof HTMLElementTagNameMap>(
  tag: K,
  attrs?: Record<string, string>,
  text?: string,
): HTMLElementTagNameMap[K] {
  const node = document.createElement(tag);
  if (attrs) {
    for (const [k, v] of Object.entries(attrs)) {
      node.setAttribute(k, v);
    }
  }
  if (text !== undefined) node.textContent = text;
  return node;
}

const root = document.getElementById("app")!;
root.innerHTML = `
  <div class="shell">
    <header class="topbar">
      <div class="brand">
        <h1>VRAM Architect <span class="pill">GQA + Roofline + OOM</span></h1>
        <p>Exact local LLM &amp; Diffusion GPU memory budgeting, decode roofline analysis, and runtime CLI synthesis.</p>
      </div>
      <div class="mode-switch">
        <button id="btn-mode-llm" class="mode-btn active" type="button">LLM Inference</button>
        <button id="btn-mode-diff" class="mode-btn" type="button">Diffusion / Video</button>
      </div>
    </header>

    <div class="grid">
      <aside class="controls-stack">
        <section class="card">
          <h2 class="card-title">Hardware Target <span id="gpu-arch-badge"></span></h2>
          <div class="controls-stack">
            <div class="field">
              <label for="sel-gpu">GPU Preset</label>
              <select id="sel-gpu"></select>
            </div>
            <div class="two-col">
              <div class="field">
                <label for="inp-vram">VRAM (GiB)</label>
                <input id="inp-vram" type="number" step="0.5" min="1" max="512" />
              </div>
              <div class="field">
                <label for="inp-os-res">OS Reserve (GiB)</label>
                <input id="inp-os-res" type="number" step="0.1" min="0" max="8" />
              </div>
            </div>
            <div class="two-col">
              <div class="field">
                <label for="inp-bw">Bandwidth (GB/s)</label>
                <input id="inp-bw" type="number" step="10" min="20" max="10000" />
              </div>
              <div class="field">
                <label for="inp-tflops">Peak FP16 (TFLOPS)</label>
                <input id="inp-tflops" type="number" step="1" min="1" max="5000" />
              </div>
            </div>
          </div>
        </section>

        <section id="panel-llm-controls" class="card">
          <h2 class="card-title">LLM Configuration <span id="llm-moe-badge"></span></h2>
          <div class="controls-stack">
            <div class="field">
              <label for="sel-llm">Model Preset</label>
              <select id="sel-llm"></select>
            </div>
            <div class="two-col">
              <div class="field">
                <label for="sel-quant">Weight Quant</label>
                <select id="sel-quant"></select>
              </div>
              <div class="field">
                <label for="sel-kv-quant">KV-Cache Quant</label>
                <select id="sel-kv-quant"></select>
              </div>
            </div>
            <div class="field">
              <label for="rng-ctx">
                <span>Context Length</span>
                <span>
                  <span id="lbl-ctx" class="val"></span>
                  <button id="btn-fit-ctx" class="btn-small" type="button">Fit 95%</button>
                </span>
              </label>
              <input id="rng-ctx" type="range" min="512" max="131072" step="512" />
            </div>
            <div class="field">
              <label for="rng-batch">
                <span>Concurrent Batch Size</span>
                <span id="lbl-batch" class="val"></span>
              </label>
              <input id="rng-batch" type="range" min="1" max="32" step="1" />
            </div>
            <label class="toggle-row">
              <span>Flash Attention (-fa)</span>
              <input id="chk-fa" type="checkbox" checked />
            </label>
          </div>
        </section>

        <section id="panel-diff-controls" class="card hidden">
          <h2 class="card-title">Diffusion Configuration <span id="diff-type-badge"></span></h2>
          <div class="controls-stack">
            <div class="field">
              <label for="sel-diff">Model Preset</label>
              <select id="sel-diff"></select>
            </div>
            <div class="field">
              <label for="sel-diff-quant">DiT / UNet Quant</label>
              <select id="sel-diff-quant"></select>
            </div>
            <div class="three-col">
              <div class="field">
                <label for="inp-width">Width</label>
                <input id="inp-width" type="number" step="64" min="256" max="4096" />
              </div>
              <div class="field">
                <label for="inp-height">Height</label>
                <input id="inp-height" type="number" step="64" min="256" max="4096" />
              </div>
              <div class="field">
                <label for="inp-frames">Frames</label>
                <input id="inp-frames" type="number" step="1" min="1" max="257" />
              </div>
            </div>
            <label class="toggle-row">
              <span>Tiled VAE Decode (0.35x Latents)</span>
              <input id="chk-tiled-vae" type="checkbox" />
            </label>
            <label class="toggle-row">
              <span>Offload Text Encoders to CPU RAM</span>
              <input id="chk-offload-te" type="checkbox" />
            </label>
          </div>
        </section>
      </aside>

      <main class="main-stack">
        <section class="card">
          <h2 class="card-title">
            <span>VRAM Allocation &amp; OOM Risk</span>
            <span id="oom-badge" class="badge"></span>
          </h2>
          <div class="kpi-grid" id="kpi-grid"></div>
          <div class="vram-bar-wrap">
            <div class="vram-bar-track" id="vram-bar-track"></div>
            <div class="cap-marker" id="cap-marker" title="Available VRAM Budget"></div>
          </div>
          <div class="legend" id="vram-legend"></div>
        </section>

        <section id="panel-roofline" class="card">
          <h2 class="card-title">
            <span>Decode Roofline (Memory-Bandwidth vs Compute)</span>
            <span id="bottleneck-badge" class="pill"></span>
          </h2>
          <canvas id="roofline-canvas" class="roofline-canvas"></canvas>
        </section>

        <section id="panel-commands" class="card">
          <h2 class="card-title">Ready-to-Run Runtime Commands</h2>
          <div class="tabs">
            <button class="tab-btn active" data-tab="ollama" type="button">Ollama</button>
            <button class="tab-btn" data-tab="llama_cpp" type="button">llama.cpp</button>
            <button class="tab-btn" data-tab="vllm" type="button">vLLM</button>
          </div>
          <div class="cmd-box">
            <code id="cmd-output"></code>
            <button id="btn-copy-cmd" class="copy-btn" type="button">Copy</button>
          </div>
        </section>
      </main>
    </div>
  </div>
`;

const selGpu = document.getElementById("sel-gpu") as HTMLSelectElement;
const inpVram = document.getElementById("inp-vram") as HTMLInputElement;
const inpOsRes = document.getElementById("inp-os-res") as HTMLInputElement;
const inpBw = document.getElementById("inp-bw") as HTMLInputElement;
const inpTflops = document.getElementById("inp-tflops") as HTMLInputElement;

const selLlm = document.getElementById("sel-llm") as HTMLSelectElement;
const selQuant = document.getElementById("sel-quant") as HTMLSelectElement;
const selKvQuant = document.getElementById("sel-kv-quant") as HTMLSelectElement;
const rngCtx = document.getElementById("rng-ctx") as HTMLInputElement;
const lblCtx = document.getElementById("lbl-ctx")!;
const rngBatch = document.getElementById("rng-batch") as HTMLInputElement;
const lblBatch = document.getElementById("lbl-batch")!;
const chkFa = document.getElementById("chk-fa") as HTMLInputElement;

const selDiff = document.getElementById("sel-diff") as HTMLSelectElement;
const selDiffQuant = document.getElementById("sel-diff-quant") as HTMLSelectElement;
const inpWidth = document.getElementById("inp-width") as HTMLInputElement;
const inpHeight = document.getElementById("inp-height") as HTMLInputElement;
const inpFrames = document.getElementById("inp-frames") as HTMLInputElement;
const chkTiledVae = document.getElementById("chk-tiled-vae") as HTMLInputElement;
const chkOffloadTe = document.getElementById("chk-offload-te") as HTMLInputElement;

for (const gpu of Object.values(GPU_PRESETS)) {
  selGpu.appendChild(el("option", { value: gpu.id }, gpu.name));
}
for (const llm of Object.values(LLM_PRESETS)) {
  selLlm.appendChild(el("option", { value: llm.id }, llm.name));
}
for (const diff of Object.values(DIFFUSION_PRESETS)) {
  selDiff.appendChild(el("option", { value: diff.id }, diff.name));
}
for (const q of Object.keys(BPW_MAP) as WeightQuant[]) {
  selQuant.appendChild(el("option", { value: q }, `${q} (${BPW_MAP[q]} bpw)`));
  selDiffQuant.appendChild(el("option", { value: q }, `${q} (${BPW_MAP[q]} bpw)`));
}
for (const kv of Object.keys(KV_BYTES_PER_ELEM) as KvQuant[]) {
  selKvQuant.appendChild(el("option", { value: kv }, `${kv.toUpperCase()} (${KV_BYTES_PER_ELEM[kv]} B/elem)`));
}

function syncControlsFromState(): void {
  selGpu.value = state.gpuId;
  inpVram.value = String(state.gpuVramGiB);
  inpOsRes.value = String(state.gpuOsReserveGiB);
  inpBw.value = String(state.gpuBwGBps);
  inpTflops.value = String(state.gpuTflops);

  selLlm.value = state.llmId;
  selQuant.value = state.quant;
  selKvQuant.value = state.kvQuant;
  rngCtx.max = String(LLM_PRESETS[state.llmId].max_context);
  rngCtx.value = String(Math.min(state.ctxLen, LLM_PRESETS[state.llmId].max_context));
  rngBatch.value = String(state.batchSize);
  chkFa.checked = state.flashAttention;

  selDiff.value = state.diffId;
  selDiffQuant.value = state.diffQuant;
  inpWidth.value = String(state.width);
  inpHeight.value = String(state.height);
  inpFrames.value = String(state.frames);
  chkTiledVae.checked = state.tiledVae;
  chkOffloadTe.checked = state.offloadTextEncoder;
}

function drawRoofline(
  bwGBps: number,
  peakTflops: number,
  opAI: number,
  opPerfTflops: number,
  estTokS: number,
  ridgePoint: number,
): void {
  const canvas = document.getElementById("roofline-canvas") as HTMLCanvasElement;
  const rect = canvas.getBoundingClientRect();
  const dpr = Math.max(1, window.devicePixelRatio || 1);
  const w = Math.max(300, Math.floor(rect.width));
  const h = 260;
  canvas.width = Math.floor(w * dpr);
  canvas.height = Math.floor(h * dpr);

  const ctx = canvas.getContext("2d");
  if (!ctx) return;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

  ctx.fillStyle = "#060a12";
  ctx.fillRect(0, 0, w, h);

  const pad = { left: 58, right: 24, top: 24, bottom: 38 };
  const plotW = w - pad.left - pad.right;
  const plotH = h - pad.top - pad.bottom;

  const effBwGBps = bwGBps * 0.8;
  const effPeakTflops = peakTflops * 0.6;

  const minLogX = -0.3; // ~0.5 FLOP/B
  const maxLogX = Math.max(2.6, Math.log10(Math.max(ridgePoint * 4, opAI * 4, 200)));
  const maxPerf = effPeakTflops * 1.4;
  const minLogY = Math.log10(Math.max(0.05, Math.min(opPerfTflops * 0.3, effBwGBps * 0.5 / 1000)));
  const maxLogY = Math.log10(maxPerf);

  const mapX = (ai: number) => {
    const lx = Math.log10(Math.max(0.5, ai));
    return pad.left + ((lx - minLogX) / (maxLogX - minLogX)) * plotW;
  };
  const mapY = (tflops: number) => {
    const ly = Math.log10(Math.max(1e-3, tflops));
    return pad.top + plotH - ((ly - minLogY) / (maxLogY - minLogY)) * plotH;
  };

  // Grid lines
  ctx.strokeStyle = "rgba(148, 163, 184, 0.14)";
  ctx.lineWidth = 1;
  ctx.font = "11px ui-monospace, monospace";
  ctx.fillStyle = "#64748b";

  for (const tick of [1, 2, 5, 10, 20, 50, 100, 200, 500]) {
    const lx = Math.log10(tick);
    if (lx >= minLogX && lx <= maxLogX) {
      const px = mapX(tick);
      ctx.beginPath();
      ctx.moveTo(px, pad.top);
      ctx.lineTo(px, pad.top + plotH);
      ctx.stroke();
      ctx.fillText(`${tick}`, px - 8, pad.top + plotH + 16);
    }
  }
  for (const tickY of [0.1, 0.5, 1, 5, 10, 50, 100, 500]) {
    const ly = Math.log10(tickY);
    if (ly >= minLogY && ly <= maxLogY) {
      const py = mapY(tickY);
      ctx.beginPath();
      ctx.moveTo(pad.left, py);
      ctx.lineTo(pad.left + plotW, py);
      ctx.stroke();
      ctx.fillText(`${tickY}`, 8, py + 4);
    }
  }

  // Roofline curve
  ctx.strokeStyle = "#22d3ee";
  ctx.lineWidth = 2.5;
  ctx.beginPath();
  const steps = 120;
  for (let i = 0; i <= steps; i++) {
    const lx = minLogX + (i / steps) * (maxLogX - minLogX);
    const ai = 10 ** lx;
    const attainable = Math.min(effPeakTflops, (effBwGBps * ai) / 1000);
    const px = mapX(ai);
    const py = mapY(attainable);
    if (i === 0) ctx.moveTo(px, py);
    else ctx.lineTo(px, py);
  }
  ctx.stroke();

  // Ridge point marker
  const rx = mapX(ridgePoint);
  const ry = mapY(effPeakTflops);
  ctx.setLineDash([4, 4]);
  ctx.strokeStyle = "rgba(168, 85, 247, 0.65)";
  ctx.beginPath();
  ctx.moveTo(rx, pad.top + plotH);
  ctx.lineTo(rx, ry);
  ctx.stroke();
  ctx.setLineDash([]);

  ctx.fillStyle = "#c084fc";
  ctx.fillText(`Ridge ${ridgePoint.toFixed(1)} FLOP/B`, Math.min(rx + 6, w - 135), Math.max(ry - 8, 16));

  // Operating point
  const ox = mapX(opAI);
  const oy = mapY(opPerfTflops);
  ctx.fillStyle = "#10b981";
  ctx.beginPath();
  ctx.arc(ox, oy, 6, 0, Math.PI * 2);
  ctx.fill();
  ctx.strokeStyle = "#ecfdf5";
  ctx.lineWidth = 2;
  ctx.stroke();

  ctx.fillStyle = "#e2e8f0";
  ctx.fillText(
    `Op: ${opAI.toFixed(2)} FLOP/B (${estTokS.toFixed(1)} tok/s)`,
    Math.min(ox + 10, w - 210),
    Math.max(oy - 10, 20),
  );

  // Axis labels
  ctx.fillStyle = "#94a3b8";
  ctx.fillText("Arithmetic Intensity (FLOPs / Byte)", pad.left + plotW / 2 - 105, h - 6);
  ctx.fillText("TFLOP/s", 6, 14);
}

function render(): void {
  const gpuPreset = GPU_PRESETS[state.gpuId];
  document.getElementById("gpu-arch-badge")!.textContent = gpuPreset.architecture;

  const isLlm = state.mode === "llm";
  document.getElementById("btn-mode-llm")!.classList.toggle("active", isLlm);
  document.getElementById("btn-mode-diff")!.classList.toggle("active", !isLlm);
  document.getElementById("panel-llm-controls")!.classList.toggle("hidden", !isLlm);
  document.getElementById("panel-diff-controls")!.classList.toggle("hidden", isLlm);
  document.getElementById("panel-roofline")!.classList.toggle("hidden", !isLlm);
  document.getElementById("panel-commands")!.classList.toggle("hidden", !isLlm);

  const kpiGrid = document.getElementById("kpi-grid")!;
  const barTrack = document.getElementById("vram-bar-track")!;
  const legend = document.getElementById("vram-legend")!;
  const oomBadge = document.getElementById("oom-badge")!;
  const capMarker = document.getElementById("cap-marker")!;

  if (isLlm) {
    const model = LLM_PRESETS[state.llmId];
    document.getElementById("llm-moe-badge")!.textContent = model.is_moe
      ? `MoE (${model.active_params_B}B active)`
      : `${model.total_params_B}B Dense`;

    lblCtx.textContent = state.ctxLen.toLocaleString();
    lblBatch.textContent = String(state.batchSize);

    const est = calculateLlmVram({
      total_params_B: model.total_params_B,
      active_params_B: model.active_params_B,
      num_layers: model.num_layers,
      num_kv_heads: model.num_kv_heads,
      head_dim: model.head_dim,
      hidden_dim: model.hidden_dim,
      gpu_vram_GiB: state.gpuVramGiB,
      memory_bandwidth_GBps: state.gpuBwGBps,
      peak_fp16_tflops: state.gpuTflops,
      os_reserve_GiB: state.gpuOsReserveGiB,
      quant: state.quant,
      kv_quant: state.kvQuant,
      ctx_len: state.ctxLen,
      batch_size: state.batchSize,
    });

    oomBadge.className = `badge badge-${est.oom_risk}`;
    oomBadge.textContent = `${est.oom_risk} (${(est.utilization * 100).toFixed(1)}%)`;

    kpiGrid.innerHTML = `
      <div class="kpi">
        <div class="k-label">Total VRAM</div>
        <div class="k-val">${est.total_vram_GiB.toFixed(2)} GiB</div>
        <div class="k-sub">Budget: ${est.available_vram_GiB.toFixed(2)} GiB</div>
      </div>
      <div class="kpi">
        <div class="k-label">Headroom</div>
        <div class="k-val" style="color:${est.headroom_GiB >= 0 ? "#10b981" : "#f43f5e"}">${est.headroom_GiB >= 0 ? "+" : ""}${est.headroom_GiB.toFixed(2)} GiB</div>
        <div class="k-sub">GPU Layers: ${est.suggested_gpu_layers}/${est.max_layers}</div>
      </div>
      <div class="kpi">
        <div class="k-label">Decode Speed</div>
        <div class="k-val" style="color:#22d3ee">${est.est_tok_s.toFixed(1)} tok/s</div>
        <div class="k-sub">${est.per_seq_tok_s.toFixed(1)} tok/s per seq</div>
      </div>
      <div class="kpi">
        <div class="k-label">KV-Cache Footprint</div>
        <div class="k-val" style="color:#a855f7">${est.kv_GiB.toFixed(2)} GiB</div>
        <div class="k-sub">GQA ${model.num_kv_heads}/${model.num_attention_heads} heads</div>
      </div>
    `;

    const denom = Math.max(est.available_vram_GiB, est.total_vram_GiB) * 1.05;
    const pct = (v: number) => `${Math.max(0, (v / denom) * 100).toFixed(2)}%`;
    barTrack.innerHTML = `
      <div class="seg seg-weights" style="width:${pct(est.weights_GiB)}" title="Weights"></div>
      <div class="seg seg-kv" style="width:${pct(est.kv_GiB)}" title="KV-Cache"></div>
      <div class="seg seg-act" style="width:${pct(est.activations_GiB)}" title="Activations"></div>
      <div class="seg seg-ovh" style="width:${pct(est.runtime_overhead_GiB)}" title="CUDA Overhead"></div>
    `;
    capMarker.style.left = pct(est.available_vram_GiB);

    legend.innerHTML = `
      <span class="legend-item"><span class="dot" style="background:#22d3ee"></span>Weights: ${est.weights_GiB.toFixed(2)} GiB</span>
      <span class="legend-item"><span class="dot" style="background:#a855f7"></span>KV-Cache: ${est.kv_GiB.toFixed(2)} GiB</span>
      <span class="legend-item"><span class="dot" style="background:#10b981"></span>Activations: ${est.activations_GiB.toFixed(2)} GiB</span>
      <span class="legend-item"><span class="dot" style="background:#f59e0b"></span>Runtime: ${est.runtime_overhead_GiB.toFixed(2)} GiB</span>
    `;

    document.getElementById("bottleneck-badge")!.textContent =
      est.bottleneck === "memory-bandwidth" ? "Memory-Bandwidth Bound" : "Compute Bound";

    const opPerfTflops = (est.est_tok_s * 2.0 * model.active_params_B * 1e9) / 1e12;
    drawRoofline(
      state.gpuBwGBps,
      state.gpuTflops,
      est.arithmetic_intensity * state.batchSize,
      opPerfTflops,
      est.est_tok_s,
      est.ridge_point,
    );

    const cmds = generateRuntimeCommands(
      model,
      est,
      state.ctxLen,
      state.kvQuant,
      state.batchSize,
      state.flashAttention,
    );
    document.getElementById("cmd-output")!.textContent = cmds[state.cmdTab];
  } else {
    const diff = DIFFUSION_PRESETS[state.diffId];
    document.getElementById("diff-type-badge")!.textContent = diff.is_video ? "Video DiT" : "Image DiT/UNet";

    const est = calculateDiffusionVram({
      dit_unet_params_B: diff.dit_unet_params_B,
      text_encoders_GiB: diff.text_encoders_GiB,
      vae_GiB: diff.vae_GiB,
      gpu_vram_GiB: state.gpuVramGiB,
      os_reserve_GiB: state.gpuOsReserveGiB,
      quant: state.diffQuant,
      width: state.width,
      height: state.height,
      frames: state.frames,
      batch_size: 1,
      tiled_vae: state.tiledVae,
      offload_text_encoder: state.offloadTextEncoder,
    });

    oomBadge.className = `badge badge-${est.oom_risk}`;
    oomBadge.textContent = `${est.oom_risk} (${(est.utilization * 100).toFixed(1)}%)`;

    kpiGrid.innerHTML = `
      <div class="kpi">
        <div class="k-label">Total VRAM</div>
        <div class="k-val">${est.total_vram_GiB.toFixed(2)} GiB</div>
        <div class="k-sub">Budget: ${est.available_vram_GiB.toFixed(2)} GiB</div>
      </div>
      <div class="kpi">
        <div class="k-label">DiT / UNet</div>
        <div class="k-val" style="color:#22d3ee">${est.dit_unet_GiB.toFixed(2)} GiB</div>
        <div class="k-sub">${diff.dit_unet_params_B}B @ ${state.diffQuant}</div>
      </div>
      <div class="kpi">
        <div class="k-label">Latent Grid</div>
        <div class="k-val" style="color:#10b981">${est.latent_activations_GiB.toFixed(2)} GiB</div>
        <div class="k-sub">${est.t_lat}×${est.h_lat.toFixed(0)}×${est.w_lat.toFixed(0)}</div>
      </div>
      <div class="kpi">
        <div class="k-label">Text Enc + VAE</div>
        <div class="k-val" style="color:#a855f7">${(est.text_encoders_GiB + est.vae_GiB).toFixed(2)} GiB</div>
        <div class="k-sub">${state.offloadTextEncoder ? "Text Enc Offloaded" : "On-GPU Encoders"}</div>
      </div>
    `;

    const denom = Math.max(est.available_vram_GiB, est.total_vram_GiB) * 1.05;
    const pct = (v: number) => `${Math.max(0, (v / denom) * 100).toFixed(2)}%`;
    barTrack.innerHTML = `
      <div class="seg seg-weights" style="width:${pct(est.dit_unet_GiB)}"></div>
      <div class="seg seg-kv" style="width:${pct(est.text_encoders_GiB + est.vae_GiB)}"></div>
      <div class="seg seg-act" style="width:${pct(est.latent_activations_GiB)}"></div>
      <div class="seg seg-ovh" style="width:${pct(est.runtime_overhead_GiB)}"></div>
    `;
    capMarker.style.left = pct(est.available_vram_GiB);

    legend.innerHTML = `
      <span class="legend-item"><span class="dot" style="background:#22d3ee"></span>DiT/UNet: ${est.dit_unet_GiB.toFixed(2)} GiB</span>
      <span class="legend-item"><span class="dot" style="background:#a855f7"></span>TextEnc+VAE: ${(est.text_encoders_GiB + est.vae_GiB).toFixed(2)} GiB</span>
      <span class="legend-item"><span class="dot" style="background:#10b981"></span>Latents: ${est.latent_activations_GiB.toFixed(2)} GiB</span>
      <span class="legend-item"><span class="dot" style="background:#f59e0b"></span>Runtime: ${est.runtime_overhead_GiB.toFixed(2)} GiB</span>
    `;
  }
}

document.getElementById("btn-mode-llm")!.addEventListener("click", () => {
  state.mode = "llm";
  render();
});
document.getElementById("btn-mode-diff")!.addEventListener("click", () => {
  state.mode = "diffusion";
  render();
});

selGpu.addEventListener("change", () => {
  const g = GPU_PRESETS[selGpu.value];
  state.gpuId = g.id;
  state.gpuVramGiB = g.vram_GiB;
  state.gpuBwGBps = g.memory_bandwidth_GBps;
  state.gpuTflops = g.peak_fp16_tflops;
  state.gpuOsReserveGiB = g.os_reserve_GiB;
  syncControlsFromState();
  render();
});

inpVram.addEventListener("input", () => {
  state.gpuVramGiB = Math.max(1, Number(inpVram.value) || 8);
  render();
});
inpOsRes.addEventListener("input", () => {
  state.gpuOsReserveGiB = Math.max(0, Number(inpOsRes.value) || 0);
  render();
});
inpBw.addEventListener("input", () => {
  state.gpuBwGBps = Math.max(10, Number(inpBw.value) || 272);
  render();
});
inpTflops.addEventListener("input", () => {
  state.gpuTflops = Math.max(1, Number(inpTflops.value) || 15);
  render();
});

selLlm.addEventListener("change", () => {
  state.llmId = selLlm.value;
  state.ctxLen = Math.min(state.ctxLen, LLM_PRESETS[state.llmId].max_context);
  syncControlsFromState();
  render();
});
selQuant.addEventListener("change", () => {
  state.quant = selQuant.value as WeightQuant;
  render();
});
selKvQuant.addEventListener("change", () => {
  state.kvQuant = selKvQuant.value as KvQuant;
  render();
});
rngCtx.addEventListener("input", () => {
  state.ctxLen = Number(rngCtx.value);
  render();
});
rngBatch.addEventListener("input", () => {
  state.batchSize = Number(rngBatch.value);
  render();
});
chkFa.addEventListener("change", () => {
  state.flashAttention = chkFa.checked;
  render();
});

document.getElementById("btn-fit-ctx")!.addEventListener("click", () => {
  const model = LLM_PRESETS[state.llmId];
  const fitted = findMaxContextLength(
    {
      total_params_B: model.total_params_B,
      active_params_B: model.active_params_B,
      num_layers: model.num_layers,
      num_kv_heads: model.num_kv_heads,
      head_dim: model.head_dim,
      hidden_dim: model.hidden_dim,
      gpu_vram_GiB: state.gpuVramGiB,
      memory_bandwidth_GBps: state.gpuBwGBps,
      peak_fp16_tflops: state.gpuTflops,
      os_reserve_GiB: state.gpuOsReserveGiB,
      quant: state.quant,
      kv_quant: state.kvQuant,
      batch_size: state.batchSize,
    },
    model.max_context,
    0.95,
  );
  if (fitted > 0) {
    state.ctxLen = fitted;
    syncControlsFromState();
    render();
  }
});

selDiff.addEventListener("change", () => {
  const d = DIFFUSION_PRESETS[selDiff.value];
  state.diffId = d.id;
  state.width = d.default_width;
  state.height = d.default_height;
  state.frames = d.default_frames;
  syncControlsFromState();
  render();
});
selDiffQuant.addEventListener("change", () => {
  state.diffQuant = selDiffQuant.value as WeightQuant;
  render();
});
inpWidth.addEventListener("input", () => {
  state.width = Math.max(256, Number(inpWidth.value) || 1024);
  render();
});
inpHeight.addEventListener("input", () => {
  state.height = Math.max(256, Number(inpHeight.value) || 1024);
  render();
});
inpFrames.addEventListener("input", () => {
  state.frames = Math.max(1, Number(inpFrames.value) || 1);
  render();
});
chkTiledVae.addEventListener("change", () => {
  state.tiledVae = chkTiledVae.checked;
  render();
});
chkOffloadTe.addEventListener("change", () => {
  state.offloadTextEncoder = chkOffloadTe.checked;
  render();
});

for (const btn of Array.from(document.querySelectorAll<HTMLButtonElement>(".tab-btn"))) {
  btn.addEventListener("click", () => {
    state.cmdTab = btn.dataset.tab as CmdTab;
    for (const b of Array.from(document.querySelectorAll<HTMLButtonElement>(".tab-btn"))) {
      b.classList.toggle("active", b === btn);
    }
    render();
  });
}

document.getElementById("btn-copy-cmd")!.addEventListener("click", async () => {
  const txt = document.getElementById("cmd-output")!.textContent || "";
  try {
    await navigator.clipboard.writeText(txt);
    const btn = document.getElementById("btn-copy-cmd")!;
    btn.textContent = "Copied!";
    setTimeout(() => {
      btn.textContent = "Copy";
    }, 1200);
  } catch {
    // Clipboard unavailable in insecure context
  }
});

window.addEventListener("resize", () => render());

syncControlsFromState();
render();
