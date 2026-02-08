# Technical breakdown: Latent Space Visualizer

## Overview

Browser-first app that visualizes **transformer latent space and attention** for GPT-2–style models. Users enter text, run inference (or use synthetic demo data), then scrub layers to see hidden states and attention evolve. Supports **DistilGPT-2** (6L) and **GPT-2 Small** (12L) via ONNX in the browser.

---

## Stack

| Layer | Tech |
|-------|------|
| Build | Vite 7, TypeScript 5.9 |
| 3D | Three.js (WebGL2); WebGPU check for future) |
| Inference | ONNX Runtime Web (WASM backend) |
| UI | Tweakpane (controls), vanilla DOM (input, layer slider, status) |
| Model export | Python: `transformers`, `optimum`, PyTorch → ONNX |

Headers: `Cross-Origin-Opener-Policy`, `Cross-Origin-Embedder-Policy` for shared-array / future WebGPU. `onnxruntime-web` excluded from Vite pre-bundling.

---

## Data flow

```
User text
  → Tokenizer (BPE, vocab + merges from JSON)
  → input_ids: number[]
  → InferenceSession.run() OR generateSyntheticActivations()
  → ModelActivations { hiddenStates[], attentions[], tokens, seqLen, hiddenDim, numHeads, numLayers }
  → Per-layer view:
       • Arc mode: fixed semicircle positions; attention lines + heatmap update
       • PCA mode: computePCA(hiddenStates[layer]) → 3D positions
       • Force mode: ForceSimulation.step(attention) → 3D positions
  → TokenCloud (instanced spheres + labels), AttentionLines (arcs), AttentionHeatmap (2D grid)
```

---

## Repo layout

```
viz/
├── index.html              # Single canvas + overlays (input, controls, layer slider, status, heatmap container)
├── vite.config.ts          # COOP/COEP, exclude onnxruntime-web, assetsInclude .onnx
├── src/
│   ├── main.ts             # App: orchestration, runInference, showLayer, onFrame, loadModelAsync, synthetic data
│   ├── types.ts            # ModelActivations, PCAResult, VizState
│   ├── inference/
│   │   ├── session.ts      # ONNX Runtime Web: load(url), run(inputIds) → ModelActivations (infers numLayers/dim/heads from outputs)
│   │   └── tokenizer.ts    # GPT-2 BPE from tokenizer.json (vocab + merges)
│   ├── compute/
│   │   ├── pca.ts          # CPU PCA (center + power iteration, top-3 PC) → Float32Array [seqLen*3]
│   │   ├── force-sim.ts    # Force-directed layout: attention as attraction, repulsion, damping
│   │   └── tsne.ts         # Incremental t-SNE (not wired in UI; heatmap used instead)
│   ├── renderer/
│   │   ├── scene.ts        # Three scene, camera, OrbitControls, grid, ambient particles
│   │   ├── token-cloud.ts  # InstancedMesh spheres + HTML labels; lerp positions
│   │   ├── attention-lines.ts # Pool of THREE.Line arcs; weight threshold, head select, lerp to target
│   │   ├── attention-heatmap.ts # 2D canvas: attention matrix, token labels, DPR-scaled
│   │   └── tsne-panel.ts   # Unused 2D t-SNE overlay
│   └── ui/
│       └── controls.ts     # Tweakpane bindings + DOM (run, layer, play, mode, pointSize, attention, etc.)
└── model/
    ├── export_gpt2.py      # Optimum ONNX export: gpt2 | distilgpt2 → .onnx + tokenizer.json + manifest_<stem>.json
    ├── pyproject.toml      # torch, transformers, optimum, onnx, onnxruntime
    └── README.md            # uv sync, uv run python export_gpt2.py [gpt2|distilgpt2]
```

---

## Core types

- **ModelActivations**: `hiddenStates[]` (each `seqLen * hiddenDim`), `attentions[]` (each `numHeads * seqLen * seqLen`), `tokens`, `seqLen`, `hiddenDim`, `numHeads`, `numLayers`.
- **VizState**: `currentLayer`, `isPlaying`, `playSpeed`, `mode: 'arc'|'pca'|'force'`, `pointSize`, `forceStrength`, `showAttentionLines`, `attentionThreshold`, `selectedHead` (-1 = all heads), `colorScheme`.

---

## Inference path

1. **Tokenizer**: `tokenizer.json` (vocab + merges) → `encode(text)` → `input_ids`; decode for labels.
2. **Session**: Tries `distilgpt2.onnx` then `gpt2-small.onnx`. `ort.InferenceSession.create(url, { executionProviders: ['wasm'] })`. `run()` builds `input_ids` and `attention_mask` tensors, runs session, then infers `numLayers` (count of `attention_*`), `hiddenDim` (from `hidden_state_0.dims[2]`), `numHeads` (from `attention_0.dims[1]`), and fills `hiddenStates` / `attentions` from output tensors.
3. **Fallback**: If no model loaded, `generateSyntheticActivations(text)` produces same-shaped activations with layer-evolving, semantically biased attention (word groups, local → semantic).

---

## Visualization modes

- **Arc**: Tokens on a fixed semicircle; only attention (lines + heatmap) changes with layer. Default.
- **PCA**: Per-layer PCA of `hiddenStates[layer]` → 3D positions; token cloud moves through latent space.
- **Force**: PCA as initial layout; then force simulation uses attention weights as attraction; tokens move by “attention as force.”

Layer slider and play button advance `currentLayer`; `showLayer(layer)` updates positions (by mode), `attentionLines.setTarget(...)`, and `heatmap.setLayer(...)`. Lines and heatmap interpolate each frame.

---

## Model export (Python)

- **Script**: `export_gpt2.py [gpt2|distilgpt2]`. Uses `GPT2FullOutputModel` (wrapper that returns logits + every `hidden_state_*` and `attention_*`) and custom `GPT2FullOutputOnnxConfig` with dynamic `n_layer` from config.
- **Outputs**: `public/models/<stem>.onnx`, `tokenizer.json`, `manifest_<stem>.json` (num_layers, hidden_dim, num_heads, output_names). Merges external ONNX data into one file when present.
- **Verification**: Loads ONNX in onnxruntime, runs dummy input, prints shapes.

---

## Performance notes

- **Attention lines**: Pre-allocated pool of `THREE.Line` + BufferGeometry; update positions/colors in place; no per-layer TubeGeometry allocation.
- **Token cloud**: Single `InstancedMesh`; instance matrix and labels updated when tokens/positions change.
- **PCA**: Computed per layer and cached in `pcaCache`; force sim reuses PCA positions as initial layout.
- **Model size**: DistilGPT-2 ~483MB, GPT-2 Small ~623MB; WASM load can be slow; UI stays responsive via async load and demo mode.

---

## Future / deferred

- WebGPU execution provider for ONNX (session create was unreliable; WASM used).
- WebGPU compute for PCA / t-SNE.
- t-SNE panel re-enabled or replaced (currently heatmap only).
- ViT / multimodal (shared semantic space).
