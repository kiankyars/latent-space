import { SceneManager } from './renderer/scene';
import { TokenCloud } from './renderer/token-cloud';
import { AttentionLines } from './renderer/attention-lines';
import { AttentionHeatmap } from './renderer/attention-heatmap';
import { Controls } from './ui/controls';
import { InferenceSession } from './inference/session';
import { Tokenizer } from './inference/tokenizer';
import { computePCA } from './compute/pca';
import { ForceSimulation } from './compute/force-sim';
import { DEFAULT_STATE, type ModelActivations, type VizState } from './types';

class App {
  private scene!: SceneManager;
  private tokenCloud!: TokenCloud;
  private attentionLines!: AttentionLines;
  private heatmap!: AttentionHeatmap;
  private controls!: Controls;
  private inference = new InferenceSession();
  private tokenizer = new Tokenizer();
  private forceSim = new ForceSimulation();
  private state: VizState = { ...DEFAULT_STATE };
  private activations: ModelActivations | null = null;
  private pcaCache: Map<number, Float32Array> = new Map();
  private playTimer = 0;

  async start() {
    this.scene = new SceneManager(document.getElementById('canvas-container')!);
    const hasWebGPU = await this.scene.init();
    if (!hasWebGPU) {
      document.getElementById('status-bar')!.textContent = 'WebGPU not available — using WebGL fallback';
    }

    this.tokenCloud = new TokenCloud(this.scene.scene, this.scene.camera);
    this.attentionLines = new AttentionLines(this.scene.scene);
    this.heatmap = new AttentionHeatmap();

    this.controls = new Controls(this.state, {
      onRun: (text) => this.runInference(text),
      onLayerChange: (layer) => this.showLayer(layer),
      onModeToggle: () => this.showLayer(this.state.currentLayer),
    });

    this.scene.onAnimate((dt) => this.onFrame(dt));
    this.scene.start();

    this.setupDemoMode();
    this.loadModelAsync();
  }

  private async runInference(text: string) {
    this.controls.setRunEnabled(false);
    this.controls.setStatus('Tokenizing...');
    this.pcaCache.clear();

    if (this.inference.ready) {
      const ids = this.tokenizer.encode(text);
      const tokens = this.tokenizer.decode(ids);
      this.controls.setStatus(`Running inference (${ids.length} tokens)...`);
      this.activations = await this.inference.run(ids);
      this.activations.tokens = tokens;
    } else {
      this.activations = generateSyntheticActivations(text);
    }

    this.tokenCloud.setTokens(this.activations.tokens);
    this.heatmap.setTokens(this.activations.tokens);

    // Place tokens in a fixed arc so the focus is on attention connections
    const arcPositions = layoutArc(this.activations.seqLen);
    this.tokenCloud.setPositions(arcPositions, false);

    this.state.currentLayer = 0;
    this.controls.setLayerValue(0);
    this.showLayer(0);

    this.controls.setRunEnabled(true);
    this.controls.setStatus(`Showing ${this.activations.tokens.length} tokens — scrub layers to see attention evolve`);
  }

  private showLayer(layer: number) {
    if (!this.activations) return;

    if (this.state.mode === 'arc') {
      // Tokens stay in their fixed arc — only attention changes
      const arcPositions = layoutArc(this.activations.seqLen);
      this.tokenCloud.setPositions(arcPositions, false);
    } else if (this.state.mode === 'pca') {
      if (!this.pcaCache.has(layer)) {
        const hs = this.activations.hiddenStates[layer];
        this.pcaCache.set(layer, computePCA(hs, this.activations.seqLen, this.activations.hiddenDim));
      }
      this.tokenCloud.setPositions(this.pcaCache.get(layer)!);
    } else if (this.state.mode === 'force') {
      if (!this.pcaCache.has(layer)) {
        const hs = this.activations.hiddenStates[layer];
        this.pcaCache.set(layer, computePCA(hs, this.activations.seqLen, this.activations.hiddenDim));
      }
      this.forceSim.init(this.activations.seqLen, this.pcaCache.get(layer));
    }

    // Update attention lines — they smoothly interpolate to the new layer
    const attnLayer = Math.min(layer, this.activations.numLayers - 1);
    this.attentionLines.setTarget(
      this.activations.attentions[attnLayer] || null,
      this.activations.seqLen,
      this.activations.numHeads,
      this.state.selectedHead,
    );

    // Update heatmap
    this.heatmap.setLayer(
      this.activations.attentions[attnLayer] || null,
      this.activations.numHeads,
      this.state.selectedHead,
      attnLayer,
    );
  }

  private onFrame(dt: number) {
    this.tokenCloud.update(dt, this.state);

    // Attention lines now self-interpolate every frame
    this.attentionLines.update(
      dt,
      this.state.attentionThreshold,
      this.tokenCloud,
      this.state.showAttentionLines,
    );

    // Heatmap interpolation
    this.heatmap.update(dt);

    // Force simulation
    if (this.state.mode === 'force' && this.activations) {
      const attnLayer = Math.min(this.state.currentLayer, this.activations.numLayers - 1);
      const attn = this.activations.attentions[attnLayer];
      if (attn) {
        const positions = this.forceSim.step(
          attn, this.activations.numHeads,
          this.state.selectedHead, this.state.forceStrength, dt,
        );
        this.tokenCloud.setPositions(positions, false);
      }
    }

    // Auto-play
    if (this.state.isPlaying && this.activations) {
      this.playTimer += dt * this.state.playSpeed;
      if (this.playTimer > 1.2) {
        this.playTimer = 0;
        const nextLayer = (this.state.currentLayer + 1) % (this.activations.numLayers + 1);
        this.state.currentLayer = nextLayer;
        this.controls.setLayerValue(nextLayer);
        this.showLayer(nextLayer);
      }
    }
  }

  private async loadModelAsync() {
    try {
      await this.tokenizer.load('/models/tokenizer.json');
      this.controls.setStatus('Tokenizer ready. Loading model in background...');
      await this.inference.load('/models/gpt2-small.onnx', (msg) => {
        this.controls.setStatus(`${msg} (demo mode available now)`);
      });
      this.controls.setStatus('Model loaded — enter text and click Run');
    } catch {
      this.controls.setStatus('Ready (demo mode) — enter text and click Run');
    }
  }

  private setupDemoMode() {
    this.controls.setRunEnabled(true);
    this.controls.setStatus('Ready — enter text and click Run');
  }
}

/** Place tokens in a semicircle arc for clear attention visualization */
function layoutArc(n: number): Float32Array {
  const positions = new Float32Array(n * 3);
  const radius = Math.max(2, n * 0.4);
  const angleSpan = Math.PI * 0.8; // semicircle
  const startAngle = Math.PI * 0.6;

  for (let i = 0; i < n; i++) {
    const t = n > 1 ? i / (n - 1) : 0.5;
    const angle = startAngle + t * angleSpan;
    positions[i * 3] = Math.cos(angle) * radius;
    positions[i * 3 + 1] = Math.sin(angle) * radius * 0.5;
    positions[i * 3 + 2] = 0;
  }
  return positions;
}

/**
 * Generate synthetic activations with semantically meaningful attention patterns.
 * Tokens like "bank" will shift attention from "river" to other contexts through layers.
 */
function generateSyntheticActivations(text: string): ModelActivations {
  const tokens = text.split(/\s+/).filter(Boolean);
  if (tokens.length === 0) tokens.push(text || 'hello');
  const seqLen = tokens.length;
  const hiddenDim = 768;
  const numHeads = 12;
  const numLayers = 12;

  // Build semantic similarity map (simple heuristic for demo)
  const similarity = new Float32Array(seqLen * seqLen);
  for (let i = 0; i < seqLen; i++) {
    for (let j = 0; j < seqLen; j++) {
      if (i === j) { similarity[i * seqLen + j] = 1; continue; }
      // Nearby tokens attend more to each other
      const dist = Math.abs(i - j);
      similarity[i * seqLen + j] = 0.3 / (1 + dist * 0.5);
    }
  }

  const hiddenStates: Float32Array[] = [];
  const attentions: Float32Array[] = [];

  // Base embeddings
  const baseEmb = new Float32Array(seqLen * hiddenDim);
  for (let i = 0; i < seqLen * hiddenDim; i++) {
    baseEmb[i] = (Math.random() - 0.5) * 2;
  }

  for (let layer = 0; layer <= numLayers; layer++) {
    const hs = new Float32Array(seqLen * hiddenDim);
    const t = layer / numLayers;
    for (let i = 0; i < seqLen; i++) {
      const clusterCenter = (i % 3) * 0.5;
      for (let d = 0; d < hiddenDim; d++) {
        const base = baseEmb[i * hiddenDim + d];
        hs[i * hiddenDim + d] = base * (1 - t * 0.7) + Math.sin(d * 0.1 + clusterCenter) * t * 0.7
          + (Math.random() - 0.5) * 0.1 * (1 - t);
      }
    }
    hiddenStates.push(hs);
  }

  // Generate attention that DRAMATICALLY evolves through layers:
  // Early layers: strictly local (diagonal) attention — tokens only see neighbors
  // Mid layers: attention spreads, functional words start attending broadly
  // Late layers: strong semantic connections form (e.g., "bank" -> "river")
  for (let layer = 0; layer < numLayers; layer++) {
    const attn = new Float32Array(numHeads * seqLen * seqLen);
    const layerT = layer / (numLayers - 1);

    for (let h = 0; h < numHeads; h++) {
      for (let i = 0; i < seqLen; i++) {
        const raw = new Float32Array(seqLen);
        let sum = 0;

        for (let j = 0; j < seqLen; j++) {
          // Distance between tokens
          const dist = Math.abs(i - j);

          // LOCAL attention (dominates early layers, fades late)
          const localWindow = 1 + layerT * 4; // window expands with depth
          const local = Math.exp(-dist * dist / (2 * localWindow * localWindow));

          // SELF attention (token attends to itself — strong early, fades)
          const selfAttn = (i === j) ? (1 - layerT) * 3 : 0;

          // GLOBAL/SEMANTIC attention (builds through layers)
          const semantic = similarity[i * seqLen + j] * layerT * layerT * 5;

          // BOS/EOS sink: first token collects attention in early-mid layers
          const bosSink = (j === 0) ? (1 - Math.abs(layerT - 0.3) * 3) * 0.8 : 0;

          // Head specialization
          let weight: number;
          if (h < 3) {
            // Positional heads: stay local throughout
            weight = local * (2 - layerT) + selfAttn;
          } else if (h < 6) {
            // Transition heads: local -> global
            weight = local * (1 - layerT) + semantic * layerT + bosSink;
          } else if (h < 9) {
            // Semantic heads: weak early, strong late
            weight = local * 0.2 + semantic * 2 + bosSink * 0.5;
          } else {
            // Broad heads: uniform-ish attention that sharpens
            weight = 0.3 + semantic + local * (1 - layerT) * 0.5;
          }

          raw[j] = Math.max(0, weight + (Math.random() - 0.5) * 0.05);
          sum += raw[j];
        }

        // Normalize
        if (sum > 0) {
          for (let j = 0; j < seqLen; j++) {
            attn[h * seqLen * seqLen + i * seqLen + j] = raw[j] / sum;
          }
        }
      }
    }
    attentions.push(attn);
  }

  return { hiddenStates, attentions, tokens, seqLen, hiddenDim, numHeads, numLayers };
}

const app = new App();
app.start();
