import { SceneManager } from './renderer/scene';
import { TokenCloud } from './renderer/token-cloud';
import { AttentionLines } from './renderer/attention-lines';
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
  private controls!: Controls;
  private inference = new InferenceSession();
  private tokenizer = new Tokenizer();
  private forceSim = new ForceSimulation();
  private state: VizState = { ...DEFAULT_STATE };
  private activations: ModelActivations | null = null;
  private pcaCache: Map<number, Float32Array> = new Map();
  private playTimer = 0;

  async start() {
    // Init scene
    this.scene = new SceneManager(document.getElementById('canvas-container')!);
    const hasWebGPU = await this.scene.init();

    if (!hasWebGPU) {
      document.getElementById('status-bar')!.textContent = 'WebGPU not available — using WebGL fallback';
    }

    this.tokenCloud = new TokenCloud(this.scene.scene, this.scene.camera);
    this.attentionLines = new AttentionLines(this.scene.scene);

    // Init controls
    this.controls = new Controls(this.state, {
      onRun: (text) => this.runInference(text),
      onLayerChange: (layer) => this.showLayer(layer),
      onModeToggle: () => this.showLayer(this.state.currentLayer),
    });

    // Animate
    this.scene.onAnimate((dt) => this.onFrame(dt));
    this.scene.start();

    // Enable demo mode immediately while model loads in background
    this.setupDemoMode();

    // Load model in background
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
      // Demo mode: generate synthetic activations
      this.activations = generateSyntheticActivations(text);
    }

    this.tokenCloud.setTokens(this.activations.tokens);
    this.state.currentLayer = 0;
    this.controls.setLayerValue(0);
    this.showLayer(0);

    this.controls.setRunEnabled(true);
    this.controls.setStatus(`Showing ${this.activations.tokens.length} tokens — use layer slider to explore`);
  }

  private showLayer(layer: number) {
    if (!this.activations) return;

    if (this.state.mode === 'pca') {
      if (!this.pcaCache.has(layer)) {
        const hs = this.activations.hiddenStates[layer];
        const positions = computePCA(hs, this.activations.seqLen, this.activations.hiddenDim);
        this.pcaCache.set(layer, positions);
      }
      this.tokenCloud.setPositions(this.pcaCache.get(layer)!);
    } else {
      if (!this.pcaCache.has(layer)) {
        const hs = this.activations.hiddenStates[layer];
        this.pcaCache.set(layer, computePCA(hs, this.activations.seqLen, this.activations.hiddenDim));
      }
      this.forceSim.init(this.activations.seqLen, this.pcaCache.get(layer));
    }

    // Delay attention line update so it happens after token positions settle
    this.pendingAttentionUpdate = layer;
    this.attentionUpdateTimer = 0.5; // update after 0.5s
  }

  private pendingAttentionUpdate = -1;
  private attentionUpdateTimer = 0;

  private updateAttentionForLayer(layer: number) {
    if (!this.activations) return;
    const attnLayer = Math.min(layer, this.activations.numLayers - 1);
    this.attentionLines.update(
      this.activations.attentions[attnLayer] || null,
      this.activations.seqLen,
      this.activations.numHeads,
      this.state.selectedHead,
      this.state.attentionThreshold,
      this.tokenCloud,
      this.state.showAttentionLines,
    );
  }

  private onFrame(dt: number) {
    this.tokenCloud.update(dt, this.state);

    // Delayed attention line update
    if (this.pendingAttentionUpdate >= 0) {
      this.attentionUpdateTimer -= dt;
      if (this.attentionUpdateTimer <= 0) {
        this.updateAttentionForLayer(this.pendingAttentionUpdate);
        this.pendingAttentionUpdate = -1;
      }
    }

    // Force simulation continuous update
    if (this.state.mode === 'force' && this.activations) {
      const attnLayer = Math.min(this.state.currentLayer, this.activations.numLayers - 1);
      const attn = this.activations.attentions[attnLayer];
      if (attn) {
        const positions = this.forceSim.step(
          attn, this.activations.numHeads,
          this.state.selectedHead, this.state.forceStrength, dt,
        );
        this.tokenCloud.setPositions(positions, false);

        // Update attention lines periodically (not every frame)
        this.attentionLines.update(
          attn, this.activations.seqLen, this.activations.numHeads,
          this.state.selectedHead, this.state.attentionThreshold,
          this.tokenCloud, this.state.showAttentionLines,
        );
      }
    }

    // Auto-play through layers
    if (this.state.isPlaying && this.activations) {
      this.playTimer += dt * this.state.playSpeed;
      if (this.playTimer > 1.0) {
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
      // Model not available — demo mode stays active
      this.controls.setStatus('Ready (demo mode) — enter text and click Run');
    }
  }

  private setupDemoMode() {
    this.controls.setRunEnabled(true);
    this.controls.setStatus('Ready — enter text and click Run');
  }
}

/** Generate synthetic activations for demo mode (no model required) */
function generateSyntheticActivations(text: string): ModelActivations {
  const tokens = text.split(/\s+/).filter(Boolean);
  if (tokens.length === 0) tokens.push(text || 'hello');
  const seqLen = tokens.length;
  const hiddenDim = 768;
  const numHeads = 12;
  const numLayers = 12;

  const hiddenStates: Float32Array[] = [];
  const attentions: Float32Array[] = [];

  // Generate embeddings that evolve through layers
  // Tokens with similar meanings should converge
  const baseEmbeddings = new Float32Array(seqLen * hiddenDim);
  for (let i = 0; i < seqLen * hiddenDim; i++) {
    baseEmbeddings[i] = (Math.random() - 0.5) * 2;
  }

  for (let layer = 0; layer <= numLayers; layer++) {
    const hs = new Float32Array(seqLen * hiddenDim);
    const t = layer / numLayers;

    for (let i = 0; i < seqLen; i++) {
      // Gradually cluster tokens — simulate semantic convergence
      const clusterCenter = (i % 3) * 0.5;
      for (let d = 0; d < hiddenDim; d++) {
        const base = baseEmbeddings[i * hiddenDim + d];
        const clustered = base * (1 - t * 0.7) + (Math.sin(d * 0.1 + clusterCenter) * t * 0.7);
        hs[i * hiddenDim + d] = clustered + (Math.random() - 0.5) * 0.1 * (1 - t);
      }
    }
    hiddenStates.push(hs);
  }

  for (let layer = 0; layer < numLayers; layer++) {
    const attn = new Float32Array(numHeads * seqLen * seqLen);
    for (let h = 0; h < numHeads; h++) {
      for (let i = 0; i < seqLen; i++) {
        // Softmax-like distribution
        let sum = 0;
        const raw = new Float32Array(seqLen);
        for (let j = 0; j < seqLen; j++) {
          raw[j] = Math.exp(Math.random() * 2 - (Math.abs(i - j) * 0.3));
          sum += raw[j];
        }
        for (let j = 0; j < seqLen; j++) {
          attn[h * seqLen * seqLen + i * seqLen + j] = raw[j] / sum;
        }
      }
    }
    attentions.push(attn);
  }

  return { hiddenStates, attentions, tokens, seqLen, hiddenDim, numHeads, numLayers };
}

// Boot
const app = new App();
app.start();
