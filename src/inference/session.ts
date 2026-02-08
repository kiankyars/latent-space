import * as ort from 'onnxruntime-web';
import type { ModelActivations } from '../types';

export class InferenceSession {
  private session: ort.InferenceSession | null = null;
  private _ready = false;

  get ready() { return this._ready; }

  async load(modelUrl: string, onProgress?: (msg: string) => void) {
    onProgress?.('Loading ONNX Runtime...');

    ort.env.wasm.wasmPaths = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.24.1/dist/';

    // Use WASM backend — WebGPU ONNX session creation is unreliable in many browsers
    const provider = 'wasm';
    onProgress?.(`Downloading model (this may take a minute)...`);

    console.log(`[ort] Creating session with ${provider} from ${modelUrl}`);
    this.session = await ort.InferenceSession.create(modelUrl, {
      executionProviders: [provider],
      graphOptimizationLevel: 'all',
    });

    this._ready = true;
    console.log('[ort] Session created, outputs:', this.session.outputNames);
    onProgress?.(`Model loaded (${provider})`);
  }

  async run(inputIds: number[]): Promise<ModelActivations> {
    if (!this.session) throw new Error('Model not loaded');

    const seqLen = inputIds.length;
    const inputTensor = new ort.Tensor('int64', BigInt64Array.from(inputIds.map(BigInt)), [1, seqLen]);
    const attentionMask = new ort.Tensor('int64', BigInt64Array.from(inputIds.map(() => 1n)), [1, seqLen]);

    const feeds: Record<string, ort.Tensor> = {
      input_ids: inputTensor,
      attention_mask: attentionMask,
    };

    console.log('[ort] Running inference...');
    const results = await this.session.run(feeds);
    console.log('[ort] Inference complete, result keys:', Object.keys(results));

    // Infer architecture from output keys (supports GPT-2 and DistilGPT-2)
    const attentionKeys = Object.keys(results).filter((k) => k.startsWith('attention_')).sort((a, b) => parseInt(a.split('_')[1], 10) - parseInt(b.split('_')[1], 10));
    const numLayers = attentionKeys.length;
    const firstHidden = results['hidden_state_0'] as ort.Tensor;
    const firstAttn = results['attention_0'] as ort.Tensor;
    const hiddenDim = firstHidden?.dims?.[2] ?? 768;
    const numHeads = firstAttn?.dims?.[1] ?? 12;

    const hiddenStates: Float32Array[] = [];
    for (let i = 0; i <= numLayers; i++) {
      const key = `hidden_state_${i}`;
      if (results[key]) {
        hiddenStates.push((results[key] as ort.Tensor).data as Float32Array);
      }
    }
    const attentions: Float32Array[] = [];
    for (let i = 0; i < numLayers; i++) {
      const key = `attention_${i}`;
      if (results[key]) {
        attentions.push((results[key] as ort.Tensor).data as Float32Array);
      }
    }

    console.log(`[ort] ${numLayers} layers, ${hiddenDim}d, ${numHeads} heads — ${hiddenStates.length} hidden, ${attentions.length} attn`);

    return {
      hiddenStates,
      attentions,
      tokens: [], // filled in by caller
      seqLen,
      hiddenDim,
      numHeads,
      numLayers,
    };
  }

  getOutputNames(): readonly string[] {
    if (!this.session) return [];
    return this.session.outputNames;
  }
}
