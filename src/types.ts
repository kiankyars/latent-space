export interface ModelActivations {
  hiddenStates: Float32Array[]; // 13 layers: [seq_len * 768] each
  attentions: Float32Array[];   // 12 layers: [12 * seq_len * seq_len] each
  tokens: string[];
  seqLen: number;
  hiddenDim: number;
  numHeads: number;
  numLayers: number;
}

export interface PCAResult {
  positions: Float32Array; // [seq_len * 3]
}

export interface VizState {
  currentLayer: number;
  isPlaying: boolean;
  playSpeed: number;
  mode: 'arc' | 'pca' | 'force';
  pointSize: number;
  forceStrength: number;
  showAttentionLines: boolean;
  attentionThreshold: number;
  selectedHead: number; // -1 = average all heads
  colorScheme: 'position' | 'probability' | 'cluster';
}

export const DEFAULT_STATE: VizState = {
  currentLayer: 0,
  isPlaying: false,
  playSpeed: 1.0,
  mode: 'arc',
  pointSize: 0.15,
  forceStrength: 2.0,
  showAttentionLines: true,
  attentionThreshold: 0.02,
  selectedHead: -1,
  colorScheme: 'position',
};
