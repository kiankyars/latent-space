import { Pane } from 'tweakpane';
import type { VizState } from '../types';

// Tweakpane v4 types don't fully expose addBinding — cast to any for the pane API
type TweakPane = Pane & { addBinding(target: object, key: string, opts?: object): unknown };

export class Controls {
  private pane: TweakPane;
  private state: VizState;
  private onRun: (text: string) => void;
  private onLayerChange: (layer: number) => void;
  private onModeToggle: () => void;

  constructor(
    state: VizState,
    callbacks: {
      onRun: (text: string) => void;
      onLayerChange: (layer: number) => void;
      onModeToggle: () => void;
    },
  ) {
    this.state = state;
    this.onRun = callbacks.onRun;
    this.onLayerChange = callbacks.onLayerChange;
    this.onModeToggle = callbacks.onModeToggle;

    // Tweakpane
    const container = document.getElementById('tweakpane-container')!;
    this.pane = new Pane({ container, title: 'Visualization' }) as TweakPane;

    this.pane.addBinding(state, 'pointSize', { min: 0.05, max: 0.5, step: 0.01 });
    this.pane.addBinding(state, 'showAttentionLines');
    this.pane.addBinding(state, 'attentionThreshold', { min: 0.01, max: 0.3, step: 0.01 });
    this.pane.addBinding(state, 'forceStrength', { min: 0.1, max: 10, step: 0.1 });
    this.pane.addBinding(state, 'selectedHead', { min: -1, max: 11, step: 1, label: 'head (-1=avg)' });
    this.pane.addBinding(state, 'playSpeed', { min: 0.2, max: 5, step: 0.1 });
    this.pane.addBinding(state, 'colorScheme', {
      options: { position: 'position', probability: 'probability', cluster: 'cluster' },
    });

    // DOM bindings
    this.setupDOM();
  }

  private setupDOM() {
    const input = document.getElementById('prompt-input') as HTMLInputElement;
    const runBtn = document.getElementById('run-btn') as HTMLButtonElement;
    const layerSlider = document.getElementById('layer-slider') as HTMLInputElement;
    const layerValue = document.getElementById('layer-value')!;
    const playBtn = document.getElementById('play-btn') as HTMLButtonElement;
    const modeToggle = document.getElementById('mode-toggle') as HTMLButtonElement;

    const run = () => {
      const text = input.value.trim();
      if (text) this.onRun(text);
    };

    runBtn.addEventListener('click', run);
    input.addEventListener('keydown', (e) => { if (e.key === 'Enter') run(); });

    layerSlider.addEventListener('input', () => {
      const layer = parseInt(layerSlider.value);
      layerValue.textContent = String(layer);
      this.state.currentLayer = layer;
      this.onLayerChange(layer);
    });

    playBtn.addEventListener('click', () => {
      this.state.isPlaying = !this.state.isPlaying;
      playBtn.innerHTML = this.state.isPlaying ? '&#9646;&#9646; Pause' : '&#9654; Play';
    });

    modeToggle.textContent = 'Arc Mode';
    modeToggle.addEventListener('click', () => {
      const modes: Array<'arc' | 'pca' | 'force'> = ['arc', 'pca', 'force'];
      const labels: Record<string, string> = { arc: 'Arc Mode', pca: 'PCA Mode', force: 'Force Mode' };
      const idx = modes.indexOf(this.state.mode);
      this.state.mode = modes[(idx + 1) % modes.length];
      modeToggle.textContent = labels[this.state.mode];
      this.onModeToggle();
    });
  }

  setStatus(msg: string) {
    document.getElementById('status-bar')!.textContent = msg;
  }

  setLayerValue(layer: number) {
    (document.getElementById('layer-slider') as HTMLInputElement).value = String(layer);
    document.getElementById('layer-value')!.textContent = String(layer);
  }

  setRunEnabled(enabled: boolean) {
    (document.getElementById('run-btn') as HTMLButtonElement).disabled = !enabled;
  }
}
