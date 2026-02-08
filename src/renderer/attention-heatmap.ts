/**
 * 2D attention heatmap overlay.
 * Shows the attention matrix for the current layer as a color grid.
 * Smoothly interpolates between layers so you can watch weights evolve.
 */

const CELL_MIN = 22;
const CELL_MAX = 36;
const FONT = '10px monospace';
const TITLE_FONT = 'bold 11px monospace';

export class AttentionHeatmap {
  private canvas: HTMLCanvasElement;
  private ctx: CanvasRenderingContext2D;
  private tokens: string[] = [];
  private currentWeights: Float32Array | null = null;
  private targetWeights: Float32Array | null = null;
  private lerpProgress = 1;
  private seqLen = 0;
  private layerLabel = 'Layer 0';
  private dpr = Math.min(window.devicePixelRatio || 1, 2);

  // Computed layout
  private padLeft = 0;
  private padTop = 0;
  private cellSize = 0;

  constructor() {
    this.canvas = document.createElement('canvas');
    this.canvas.style.cssText = `
      position: absolute; bottom: 60px; left: 12px;
      border: 1px solid rgba(139,92,246,0.25); border-radius: 8px;
      background: rgba(8,8,14,0.92); backdrop-filter: blur(8px);
      pointer-events: none;
    `;
    document.getElementById('ui-overlay')!.appendChild(this.canvas);
    this.ctx = this.canvas.getContext('2d')!;
    this.drawEmpty();
  }

  setTokens(tokens: string[]) {
    this.tokens = tokens;
    this.seqLen = tokens.length;
    this.currentWeights = null;
    this.targetWeights = null;
    this.computeLayout();
  }

  private computeLayout() {
    const n = this.seqLen;
    if (n === 0) return;

    const dpr = this.dpr;
    const ctx = this.ctx;

    this.cellSize = Math.max(CELL_MIN, Math.min(CELL_MAX, Math.floor(340 / n)));

    // Measure longest row label to set left padding
    ctx.font = FONT;
    let maxLabelW = 0;
    for (const t of this.tokens) {
      maxLabelW = Math.max(maxLabelW, ctx.measureText(t).width);
    }
    this.padLeft = Math.ceil(maxLabelW) + 12;

    // Column headers are rotated 60°. Measure max token width for top padding.
    let maxColW = 0;
    for (const t of this.tokens) {
      maxColW = Math.max(maxColW, ctx.measureText(t).width);
    }
    // At 60° rotation, vertical extent ≈ width * sin(60°)
    this.padTop = Math.ceil(maxColW * Math.sin(Math.PI / 3)) + 24;

    const gridW = n * this.cellSize;
    const gridH = n * this.cellSize;
    const cssW = this.padLeft + gridW + 8;
    const cssH = this.padTop + gridH + 20;

    this.canvas.style.width = `${cssW}px`;
    this.canvas.style.height = `${cssH}px`;
    this.canvas.width = Math.round(cssW * dpr);
    this.canvas.height = Math.round(cssH * dpr);
  }

  setLayer(
    attentionMatrix: Float32Array | null,
    numHeads: number,
    selectedHead: number,
    layerIndex: number,
  ) {
    this.layerLabel = `Layer ${layerIndex}`;
    if (!attentionMatrix || this.seqLen === 0) return;

    const n = this.seqLen;
    const weights = new Float32Array(n * n);

    if (selectedHead === -1) {
      for (let h = 0; h < numHeads; h++) {
        const offset = h * n * n;
        for (let i = 0; i < n * n; i++) {
          weights[i] += attentionMatrix[offset + i] / numHeads;
        }
      }
    } else {
      const offset = selectedHead * n * n;
      weights.set(attentionMatrix.subarray(offset, offset + n * n));
    }

    if (this.currentWeights && this.currentWeights.length === weights.length) {
      this.targetWeights = weights;
      this.lerpProgress = 0;
    } else {
      this.currentWeights = new Float32Array(weights);
      this.targetWeights = weights;
      this.lerpProgress = 1;
    }
  }

  update(dt: number) {
    if (!this.currentWeights || !this.targetWeights) return;

    if (this.lerpProgress < 1) {
      this.lerpProgress = Math.min(1, this.lerpProgress + dt * 3.5);
      const t = this.lerpProgress;
      for (let i = 0; i < this.currentWeights.length; i++) {
        this.currentWeights[i] += (this.targetWeights[i] - this.currentWeights[i]) * t;
      }
      if (this.lerpProgress >= 1) {
        this.currentWeights.set(this.targetWeights);
      }
    }

    this.draw();
  }

  private draw() {
    const ctx = this.ctx;
    const n = this.seqLen;
    if (n === 0 || !this.currentWeights) return;

    const dpr = this.dpr;
    const w = this.canvas.width;
    const h = this.canvas.height;
    const cell = this.cellSize * dpr;
    const pl = this.padLeft * dpr;
    const pt = this.padTop * dpr;

    ctx.clearRect(0, 0, w, h);

    // Background
    ctx.fillStyle = 'rgba(8,8,14,0.95)';
    ctx.fillRect(0, 0, w, h);

    // Title
    ctx.fillStyle = '#8b5cf6';
    ctx.font = `bold ${11 * dpr}px monospace`;
    ctx.textAlign = 'left';
    ctx.textBaseline = 'top';
    ctx.fillText(`Attention Matrix — ${this.layerLabel}`, 8 * dpr, 6 * dpr);

    // Column headers (rotated 60°)
    ctx.fillStyle = 'rgba(255,255,255,0.55)';
    ctx.font = `${10 * dpr}px monospace`;
    ctx.textBaseline = 'middle';
    for (let j = 0; j < n; j++) {
      ctx.save();
      ctx.translate(pl + j * cell + cell / 2, pt - 4 * dpr);
      ctx.rotate(-Math.PI / 3); // 60° for better separation
      ctx.textAlign = 'left';
      ctx.fillText(this.tokens[j], 0, 0);
      ctx.restore();
    }

    // Row labels
    ctx.fillStyle = 'rgba(255,255,255,0.55)';
    ctx.font = `${10 * dpr}px monospace`;
    ctx.textAlign = 'right';
    ctx.textBaseline = 'middle';
    for (let i = 0; i < n; i++) {
      ctx.fillText(this.tokens[i], pl - 5 * dpr, pt + i * cell + cell / 2);
    }

    // Heatmap cells
    for (let i = 0; i < n; i++) {
      for (let j = 0; j < n; j++) {
        const weight = this.currentWeights[i * n + j];
        const x = pl + j * cell;
        const y = pt + i * cell;

        ctx.fillStyle = weightToColor(weight);
        ctx.fillRect(x + dpr * 0.5, y + dpr * 0.5, cell - dpr, cell - dpr);
      }
    }

    // Axis labels
    ctx.fillStyle = 'rgba(255,255,255,0.2)';
    ctx.font = `${8 * dpr}px monospace`;
    ctx.textAlign = 'left';
    ctx.textBaseline = 'top';
    ctx.fillText('query →', pl, pt + n * cell + 4 * dpr);
  }

  private drawEmpty() {
    const dpr = this.dpr;
    const cssW = 260;
    const cssH = 80;
    this.canvas.style.width = `${cssW}px`;
    this.canvas.style.height = `${cssH}px`;
    this.canvas.width = Math.round(cssW * dpr);
    this.canvas.height = Math.round(cssH * dpr);
    const ctx = this.ctx;
    ctx.fillStyle = 'rgba(8,8,14,0.95)';
    ctx.fillRect(0, 0, this.canvas.width, this.canvas.height);
    ctx.fillStyle = '#8b5cf6';
    ctx.font = `bold ${11 * dpr}px monospace`;
    ctx.fillText('Attention Matrix', 8 * dpr, 16 * dpr);
    ctx.fillStyle = 'rgba(255,255,255,0.2)';
    ctx.font = `${11 * dpr}px monospace`;
    ctx.fillText('Run text to see heatmap', 30 * dpr, 48 * dpr);
  }
}

function weightToColor(w: number): string {
  w = Math.max(0, Math.min(1, w));
  if (w < 0.01) return 'rgba(15,15,25,1)';
  if (w < 0.3) {
    const t = w / 0.3;
    const r = Math.round(15 + t * 124);
    const g = Math.round(15 + t * 52);
    const b = Math.round(25 + t * 221);
    return `rgb(${r},${g},${b})`;
  }
  if (w < 0.6) {
    const t = (w - 0.3) / 0.3;
    const r = Math.round(139 - t * 133);
    const g = Math.round(67 + t * 115);
    const b = Math.round(246 - t * 34);
    return `rgb(${r},${g},${b})`;
  }
  const t = (w - 0.6) / 0.4;
  const r = Math.round(6 + t * 249);
  const g = Math.round(182 + t * 73);
  const b = Math.round(212 + t * 43);
  return `rgb(${r},${g},${b})`;
}
