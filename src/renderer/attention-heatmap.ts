/**
 * 2D attention heatmap overlay.
 * Shows the attention matrix for the current layer as a color grid.
 * Smoothly interpolates between layers so you can watch weights evolve.
 */

export class AttentionHeatmap {
  private canvas: HTMLCanvasElement;
  private ctx: CanvasRenderingContext2D;
  private tokens: string[] = [];
  private currentWeights: Float32Array | null = null;
  private targetWeights: Float32Array | null = null;
  private lerpProgress = 1;
  private seqLen = 0;
  private layerLabel = 'Layer 0';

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
    // Size canvas based on token count
    const cellSize = Math.max(20, Math.min(40, 300 / this.seqLen));
    const pad = 60;
    this.canvas.width = pad + this.seqLen * cellSize + 10;
    this.canvas.height = pad + this.seqLen * cellSize + 30;
    this.currentWeights = null;
    this.targetWeights = null;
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

    // Interpolate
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
    const w = this.canvas.width;
    const h = this.canvas.height;
    const n = this.seqLen;
    if (n === 0 || !this.currentWeights) return;

    const padLeft = 55;
    const padTop = 25;
    const cellSize = Math.max(20, Math.min(40, 300 / n));

    ctx.clearRect(0, 0, w, h);

    // Background
    ctx.fillStyle = 'rgba(8,8,14,0.95)';
    ctx.fillRect(0, 0, w, h);

    // Title
    ctx.fillStyle = '#8b5cf6';
    ctx.font = 'bold 11px monospace';
    ctx.fillText(`Attention Matrix — ${this.layerLabel}`, 8, 15);

    // Column headers (top tokens — keys/values)
    ctx.save();
    ctx.fillStyle = 'rgba(255,255,255,0.5)';
    ctx.font = '9px monospace';
    for (let j = 0; j < n; j++) {
      ctx.save();
      ctx.translate(padLeft + j * cellSize + cellSize / 2, padTop - 3);
      ctx.rotate(-Math.PI / 4);
      ctx.fillText(this.tokens[j], 0, 0);
      ctx.restore();
    }
    ctx.restore();

    // Row labels (left tokens — queries)
    ctx.fillStyle = 'rgba(255,255,255,0.5)';
    ctx.font = '9px monospace';
    ctx.textAlign = 'right';
    for (let i = 0; i < n; i++) {
      ctx.fillText(this.tokens[i], padLeft - 4, padTop + i * cellSize + cellSize / 2 + 3);
    }
    ctx.textAlign = 'left';

    // Heatmap cells
    for (let i = 0; i < n; i++) {
      for (let j = 0; j < n; j++) {
        const weight = this.currentWeights[i * n + j];
        const x = padLeft + j * cellSize;
        const y = padTop + i * cellSize;

        // Color: black (0) -> purple (mid) -> cyan (high) -> white (max)
        const color = weightToColor(weight);
        ctx.fillStyle = color;
        ctx.fillRect(x + 0.5, y + 0.5, cellSize - 1, cellSize - 1);

        // Show value text for larger cells
        if (cellSize >= 28 && weight > 0.05) {
          ctx.fillStyle = weight > 0.4 ? 'rgba(0,0,0,0.7)' : 'rgba(255,255,255,0.6)';
          ctx.font = '8px monospace';
          ctx.textAlign = 'center';
          ctx.fillText(weight.toFixed(2), x + cellSize / 2, y + cellSize / 2 + 3);
          ctx.textAlign = 'left';
        }
      }
    }

    // Draw axes labels
    ctx.fillStyle = 'rgba(255,255,255,0.25)';
    ctx.font = '8px monospace';
    const gridBottom = padTop + n * cellSize;
    ctx.fillText('query →', padLeft, gridBottom + 15);
    ctx.save();
    ctx.translate(padLeft - 20, padTop + (n * cellSize) / 2);
    ctx.rotate(-Math.PI / 2);
    ctx.textAlign = 'center';
    ctx.fillText('← key', 0, 0);
    ctx.restore();
  }

  private drawEmpty() {
    const ctx = this.ctx;
    this.canvas.width = 280;
    this.canvas.height = 200;
    ctx.fillStyle = 'rgba(8,8,14,0.95)';
    ctx.fillRect(0, 0, 280, 200);
    ctx.fillStyle = '#8b5cf6';
    ctx.font = 'bold 11px monospace';
    ctx.fillText('Attention Matrix', 8, 15);
    ctx.fillStyle = 'rgba(255,255,255,0.2)';
    ctx.font = '11px monospace';
    ctx.fillText('Run text to see heatmap', 50, 105);
  }
}

function weightToColor(w: number): string {
  // 0.0 = dark -> 0.3 = purple -> 0.6 = cyan -> 1.0 = bright white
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
