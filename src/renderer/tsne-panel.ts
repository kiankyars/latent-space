/**
 * 2D inset panel showing t-SNE projection of the current layer's hidden states.
 * Rendered as a small canvas overlay in the bottom-left corner.
 */

import { IncrementalTSNE } from '../compute/tsne';

const PALETTE = [
  '#8b5cf6', '#06b6d4', '#f59e0b', '#ef4444', '#10b981',
  '#ec4899', '#3b82f6', '#f97316', '#14b8a6', '#a855f7',
  '#6366f1', '#84cc16', '#e11d48', '#0ea5e9', '#d946ef',
];

export class TSNEPanel {
  private canvas: HTMLCanvasElement;
  private ctx: CanvasRenderingContext2D;
  private tsne: IncrementalTSNE;
  private tokens: string[] = [];
  private isRunning = false;
  private animationId = 0;
  private width = 280;
  private height = 220;

  constructor() {
    this.canvas = document.createElement('canvas');
    this.canvas.width = this.width;
    this.canvas.height = this.height;
    this.canvas.style.cssText = `
      position: absolute; bottom: 60px; left: 12px;
      border: 1px solid rgba(139,92,246,0.2); border-radius: 8px;
      background: rgba(10,10,15,0.85); backdrop-filter: blur(8px);
      pointer-events: none;
    `;
    document.getElementById('ui-overlay')!.appendChild(this.canvas);

    this.ctx = this.canvas.getContext('2d')!;
    this.tsne = new IncrementalTSNE(10, 80);

    // Draw empty state
    this.drawEmpty();
  }

  startProjection(hiddenState: Float32Array, seqLen: number, hiddenDim: number, tokens: string[]) {
    this.tokens = tokens;
    this.tsne.init(hiddenState, seqLen, hiddenDim);
    this.isRunning = true;
    this.animationId++;
    this.runSteps(this.animationId);
  }

  stop() {
    this.isRunning = false;
  }

  private runSteps(id: number) {
    if (!this.isRunning || id !== this.animationId) return;

    // Run a few steps per frame
    const positions = this.tsne.step(5);
    this.draw(positions);

    requestAnimationFrame(() => this.runSteps(id));
  }

  private draw(positions: Float32Array) {
    const ctx = this.ctx;
    const w = this.width;
    const h = this.height;
    const n = this.tokens.length;
    const pad = 30;

    ctx.clearRect(0, 0, w, h);

    // Background
    ctx.fillStyle = 'rgba(10,10,15,0.9)';
    ctx.fillRect(0, 0, w, h);

    // Title
    ctx.fillStyle = 'rgba(139,92,246,0.6)';
    ctx.font = '10px monospace';
    ctx.fillText('t-SNE (2D)', 8, 14);

    if (n === 0) return;

    // Find bounds
    let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
    for (let i = 0; i < n; i++) {
      const x = positions[i * 2], y = positions[i * 2 + 1];
      minX = Math.min(minX, x); maxX = Math.max(maxX, x);
      minY = Math.min(minY, y); maxY = Math.max(maxY, y);
    }
    const rangeX = maxX - minX || 1;
    const rangeY = maxY - minY || 1;

    // Draw points and labels
    for (let i = 0; i < n; i++) {
      const px = pad + ((positions[i * 2] - minX) / rangeX) * (w - 2 * pad);
      const py = pad + ((positions[i * 2 + 1] - minY) / rangeY) * (h - 2 * pad);
      const color = PALETTE[i % PALETTE.length];

      // Glow
      ctx.beginPath();
      ctx.arc(px, py, 6, 0, Math.PI * 2);
      ctx.fillStyle = color + '33';
      ctx.fill();

      // Point
      ctx.beginPath();
      ctx.arc(px, py, 3, 0, Math.PI * 2);
      ctx.fillStyle = color;
      ctx.fill();

      // Label
      ctx.fillStyle = 'rgba(255,255,255,0.7)';
      ctx.font = '9px monospace';
      ctx.fillText(this.tokens[i], px + 6, py + 3);
    }
  }

  private drawEmpty() {
    const ctx = this.ctx;
    ctx.fillStyle = 'rgba(10,10,15,0.9)';
    ctx.fillRect(0, 0, this.width, this.height);
    ctx.fillStyle = 'rgba(139,92,246,0.6)';
    ctx.font = '10px monospace';
    ctx.fillText('t-SNE (2D)', 8, 14);
    ctx.fillStyle = 'rgba(255,255,255,0.2)';
    ctx.font = '11px monospace';
    ctx.fillText('Run text to see projection', 40, this.height / 2);
  }
}
