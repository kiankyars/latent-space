import * as THREE from 'three';
import type { TokenCloud } from './token-cloud';

const MAX_LINES = 100;
const CURVE_SEGMENTS = 24;

/**
 * Visualizes attention weights as animated arcs between tokens.
 * Pre-allocates a pool of Line objects and reuses them each frame
 * for smooth weight interpolation without GC pressure.
 */
export class AttentionLines {
  private group: THREE.Group;
  private pool: { line: THREE.Line; geo: THREE.BufferGeometry; mat: THREE.LineBasicMaterial }[] = [];
  private activeCount = 0;

  // Interpolation state
  private currentWeights: Float32Array | null = null;
  private targetWeights: Float32Array | null = null;
  private lerpProgress = 1;
  private seqLen = 0;
  private dirty = true;

  constructor(scene: THREE.Scene) {
    this.group = new THREE.Group();
    scene.add(this.group);

    // Pre-allocate line pool
    for (let i = 0; i < MAX_LINES; i++) {
      const geo = new THREE.BufferGeometry();
      const positions = new Float32Array(CURVE_SEGMENTS * 3);
      geo.setAttribute('position', new THREE.BufferAttribute(positions, 3));
      const mat = new THREE.LineBasicMaterial({ color: 0x8b5cf6, transparent: true, opacity: 0 });
      const line = new THREE.Line(geo, mat);
      line.visible = false;
      this.group.add(line);
      this.pool.push({ line, geo, mat });
    }
  }

  setTarget(
    attentionMatrix: Float32Array | null,
    seqLen: number,
    numHeads: number,
    selectedHead: number,
  ) {
    this.seqLen = seqLen;

    if (!attentionMatrix) {
      this.targetWeights = null;
      this.dirty = true;
      return;
    }

    const n = seqLen;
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
    this.dirty = true;
  }

  update(dt: number, threshold: number, tokenCloud: TokenCloud, visible: boolean) {
    // Interpolate weights
    if (this.lerpProgress < 1 && this.currentWeights && this.targetWeights) {
      this.lerpProgress = Math.min(1, this.lerpProgress + dt * 3.0);
      const t = this.lerpProgress;
      for (let i = 0; i < this.currentWeights.length; i++) {
        this.currentWeights[i] += (this.targetWeights[i] - this.currentWeights[i]) * t;
      }
      if (this.lerpProgress >= 1) {
        this.currentWeights.set(this.targetWeights);
      }
      this.dirty = true;
    }

    if (!this.dirty) return;
    this.dirty = false;

    // Hide all lines first
    for (let i = 0; i < this.activeCount; i++) {
      this.pool[i].line.visible = false;
    }
    this.activeCount = 0;

    if (!this.currentWeights || !visible || tokenCloud.count === 0) return;

    const n = this.seqLen;

    // Collect edges above threshold
    const edges: { i: number; j: number; w: number }[] = [];
    for (let i = 0; i < n; i++) {
      for (let j = 0; j < n; j++) {
        if (i === j) continue;
        const w = this.currentWeights[i * n + j];
        if (w >= threshold) edges.push({ i, j, w });
      }
    }
    edges.sort((a, b) => a.w - b.w);
    const drawn = edges.slice(-MAX_LINES);

    for (let idx = 0; idx < drawn.length; idx++) {
      const { i, j, w } = drawn[idx];
      const p1 = tokenCloud.getPosition(i);
      const p2 = tokenCloud.getPosition(j);

      // Generate curve points
      const mid = new THREE.Vector3().addVectors(p1, p2).multiplyScalar(0.5);
      mid.y += 0.3 + w * 1.2;

      const entry = this.pool[idx];
      const posAttr = entry.geo.getAttribute('position') as THREE.BufferAttribute;
      const arr = posAttr.array as Float32Array;

      for (let s = 0; s < CURVE_SEGMENTS; s++) {
        const t = s / (CURVE_SEGMENTS - 1);
        const t2 = 1 - t;
        // Quadratic Bezier
        arr[s * 3] = t2 * t2 * p1.x + 2 * t2 * t * mid.x + t * t * p2.x;
        arr[s * 3 + 1] = t2 * t2 * p1.y + 2 * t2 * t * mid.y + t * t * p2.y;
        arr[s * 3 + 2] = t2 * t2 * p1.z + 2 * t2 * t * mid.z + t * t * p2.z;
      }
      posAttr.needsUpdate = true;

      // Color ramp: dark red (weak) -> orange -> hot pink -> purple -> bright cyan (strong)
      const cw = Math.min(1, w * 1.5); // amplify so differences pop
      let r: number, g: number, b: number;
      if (cw < 0.25) {
        // dark red -> orange
        const t = cw / 0.25;
        r = 0.4 + t * 0.6;  g = t * 0.3;  b = 0.05;
      } else if (cw < 0.5) {
        // orange -> hot pink
        const t = (cw - 0.25) / 0.25;
        r = 1.0 - t * 0.1;  g = 0.3 - t * 0.15;  b = 0.05 + t * 0.65;
      } else if (cw < 0.75) {
        // hot pink -> electric purple
        const t = (cw - 0.5) / 0.25;
        r = 0.9 - t * 0.5;  g = 0.15 + t * 0.15;  b = 0.7 + t * 0.3;
      } else {
        // electric purple -> bright cyan
        const t = (cw - 0.75) / 0.25;
        r = 0.4 - t * 0.35;  g = 0.3 + t * 0.7;  b = 1.0;
      }
      entry.mat.color.setRGB(r, g, b);
      entry.mat.opacity = 0.15 + cw * 0.85;
      entry.line.visible = true;
    }

    this.activeCount = drawn.length;
  }
}
