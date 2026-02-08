/**
 * Force-directed layout using attention weights.
 * Each token is a particle pulled toward tokens it attends to.
 */

export class ForceSimulation {
  private positions: Float32Array;
  private velocities: Float32Array;
  private seqLen = 0;

  constructor(maxTokens = 128) {
    this.positions = new Float32Array(maxTokens * 3);
    this.velocities = new Float32Array(maxTokens * 3);
  }

  init(seqLen: number, initialPositions?: Float32Array) {
    this.seqLen = seqLen;

    if (initialPositions) {
      this.positions.set(initialPositions);
    } else {
      // Random initial positions in a sphere
      for (let i = 0; i < seqLen; i++) {
        const theta = Math.random() * Math.PI * 2;
        const phi = Math.acos(2 * Math.random() - 1);
        const r = 2 + Math.random() * 2;
        this.positions[i * 3] = r * Math.sin(phi) * Math.cos(theta);
        this.positions[i * 3 + 1] = r * Math.sin(phi) * Math.sin(theta);
        this.positions[i * 3 + 2] = r * Math.cos(phi);
      }
    }

    this.velocities.fill(0);
  }

  step(
    attentionMatrix: Float32Array,
    numHeads: number,
    selectedHead: number,
    forceStrength: number,
    dt: number,
  ): Float32Array {
    const n = this.seqLen;
    if (n === 0) return this.positions;

    // Average or select attention head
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

    const damping = 0.92;
    const repulsion = 0.5;
    const timeStep = Math.min(dt, 0.033); // cap at ~30fps equiv

    for (let i = 0; i < n; i++) {
      let fx = 0, fy = 0, fz = 0;
      const ix = this.positions[i * 3], iy = this.positions[i * 3 + 1], iz = this.positions[i * 3 + 2];

      for (let j = 0; j < n; j++) {
        if (i === j) continue;
        const jx = this.positions[j * 3], jy = this.positions[j * 3 + 1], jz = this.positions[j * 3 + 2];
        const dx = jx - ix, dy = jy - iy, dz = jz - iz;
        const dist = Math.sqrt(dx * dx + dy * dy + dz * dz) + 0.001;

        // Attractive force from attention
        const attn = weights[i * n + j];
        const attract = attn * forceStrength;
        fx += (dx / dist) * attract;
        fy += (dy / dist) * attract;
        fz += (dz / dist) * attract;

        // Repulsive force (prevents collapse)
        const rep = repulsion / (dist * dist);
        fx -= (dx / dist) * rep;
        fy -= (dy / dist) * rep;
        fz -= (dz / dist) * rep;
      }

      // Centering force (keep tokens near origin)
      fx -= ix * 0.05;
      fy -= iy * 0.05;
      fz -= iz * 0.05;

      this.velocities[i * 3] = (this.velocities[i * 3] + fx * timeStep) * damping;
      this.velocities[i * 3 + 1] = (this.velocities[i * 3 + 1] + fy * timeStep) * damping;
      this.velocities[i * 3 + 2] = (this.velocities[i * 3 + 2] + fz * timeStep) * damping;

      this.positions[i * 3] += this.velocities[i * 3] * timeStep;
      this.positions[i * 3 + 1] += this.velocities[i * 3 + 1] * timeStep;
      this.positions[i * 3 + 2] += this.velocities[i * 3 + 2] * timeStep;
    }

    return this.positions.slice(0, n * 3);
  }
}
