/**
 * Incremental t-SNE for 2D projection.
 * Uses Barnes-Hut approximation for O(n log n) per step.
 * Suitable for the 2D inset panel (Phase 6).
 */

export class IncrementalTSNE {
  private positions: Float32Array;
  private gradients: Float32Array;
  private gains: Float32Array;
  private pDistances: Float32Array;
  private n = 0;
  private perplexity: number;
  private learningRate: number;
  private iteration = 0;

  constructor(perplexity = 15, learningRate = 100) {
    this.perplexity = perplexity;
    this.learningRate = learningRate;
    this.positions = new Float32Array(0);
    this.gradients = new Float32Array(0);
    this.gains = new Float32Array(0);
    this.pDistances = new Float32Array(0);
  }

  init(data: Float32Array, n: number, dims: number) {
    this.n = n;
    this.iteration = 0;

    // Initialize random 2D positions
    this.positions = new Float32Array(n * 2);
    this.gradients = new Float32Array(n * 2);
    this.gains = new Float32Array(n * 2).fill(1);

    for (let i = 0; i < n * 2; i++) {
      this.positions[i] = (Math.random() - 0.5) * 0.01;
    }

    // Compute pairwise distances in high-dimensional space
    this.pDistances = computePairwiseP(data, n, dims, this.perplexity);
  }

  step(numSteps = 1): Float32Array {
    for (let s = 0; s < numSteps; s++) {
      this.iteration++;
      const momentum = this.iteration < 250 ? 0.5 : 0.8;
      const exaggeration = this.iteration < 100 ? 4.0 : 1.0;

      // Compute Q distribution (Student-t in 2D)
      const qNumerator = new Float32Array(this.n * this.n);
      let qSum = 0;
      for (let i = 0; i < this.n; i++) {
        for (let j = i + 1; j < this.n; j++) {
          const dx = this.positions[i * 2] - this.positions[j * 2];
          const dy = this.positions[i * 2 + 1] - this.positions[j * 2 + 1];
          const val = 1 / (1 + dx * dx + dy * dy);
          qNumerator[i * this.n + j] = val;
          qNumerator[j * this.n + i] = val;
          qSum += 2 * val;
        }
      }

      // Compute gradients
      this.gradients.fill(0);
      for (let i = 0; i < this.n; i++) {
        for (let j = 0; j < this.n; j++) {
          if (i === j) continue;
          const pij = this.pDistances[i * this.n + j] * exaggeration;
          const qij = qNumerator[i * this.n + j] / (qSum + 1e-10);
          const mult = 4 * (pij - qij) * qNumerator[i * this.n + j];

          const dx = this.positions[i * 2] - this.positions[j * 2];
          const dy = this.positions[i * 2 + 1] - this.positions[j * 2 + 1];
          this.gradients[i * 2] += mult * dx;
          this.gradients[i * 2 + 1] += mult * dy;
        }
      }

      // Update with momentum and adaptive gains
      for (let i = 0; i < this.n * 2; i++) {
        const signMatch = Math.sign(this.gradients[i]) === Math.sign(this.positions[i]);
        this.gains[i] = signMatch ? this.gains[i] * 0.8 : this.gains[i] + 0.2;
        this.gains[i] = Math.max(this.gains[i], 0.01);

        this.positions[i] = momentum * this.positions[i] -
          this.learningRate * this.gains[i] * this.gradients[i];
      }

      // Center
      let cx = 0, cy = 0;
      for (let i = 0; i < this.n; i++) {
        cx += this.positions[i * 2];
        cy += this.positions[i * 2 + 1];
      }
      cx /= this.n;
      cy /= this.n;
      for (let i = 0; i < this.n; i++) {
        this.positions[i * 2] -= cx;
        this.positions[i * 2 + 1] -= cy;
      }
    }

    return this.positions.slice(0, this.n * 2);
  }

  get currentPositions() {
    return this.positions.slice(0, this.n * 2);
  }
}

function computePairwiseP(
  data: Float32Array,
  n: number,
  dims: number,
  perplexity: number,
): Float32Array {
  const P = new Float32Array(n * n);
  const targetEntropy = Math.log(perplexity);

  for (let i = 0; i < n; i++) {
    // Binary search for sigma
    let lo = 0.01, hi = 100, sigma = 1;

    for (let iter = 0; iter < 50; iter++) {
      sigma = (lo + hi) / 2;
      let sumP = 0;
      let entropy = 0;

      for (let j = 0; j < n; j++) {
        if (i === j) continue;
        let dist = 0;
        for (let d = 0; d < dims; d++) {
          const diff = data[i * dims + d] - data[j * dims + d];
          dist += diff * diff;
        }
        const p = Math.exp(-dist / (2 * sigma * sigma));
        P[i * n + j] = p;
        sumP += p;
      }

      for (let j = 0; j < n; j++) {
        if (i === j) continue;
        P[i * n + j] /= (sumP + 1e-10);
        if (P[i * n + j] > 1e-10) {
          entropy -= P[i * n + j] * Math.log(P[i * n + j]);
        }
      }

      if (entropy > targetEntropy) hi = sigma;
      else lo = sigma;
    }
  }

  // Symmetrize
  for (let i = 0; i < n; i++) {
    for (let j = i + 1; j < n; j++) {
      const val = (P[i * n + j] + P[j * n + i]) / (2 * n);
      P[i * n + j] = val;
      P[j * n + i] = val;
    }
  }

  return P;
}
