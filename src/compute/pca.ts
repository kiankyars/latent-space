/**
 * PCA via power iteration on CPU (Phase 4).
 * Projects [seqLen, hiddenDim] embeddings down to 3D.
 * Will migrate to WebGPU compute shader for larger inputs.
 */

export function computePCA(
  hiddenState: Float32Array,
  seqLen: number,
  hiddenDim: number,
): Float32Array {
  // Center the data
  const mean = new Float32Array(hiddenDim);
  for (let i = 0; i < seqLen; i++) {
    for (let d = 0; d < hiddenDim; d++) {
      mean[d] += hiddenState[i * hiddenDim + d];
    }
  }
  for (let d = 0; d < hiddenDim; d++) mean[d] /= seqLen;

  const centered = new Float32Array(seqLen * hiddenDim);
  for (let i = 0; i < seqLen; i++) {
    for (let d = 0; d < hiddenDim; d++) {
      centered[i * hiddenDim + d] = hiddenState[i * hiddenDim + d] - mean[d];
    }
  }

  // Extract top-3 principal components via power iteration
  const components: Float32Array[] = [];
  const deflected = new Float32Array(centered);

  for (let pc = 0; pc < 3; pc++) {
    const eigenvector = powerIteration(deflected, seqLen, hiddenDim, 50);
    components.push(eigenvector);

    // Deflate: remove this component from the data
    for (let i = 0; i < seqLen; i++) {
      let proj = 0;
      for (let d = 0; d < hiddenDim; d++) {
        proj += deflected[i * hiddenDim + d] * eigenvector[d];
      }
      for (let d = 0; d < hiddenDim; d++) {
        deflected[i * hiddenDim + d] -= proj * eigenvector[d];
      }
    }
  }

  // Project each token onto the 3 components
  const result = new Float32Array(seqLen * 3);
  for (let i = 0; i < seqLen; i++) {
    for (let pc = 0; pc < 3; pc++) {
      let dot = 0;
      for (let d = 0; d < hiddenDim; d++) {
        dot += centered[i * hiddenDim + d] * components[pc][d];
      }
      result[i * 3 + pc] = dot;
    }
  }

  // Normalize to reasonable visual scale
  normalizePositions(result, seqLen);
  return result;
}

function powerIteration(
  data: Float32Array,
  rows: number,
  cols: number,
  iterations: number,
): Float32Array {
  // Compute X^T * X * v repeatedly
  let v = new Float32Array(cols);
  for (let d = 0; d < cols; d++) v[d] = Math.random() - 0.5;
  normalize(v);

  for (let iter = 0; iter < iterations; iter++) {
    // w = X * v  (rows-length vector)
    const w = new Float32Array(rows);
    for (let i = 0; i < rows; i++) {
      let sum = 0;
      for (let d = 0; d < cols; d++) {
        sum += data[i * cols + d] * v[d];
      }
      w[i] = sum;
    }

    // v_new = X^T * w  (cols-length vector)
    const vNew = new Float32Array(cols);
    for (let d = 0; d < cols; d++) {
      let sum = 0;
      for (let i = 0; i < rows; i++) {
        sum += data[i * cols + d] * w[i];
      }
      vNew[d] = sum;
    }

    normalize(vNew);
    v = vNew;
  }

  return v;
}

function normalize(v: Float32Array) {
  let norm = 0;
  for (let i = 0; i < v.length; i++) norm += v[i] * v[i];
  norm = Math.sqrt(norm);
  if (norm > 0) for (let i = 0; i < v.length; i++) v[i] /= norm;
}

function normalizePositions(positions: Float32Array, count: number) {
  let maxAbs = 0;
  for (let i = 0; i < count * 3; i++) {
    maxAbs = Math.max(maxAbs, Math.abs(positions[i]));
  }
  if (maxAbs > 0) {
    const scale = 4.0 / maxAbs; // fit into [-4, 4] range
    for (let i = 0; i < count * 3; i++) {
      positions[i] *= scale;
    }
  }
}
