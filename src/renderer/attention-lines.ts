import * as THREE from 'three';
import type { TokenCloud } from './token-cloud';

export class AttentionLines {
  private group: THREE.Group;
  private lines: THREE.Line[] = [];
  private scene: THREE.Scene;

  constructor(scene: THREE.Scene) {
    this.scene = scene;
    this.group = new THREE.Group();
    scene.add(this.group);
  }

  update(
    attentionMatrix: Float32Array | null,
    seqLen: number,
    numHeads: number,
    selectedHead: number,
    threshold: number,
    tokenCloud: TokenCloud,
    visible: boolean,
  ) {
    // Clear old lines
    for (const line of this.lines) {
      this.group.remove(line);
      line.geometry.dispose();
      (line.material as THREE.Material).dispose();
    }
    this.lines = [];

    if (!attentionMatrix || !visible || tokenCloud.count === 0) return;

    // Average across heads or pick one
    const headWeights = new Float32Array(seqLen * seqLen);
    if (selectedHead === -1) {
      for (let h = 0; h < numHeads; h++) {
        const offset = h * seqLen * seqLen;
        for (let i = 0; i < seqLen * seqLen; i++) {
          headWeights[i] += attentionMatrix[offset + i] / numHeads;
        }
      }
    } else {
      const offset = selectedHead * seqLen * seqLen;
      headWeights.set(attentionMatrix.subarray(offset, offset + seqLen * seqLen));
    }

    // Draw lines for attention weights above threshold
    for (let i = 0; i < seqLen; i++) {
      for (let j = 0; j < seqLen; j++) {
        if (i === j) continue;
        const w = headWeights[i * seqLen + j];
        if (w < threshold) continue;

        const p1 = tokenCloud.getPosition(i);
        const p2 = tokenCloud.getPosition(j);

        // Curved line via midpoint
        const mid = new THREE.Vector3().addVectors(p1, p2).multiplyScalar(0.5);
        mid.y += w * 0.5;

        const curve = new THREE.QuadraticBezierCurve3(p1, mid, p2);
        const geo = new THREE.BufferGeometry().setFromPoints(curve.getPoints(16));
        const mat = new THREE.LineBasicMaterial({
          color: new THREE.Color().setHSL(0.75 - w * 0.3, 0.8, 0.5 + w * 0.3),
          opacity: Math.min(w * 2, 0.8),
          transparent: true,
          linewidth: 1,
        });

        const line = new THREE.Line(geo, mat);
        this.group.add(line);
        this.lines.push(line);
      }
    }
  }
}
