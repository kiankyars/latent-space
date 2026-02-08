import * as THREE from 'three';
import type { VizState } from '../types';

const PALETTE = [
  0x8b5cf6, 0x06b6d4, 0xf59e0b, 0xef4444, 0x10b981,
  0xec4899, 0x3b82f6, 0xf97316, 0x14b8a6, 0xa855f7,
  0x6366f1, 0x84cc16, 0xe11d48, 0x0ea5e9, 0xd946ef,
];

export class TokenCloud {
  private mesh: THREE.InstancedMesh;
  private material: THREE.MeshStandardMaterial;
  private startPositions: Float32Array;
  private currentPositions: Float32Array;
  private targetPositions: Float32Array;
  private maxTokens: number;
  private activeCount = 0;
  private lerpProgress = 1.0;
  private dummy = new THREE.Object3D();
  private labels: HTMLDivElement[] = [];
  private labelContainer: HTMLDivElement;
  private tokens: string[] = [];
  private scene: THREE.Scene;
  private camera: THREE.PerspectiveCamera;

  constructor(scene: THREE.Scene, camera: THREE.PerspectiveCamera, maxTokens = 128) {
    this.scene = scene;
    this.camera = camera;
    this.maxTokens = maxTokens;

    const geo = new THREE.SphereGeometry(1, 24, 24);
    this.material = new THREE.MeshStandardMaterial({
      metalness: 0.3,
      roughness: 0.4,
      emissive: new THREE.Color(0x8b5cf6),
      emissiveIntensity: 0.2,
    });

    this.mesh = new THREE.InstancedMesh(geo, this.material, maxTokens);
    this.mesh.count = 0;
    this.mesh.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
    scene.add(this.mesh);

    this.startPositions = new Float32Array(maxTokens * 3);
    this.currentPositions = new Float32Array(maxTokens * 3);
    this.targetPositions = new Float32Array(maxTokens * 3);

    // Label overlay container
    this.labelContainer = document.createElement('div');
    this.labelContainer.style.cssText = 'position:absolute;top:0;left:0;width:100%;height:100%;pointer-events:none;overflow:hidden;';
    document.getElementById('canvas-container')!.appendChild(this.labelContainer);
  }

  setTokens(tokens: string[]) {
    this.tokens = tokens;
    this.activeCount = Math.min(tokens.length, this.maxTokens);
    this.mesh.count = this.activeCount;

    // Update colors per token
    for (let i = 0; i < this.activeCount; i++) {
      const color = new THREE.Color(PALETTE[i % PALETTE.length]);
      this.mesh.setColorAt(i, color);
    }
    if (this.mesh.instanceColor) this.mesh.instanceColor.needsUpdate = true;

    // Rebuild labels
    this.labelContainer.innerHTML = '';
    this.labels = [];
    for (let i = 0; i < this.activeCount; i++) {
      const div = document.createElement('div');
      div.style.cssText = `
        position:absolute; font-size:11px; color:rgba(255,255,255,0.8);
        background:rgba(10,10,15,0.7); padding:2px 6px; border-radius:4px;
        white-space:nowrap; pointer-events:none; transform:translate(-50%,-100%);
        border:1px solid rgba(${PALETTE[i % PALETTE.length] >> 16 & 0xff},${PALETTE[i % PALETTE.length] >> 8 & 0xff},${PALETTE[i % PALETTE.length] & 0xff},0.4);
      `;
      div.textContent = tokens[i];
      this.labelContainer.appendChild(div);
      this.labels.push(div);
    }
  }

  setPositions(positions: Float32Array, animate = true) {
    if (animate && this.activeCount > 0) {
      this.startPositions.set(this.currentPositions);
      this.targetPositions.set(positions);
      this.lerpProgress = 0;
    } else {
      this.startPositions.set(positions);
      this.currentPositions.set(positions);
      this.targetPositions.set(positions);
      this.lerpProgress = 1;
      this.applyPositions(this.currentPositions);
    }
  }

  private applyPositions(pos: Float32Array) {
    for (let i = 0; i < this.activeCount; i++) {
      this.dummy.position.set(pos[i * 3], pos[i * 3 + 1], pos[i * 3 + 2]);
      this.dummy.scale.setScalar(0.15);
      this.dummy.updateMatrix();
      this.mesh.setMatrixAt(i, this.dummy.matrix);
    }
    this.mesh.instanceMatrix.needsUpdate = true;
  }

  update(dt: number, state: VizState) {
    // Update point size
    const scale = state.pointSize;
    if (this.lerpProgress < 1) {
      this.lerpProgress = Math.min(1, this.lerpProgress + dt * 2.5);
      const t = smoothstep(this.lerpProgress);
      for (let i = 0; i < this.activeCount * 3; i++) {
        this.currentPositions[i] = this.startPositions[i] + (this.targetPositions[i] - this.startPositions[i]) * t;
      }
    }

    for (let i = 0; i < this.activeCount; i++) {
      this.dummy.position.set(
        this.currentPositions[i * 3],
        this.currentPositions[i * 3 + 1],
        this.currentPositions[i * 3 + 2],
      );
      this.dummy.scale.setScalar(scale);
      this.dummy.updateMatrix();
      this.mesh.setMatrixAt(i, this.dummy.matrix);
    }
    if (this.activeCount > 0) this.mesh.instanceMatrix.needsUpdate = true;

    // Update label positions
    this.updateLabels();
  }

  private updateLabels() {
    const vec = new THREE.Vector3();
    for (let i = 0; i < this.activeCount; i++) {
      vec.set(this.currentPositions[i * 3], this.currentPositions[i * 3 + 1] + 0.3, this.currentPositions[i * 3 + 2]);
      vec.project(this.camera);
      const x = (vec.x * 0.5 + 0.5) * window.innerWidth;
      const y = (-vec.y * 0.5 + 0.5) * window.innerHeight;
      this.labels[i].style.left = `${x}px`;
      this.labels[i].style.top = `${y}px`;
      this.labels[i].style.display = vec.z > 1 ? 'none' : 'block';
    }
  }

  getPosition(index: number): THREE.Vector3 {
    return new THREE.Vector3(
      this.currentPositions[index * 3],
      this.currentPositions[index * 3 + 1],
      this.currentPositions[index * 3 + 2],
    );
  }

  get count() { return this.activeCount; }
}

function smoothstep(t: number): number {
  return t * t * (3 - 2 * t);
}
