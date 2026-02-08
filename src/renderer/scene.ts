import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';

export class SceneManager {
  renderer!: THREE.WebGLRenderer;
  scene: THREE.Scene;
  camera: THREE.PerspectiveCamera;
  controls!: OrbitControls;
  private container: HTMLElement;
  private animationCallbacks: Array<(dt: number) => void> = [];
  private clock = new THREE.Clock();

  constructor(container: HTMLElement) {
    this.container = container;
    this.scene = new THREE.Scene();
    this.camera = new THREE.PerspectiveCamera(60, window.innerWidth / window.innerHeight, 0.1, 1000);
    this.camera.position.set(0, 2, 8);
  }

  async init(): Promise<boolean> {
    // Try WebGPU first, fallback to WebGL
    let useWebGPU = false;
    if ('gpu' in navigator) {
      const adapter = await (navigator as any).gpu?.requestAdapter();
      if (adapter) useWebGPU = true;
    }

    // For now use WebGL renderer (Three.js WebGPU renderer requires additional setup)
    // We'll use raw WebGPU for compute shaders separately
    this.renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    this.renderer.setSize(window.innerWidth, window.innerHeight);
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
    this.renderer.toneMappingExposure = 1.2;
    this.container.appendChild(this.renderer.domElement);

    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.08;
    this.controls.minDistance = 2;
    this.controls.maxDistance = 50;

    this.setupScene();
    this.setupLights();
    this.setupResize();

    return useWebGPU;
  }

  private setupScene() {
    this.scene.background = new THREE.Color(0x0a0a0f);
    this.scene.fog = new THREE.FogExp2(0x0a0a0f, 0.035);

    // Subtle grid
    const grid = new THREE.GridHelper(20, 40, 0x1a1a2e, 0x0f0f1a);
    grid.position.y = -2;
    this.scene.add(grid);
  }

  private setupLights() {
    const ambient = new THREE.AmbientLight(0x404060, 0.5);
    this.scene.add(ambient);

    const point1 = new THREE.PointLight(0x8b5cf6, 1.5, 30);
    point1.position.set(5, 5, 5);
    this.scene.add(point1);

    const point2 = new THREE.PointLight(0x06b6d4, 1.0, 30);
    point2.position.set(-5, 3, -5);
    this.scene.add(point2);
  }

  private setupResize() {
    window.addEventListener('resize', () => {
      this.camera.aspect = window.innerWidth / window.innerHeight;
      this.camera.updateProjectionMatrix();
      this.renderer.setSize(window.innerWidth, window.innerHeight);
    });
  }

  onAnimate(cb: (dt: number) => void) {
    this.animationCallbacks.push(cb);
  }

  start() {
    const loop = () => {
      requestAnimationFrame(loop);
      const dt = this.clock.getDelta();
      this.controls.update();
      for (const cb of this.animationCallbacks) cb(dt);
      this.renderer.render(this.scene, this.camera);
    };
    loop();
  }
}
