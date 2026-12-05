import * as THREE from 'https://cdn.jsdelivr.net/npm/three@0.160.0/+esm';
import { STLLoader } from 'https://cdn.jsdelivr.net/npm/three@0.160.0/examples/jsm/loaders/STLLoader.js/+esm';

export function initHeroScene(canvas) {
  if (!canvas) return null;

  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(42, 1, 0.1, 100);
  camera.position.set(0, 0, 5.6);

  const renderer = new THREE.WebGLRenderer({ canvas, alpha: true, antialias: true });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
  renderer.outputColorSpace = THREE.SRGBColorSpace;

  scene.add(new THREE.HemisphereLight(0xd8f7f5, 0x142522, 1.25));

  const keyLight = new THREE.DirectionalLight(0xffffff, 3.2);
  keyLight.position.set(3, 4, 5);
  scene.add(keyLight);

  const rimLight = new THREE.DirectionalLight(0x46d7cf, 1.6);
  rimLight.position.set(-4, 1, -3);
  scene.add(rimLight);

  const brain = new THREE.Group();
  scene.add(brain);

  const material = new THREE.MeshStandardMaterial({
    color: 0xc3cccc,
    roughness: 0.82,
    metalness: 0.02,
  });

  const loader = new STLLoader();
  loader.load(
    new URL('../images/brain-model.stl', import.meta.url).href,
    (geometry) => {
      geometry.computeBoundingBox();
      const bounds = geometry.boundingBox;
      const center = bounds.getCenter(new THREE.Vector3());
      const size = bounds.getSize(new THREE.Vector3());
      const scale = 3.8 / Math.max(size.x, size.y, size.z);

      geometry.translate(-center.x, -center.y, -center.z);
      geometry.scale(scale, scale, scale);

      const mesh = new THREE.Mesh(geometry, material);
      mesh.rotation.x = -Math.PI / 2;
      brain.add(mesh);
      brain.rotation.x = -0.12;
    },
    undefined,
    (error) => {
      console.error('Unable to load the MRI-based brain model.', error);
    }
  );

  let targetRotX = 0;
  let targetRotY = 0;
  let pointerActive = false;

  function resize() {
    const { clientWidth, clientHeight } = canvas;
    if (clientWidth === 0 || clientHeight === 0) return;
    renderer.setSize(clientWidth, clientHeight, false);
    camera.aspect = clientWidth / clientHeight;
    camera.updateProjectionMatrix();
  }

  function onPointerMove(event) {
    const rect = canvas.getBoundingClientRect();
    const x = (event.clientX - rect.left) / rect.width - 0.5;
    const y = (event.clientY - rect.top) / rect.height - 0.5;
    targetRotY = x * 0.6;
    targetRotX = y * 0.4;
    pointerActive = true;
  }

  window.addEventListener('resize', resize);
  canvas.addEventListener('pointermove', onPointerMove);
  canvas.addEventListener('pointerleave', () => { pointerActive = false; });

  resize();

  let frame = 0;
  function animate() {
    frame += 1;
    const autoRotY = frame * 0.0014;
    brain.rotation.y += ((pointerActive ? targetRotY : autoRotY) - brain.rotation.y) * 0.04;
    brain.rotation.x += ((pointerActive ? targetRotX : -0.12) - brain.rotation.x) * 0.04;
    renderer.render(scene, camera);
    requestAnimationFrame(animate);
  }

  animate();

  return { scene, brain, resize };
}
