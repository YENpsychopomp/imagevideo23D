// three.js viewer for runs/<id>/scene/scene.glb (+ scene.json, aligned/viewer_points.ply).
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { PLYLoader } from 'three/addons/loaders/PLYLoader.js';
import { CSS2DRenderer, CSS2DObject } from 'three/addons/renderers/CSS2DRenderer.js';

const $ = (s) => document.querySelector(s);
let V = null; // current viewer state
const TOP_VIEW_CUT = 1.2; // metres: wall height in the top (plan) view

function init() {
  const wrap = $('#canvas-wrap');
  const renderer = new THREE.WebGLRenderer({ antialias: true, preserveDrawingBuffer: false });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = THREE.PCFSoftShadowMap;
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 1.05;
  renderer.outputColorSpace = THREE.SRGBColorSpace;
  renderer.localClippingEnabled = true;
  wrap.appendChild(renderer.domElement);

  const labelRenderer = new CSS2DRenderer();
  labelRenderer.domElement.style.position = 'absolute';
  labelRenderer.domElement.style.inset = '0';
  labelRenderer.domElement.style.pointerEvents = 'none';
  wrap.appendChild(labelRenderer.domElement);

  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0xe9e7e3);

  const persp = new THREE.PerspectiveCamera(38, 1, 0.05, 500);
  const ortho = new THREE.OrthographicCamera(-5, 5, 5, -5, 0.05, 500);
  const controls = new OrbitControls(persp, renderer.domElement);
  controls.enableDamping = true;
  controls.dampingFactor = 0.08;
  controls.screenSpacePanning = true;
  controls.maxPolarAngle = Math.PI * 0.495;
  // touch: one finger rotate, two fingers pinch-zoom + pan (OrbitControls defaults, made explicit)
  controls.touches = { ONE: THREE.TOUCH.ROTATE, TWO: THREE.TOUCH.DOLLY_PAN };

  const hemi = new THREE.HemisphereLight(0xffffff, 0xd6cfc3, 1.9);
  scene.add(hemi);
  const sun = new THREE.DirectionalLight(0xffffff, 1.6);
  sun.castShadow = true;
  sun.shadow.mapSize.set(4096, 4096);
  sun.shadow.bias = -0.0004;
  sun.shadow.normalBias = 0.02;
  sun.shadow.radius = 4;
  scene.add(sun, sun.target);

  const clipPlane = new THREE.Plane(new THREE.Vector3(0, -1, 0), 10);

  const state = {
    renderer, labelRenderer, scene, persp, ortho, camera: persp, controls, sun, clipPlane,
    root: null, furniture: [], labels: [], points: null, pointsLoaded: false,
    box: new THREE.Box3(), selected: null, selHelper: null, json: null, jobId: null, raf: 0,
  };

  const resize = () => {
    const w = wrap.clientWidth, h = wrap.clientHeight;
    renderer.setSize(w, h);
    labelRenderer.setSize(w, h);
    persp.aspect = w / h;
    persp.updateProjectionMatrix();
    fitOrtho(state);
  };
  new ResizeObserver(resize).observe(wrap);
  resize();

  // picking: a click (not a drag) on a piece of furniture
  let down = null;
  renderer.domElement.addEventListener('pointerdown', (e) => { down = [e.clientX, e.clientY]; });
  renderer.domElement.addEventListener('pointerup', (e) => {
    if (!down || Math.hypot(e.clientX - down[0], e.clientY - down[1]) > 6) return;
    pick(state, e);
  });

  // UI
  document.querySelectorAll('[data-view]').forEach((b) => b.addEventListener('click', () => setView(state, b.dataset.view)));
  $('#cut').addEventListener('input', (e) => setCut(state, parseFloat(e.target.value)));
  $('#t-labels').addEventListener('change', (e) => state.labels.forEach((l) => (l.visible = e.target.checked)));
  $('#t-furniture').addEventListener('change', (e) => {
    state.furniture.forEach((o) => (o.visible = e.target.checked));
    if (!e.target.checked) select(state, null);
  });
  $('#t-points').addEventListener('change', (e) => togglePoints(state, e.target.checked));

  const loop = () => {
    state.raf = requestAnimationFrame(loop);
    if (document.hidden || $('#view-viewer').classList.contains('hidden')) return;
    controls.update();
    renderer.render(scene, state.camera);
    labelRenderer.render(scene, state.camera);
  };
  loop();
  return state;
}

// ------------------------------------------------------------------ load ---
export async function openViewer(jobId) {
  if (!V) V = init();
  if (V.jobId === jobId && V.root) return;
  clearScene(V);
  V.jobId = jobId;
  $('#loading').classList.remove('hidden');
  $('#loading span').textContent = '載入模型中…';
  const base = `/runs/${encodeURIComponent(jobId)}`;
  $('#btn-download').href = `${base}/scene/scene.glb`;
  $('#btn-download').setAttribute('download', `${jobId}.glb`);
  try {
    const [json, gltf, status] = await Promise.all([
      fetch(`${base}/scene/scene.json`).then((r) => { if (!r.ok) throw new Error('scene.json'); return r.json(); }),
      new GLTFLoader().loadAsync(`${base}/scene/scene.glb`),
      fetch(`/api/jobs/${encodeURIComponent(jobId)}`).then((r) => (r.ok ? r.json() : {})).catch(() => ({})),
    ]);
    V.json = json;
    setupModel(V, gltf.scene, json);
    renderSide(V, json, status.warnings || []);
    $('#t-points').disabled = !status.has_points;
    setView(V, 'oblique');
    $('#loading').classList.add('hidden');
  } catch (e) {
    $('#loading span').textContent = `無法載入模型（${e.message}）`;
  }
}

export function closeViewer() { if (V) select(V, null); }

function clearScene(s) {
  select(s, null);
  if (s.root) s.scene.remove(s.root);
  if (s.points) s.scene.remove(s.points);
  s.labels.forEach((l) => { l.element.remove(); l.parent && l.parent.remove(l); });
  s.root = null; s.points = null; s.pointsLoaded = false; s.labels = []; s.furniture = [];
  $('#t-points').checked = false;
  $('#t-furniture').checked = true;
  $('#t-labels').checked = true;
}

function setupModel(s, root, json) {
  s.root = root;
  s.scene.add(root);
  root.updateMatrixWorld(true);
  root.traverse((o) => {
    if (o.name && o.name.startsWith('obj_') && o.parent === root) s.furniture.push(o);
    if (!o.isMesh) return;
    const top = topNode(o, root);
    const name = top ? top.name : '';
    const mats = Array.isArray(o.material) ? o.material : [o.material];
    mats.forEach((m) => {
      if (m.map) { m.map.anisotropy = s.renderer.capabilities.getMaxAnisotropy(); m.map.needsUpdate = true; }
    });
    if (name.startsWith('floor_')) {
      o.receiveShadow = true;
    } else if (name.startsWith('wall_') || name.startsWith('window_')) {
      // only walls (and window glass) are cut by the section slider
      o.material = o.material.clone();
      o.material.clippingPlanes = [s.clipPlane];
      o.material.clipShadows = true;
      o.material.side = THREE.DoubleSide;
      o.castShadow = !name.startsWith('window_');
      o.receiveShadow = true;
    } else {
      o.castShadow = true;
      o.receiveShadow = true;
    }
  });
  s.box.setFromObject(root);
  const ceiling = json.ceiling_height || s.box.max.y;
  const cut = $('#cut');
  cut.max = String(Math.max(1.05, Math.round(ceiling * 100) / 100));
  cut.value = cut.max;
  setCut(s, parseFloat(cut.value));

  // room labels (name + ping) at each room centre
  for (const r of json.rooms || []) {
    const div = document.createElement('div');
    div.className = 'room-label';
    div.innerHTML = `<span></span><small></small>`;
    div.querySelector('span').textContent = r.name;
    div.querySelector('small').textContent = r.area_label;
    const lbl = new CSS2DObject(div);
    lbl.position.fromArray(r.label_position_gl);
    lbl.position.y = 0.1;
    s.scene.add(lbl);
    s.labels.push(lbl);
  }

  // sun + shadow camera sized to the model
  const c = s.box.getCenter(new THREE.Vector3());
  const size = s.box.getSize(new THREE.Vector3());
  const r = Math.max(size.x, size.z) * 0.75 + 1;
  s.sun.position.set(c.x - r * 0.35, c.y + r * 2.6, c.z + r * 0.55); // high sun: short, soft shadows
  s.sun.target.position.copy(c);
  const sc = s.sun.shadow.camera;
  sc.left = -r; sc.right = r; sc.top = r; sc.bottom = -r; sc.near = 0.1; sc.far = r * 6;
  sc.updateProjectionMatrix();
}

function topNode(o, root) {
  let n = o;
  while (n.parent && n.parent !== root) n = n.parent;
  return n.parent === root ? n : null;
}

// ----------------------------------------------------------------- views ---
function fitOrtho(s) {
  if (!s.box || s.box.isEmpty()) return;
  const w = s.renderer.domElement.clientWidth || 1, h = s.renderer.domElement.clientHeight || 1;
  const size = s.box.getSize(new THREE.Vector3());
  const halfH = Math.max(size.z, size.x * h / w) / 2 * 1.12;
  s.ortho.left = -halfH * w / h; s.ortho.right = halfH * w / h;
  s.ortho.top = halfH; s.ortho.bottom = -halfH;
  s.ortho.updateProjectionMatrix();
}

function useCamera(s, cam) {
  s.camera = cam;
  s.controls.object = cam;
}

function setView(s, view) {
  if (!s.root) return;
  document.querySelectorAll('[data-view]').forEach((b) => b.classList.toggle('active', b.dataset.view === (view === 'reset' ? 'oblique' : view)));
  const c = s.box.getCenter(new THREE.Vector3());
  c.y = 0;
  const size = s.box.getSize(new THREE.Vector3());
  const span = Math.max(size.x, size.z, 3);
  if (view === 'top') {
    // orthographic, straight down, north (+y in the plan = -z in glTF) at the top of the screen
    useCamera(s, s.ortho);
    s.ortho.zoom = 1;
    fitOrtho(s);
    s.ortho.position.set(c.x, span * 3, c.z + 1e-4);
    s.controls.target.copy(c);
    s.controls.minPolarAngle = 0;
    // plan look: cut the walls at 1.2 m so door gaps and window glass show from above
    // (full-height walls hide them under the lintels); the slider can still change it
    const cut = $('#cut');
    const h = Math.min(TOP_VIEW_CUT, parseFloat(cut.max));
    if (parseFloat(cut.value) > h) {
      cut.value = String(h);
      setCut(s, h);
    }
  } else {
    useCamera(s, s.persp);
    const dist = span / (2 * Math.tan(THREE.MathUtils.degToRad(s.persp.fov / 2))) * 1.15;
    const el = THREE.MathUtils.degToRad(45), az = THREE.MathUtils.degToRad(-30);
    s.persp.position.set(c.x + dist * Math.cos(el) * Math.sin(az), dist * Math.sin(el), c.z + dist * Math.cos(el) * Math.cos(az));
    s.controls.target.copy(c);
    if (view === 'reset') {
      const cut = $('#cut');
      cut.value = cut.max;
      setCut(s, parseFloat(cut.max));
      select(s, null);
    }
  }
  s.camera.lookAt(c);
  s.camera.updateProjectionMatrix();
  s.controls.update();
}

function setCut(s, h) {
  s.clipPlane.constant = h + 0.001;
  $('#cut-val').textContent = `${h.toFixed(2)} m`;
}

// ---------------------------------------------------------------- points ---
async function togglePoints(s, on) {
  if (on && !s.pointsLoaded) {
    s.pointsLoaded = true;
    try {
      const geo = await new PLYLoader().loadAsync(`/runs/${encodeURIComponent(s.jobId)}/aligned/viewer_points.ply`);
      const mat = new THREE.PointsMaterial({ size: 0.02, vertexColors: geo.hasAttribute('color'), sizeAttenuation: true });
      s.points = new THREE.Points(geo, mat);
      s.points.rotation.x = -Math.PI / 2; // z-up point cloud -> y-up
      s.scene.add(s.points);
    } catch (e) {
      s.pointsLoaded = false;
      $('#t-points').checked = false;
      alert('無法載入點雲：' + e.message);
      return;
    }
  }
  if (s.points) s.points.visible = on;
}

// --------------------------------------------------------------- picking ---
const ray = new THREE.Raycaster();
function pick(s, e) {
  if (!s.root || !$('#t-furniture').checked) return;
  const rect = s.renderer.domElement.getBoundingClientRect();
  const p = new THREE.Vector2(((e.clientX - rect.left) / rect.width) * 2 - 1, -((e.clientY - rect.top) / rect.height) * 2 + 1);
  ray.setFromCamera(p, s.camera);
  const hits = ray.intersectObjects(s.furniture, true);
  select(s, hits.length ? topNode(hits[0].object, s.root) : null);
}

function select(s, node) {
  if (s.selHelper) { s.scene.remove(s.selHelper); s.selHelper.dispose?.(); s.selHelper = null; }
  s.selected = node;
  const info = node && s.json ? (s.json.objects || []).find((o) => o.node === node.name) : null;
  $('#info-empty').classList.toggle('hidden', !!info);
  $('#info-body').classList.toggle('hidden', !info);
  if (!info) return;
  s.selHelper = new THREE.BoxHelper(node, 0x2f4a3a);
  s.scene.add(s.selHelper);
  const cat = info.category.replace(/_/g, ' ');
  $('#info-cat').textContent = `${info.label_zh}（${cat}）`;
  const z = info.size_cm;
  $('#info-size').textContent = `寬 ${z.w} × 深 ${z.d} × 高 ${z.h} cm`;
  const room = (s.json.rooms || []).find((r) => (r.objects || []).includes(info.node));
  $('#info-room').textContent = room ? room.name : '—';
}

// ------------------------------------------------------------------ side ---
function renderSide(s, json, warnings) {
  const ul = $('#room-list');
  ul.innerHTML = '';
  for (const r of json.rooms || []) {
    const li = document.createElement('li');
    li.innerHTML = '<span class="n"></span><span class="area"></span>';
    li.querySelector('.n').textContent = r.name;
    li.querySelector('.area').textContent = `${r.area_label} · ${r.area_m2.toFixed(1)} m²`;
    ul.appendChild(li);
  }
  const el = $('#viewer-warnings');
  if (!warnings.length) { el.classList.add('hidden'); return; }
  el.innerHTML = '<strong>注意</strong><ul></ul>';
  warnings.forEach((w) => { const li = document.createElement('li'); li.textContent = w.message; el.querySelector('ul').appendChild(li); });
  el.classList.remove('hidden');
}
