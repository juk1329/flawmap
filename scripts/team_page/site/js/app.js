// flawmap 모델링 비교: one example capture, three panels of models of it that turn together.
//   11-20 team examples (DEFAULT_PANELS):
//     기존 (C0): the service's model before: the inspection texture on the fitted plate, a synthetic room's light
//     안 된 방법 (C5a): plain 3D Gaussian splatting of the whole frame (cut to a box around the device)
//     최종 (C7 5라운드): the measured reflection map plus the real frames' residuals (web/recon/mesh_hybrid.js)
//   11-26 new objects: panels listed in examples.json (``panels``; a panel with ``variants`` gets switch
//     buttons under it): the plate path's inspection surface and realistic view, the CLI mesh prototype,
//     and the realistic view of the code before and after the speed work.
// Every model is in its example's device frame (metres; +z out of the screen; the mesh prototype was moved
// into the plate run's frame by scripts/team_page/build.py), so one camera serves all three.
// three.js comes from the CDN's module builds (no import map: the page may be wrapped after other scripts).
import * as THREE from 'https://cdn.jsdelivr.net/npm/three@0.180.0/+esm';
import { OrbitControls } from 'https://cdn.jsdelivr.net/npm/three@0.180.0/examples/jsm/controls/OrbitControls.js/+esm';
import { GLTFLoader } from 'https://cdn.jsdelivr.net/npm/three@0.180.0/examples/jsm/loaders/GLTFLoader.js/+esm';
import { RoomEnvironment } from 'https://cdn.jsdelivr.net/npm/three@0.180.0/examples/jsm/environments/RoomEnvironment.js/+esm';
import { loadSplat } from './gs_lite.js';

// The artifact host serves web types only, so binary files (.glb .f16 .bin .splat) are published as
// base64 text beside their names (<name>.b64.txt, scripts/team_page/build.py). This wrapper answers a
// fetch of the binary name with the decoded bytes, so three.js's loaders and the C7 modules read them as usual.
const BINARY = /\.(glb|f16|bin|splat)$/;
const rawFetch = window.fetch.bind(window);
window.fetch = async (input, init) => {
  const url = typeof input === 'string' ? input : input.url;
  if (!BINARY.test(new URL(url, location.href).pathname)) return rawFetch(input, init);
  const r = await rawFetch(`${url}.b64.txt`, init?.signal ? { signal: init.signal } : undefined);
  if (!r.ok) return r;
  const text = await r.text();
  const bin = atob(text);
  const bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
  return new Response(bytes, { status: 200, headers: { 'Content-Type': 'application/octet-stream' } });
};

const $ = (id) => document.getElementById(id);
const reduce = matchMedia('(prefers-reduced-motion: reduce)').matches;
const DATA = './data/';
const FACE_KO = { back: '뒷면', screen: '화면' };

// the 11-20 examples' three panels (their data: ex.files, ex.faces, ex.pins)
const DEFAULT_PANELS = (ex) => [
  { kind: 'surface', tone: 'old', chip: '기존', title: '기존 (C0)',
    text: '검사용 텍스처를 촬영본에서 잰 판 모델에 입히고, 가짜 방 조명으로 비췄습니다. 하자를 판단하는 표면은 정확하지만 무광 판처럼 보입니다.',
    files: ex.files, pins: ex.pins },
  { kind: 'splats', tone: 'fail', chip: '안 된 방법', title: '안 된 방법: 가우시안 스플래팅 (C5a)',
    text: '영상 전체로 3D 가우시안 수십만 개를 학습했습니다. 찍은 방향에서는 사진 같지만, 돌리면 떠다니는 점과 번진 면이 드러납니다. 기기 주변 상자만 잘라 실었습니다.',
    faces: ex.faces },
  { kind: 'c7', tone: 'final', chip: '최종', title: '최종: C7 5라운드',
    text: '같은 녹화에서 잰 방의 반사 지도로 광택을 그리고, 찍은 방향 가까이에서는 실제 프레임의 세부를 더합니다. 돌려도 튀거나 깨지지 않게 다듬었습니다.',
    faces: ex.faces, files: { model: ex.files.model, overlay: ex.files.overlay }, pins: ex.pins },
];

// ------------------------------------------------------------------ the shared camera
const bench = $('bench');
const camera = new THREE.PerspectiveCamera(30, 4 / 3, 0.005, 20);
const controls = new OrbitControls(camera, bench);
controls.enableDamping = !reduce;
controls.dampingFactor = 0.1;
controls.enablePan = false;
controls.rotateSpeed = 0.8;
// The bench holds the mats and their captions. A drag on a mat turns the models (on a phone, where the
// panels stack, a vertical swipe still scrolls: the mats' touch-action is in the page's CSS); the captions
// scroll the page and take clicks and wheel turns as usual. OrbitControls sets touch-action none on its
// element, so the bench gets pan-y back here.
bench.style.touchAction = 'pan-y';
for (const c of bench.querySelectorAll('.cap')) {
  for (const ev of ['pointerdown', 'wheel', 'contextmenu']) c.addEventListener(ev, (e) => e.stopPropagation(), { passive: true });
}
let dirtyUntil = 0;
const markDirty = (ms = 150) => { dirtyUntil = Math.max(dirtyUntil, performance.now() + ms); };
controls.addEventListener('change', () => markDirty(250));

// ------------------------------------------------------------------ panels
function makePanel(n) {
  const el = $(`panel-${n}`);
  const canvas = el.querySelector('canvas');
  const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true, powerPreference: 'high-performance' });
  renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
  renderer.outputColorSpace = THREE.SRGBColorSpace;
  const p = { n, el, canvas, renderer, state: el.querySelector('.state'), chip: el.querySelector('.chip-t'), cap: $(`cap-${n}`),
    choices: [], pick: 0 };
  p.load = newLoad(p);
  return p;
}
const panels = [makePanel(1), makePanel(2), makePanel(3)];

// One load of one panel: its own scene, parts, defect marks and blob addresses. A load that another
// example or variant has overtaken keeps adding to its own scene, never to the new one, and is thrown
// away when it ends.
function newLoad(p) {
  return { scene: new THREE.Scene(), parts: [], marks: [], urls: [], renderer: p.renderer };
}
function dropLoad(l) {
  for (const x of l.parts) { try { x.dispose?.(); } catch { /* already gone */ } }
  for (const u of l.urls) URL.revokeObjectURL(u);
  l.parts = []; l.marks = []; l.urls = [];
}

const gltfCache = new Map();
function loadGltf(url) {
  if (!gltfCache.has(url)) gltfCache.set(url, new GLTFLoader().loadAsync(url));
  return gltfCache.get(url).then((g) => g.scene.clone(true));
}
function firstMesh(root) {
  let mesh = null;
  root.traverse((o) => { if (o.isMesh && !mesh) mesh = o; });
  if (mesh && !mesh.geometry.attributes.normal) mesh.geometry.computeVertexNormals();
  return mesh;
}
function loadTex(url, srgb = true) {
  return new Promise((res, rej) => new THREE.TextureLoader().load(url, (t) => {
    t.flipY = false; t.colorSpace = srgb ? THREE.SRGBColorSpace : THREE.NoColorSpace; t.anisotropy = 8; res(t);
  }, undefined, rej));
}

// ------------------------------------------------------------------ defect marks ("하자 표시")
let showMarks = false;
// the bundle's defect outlines in the model's atlas, laid over the model's own surface
async function addOverlay(l, mesh, spec, base) {
  if (!spec.files?.overlay || !mesh) return;
  const map = await loadTex(base + spec.files.overlay);
  const m = new THREE.Mesh(mesh.geometry, new THREE.MeshBasicMaterial({ map, transparent: true, depthWrite: false,
    polygonOffset: true, polygonOffsetFactor: -4, polygonOffsetUnits: -4, side: THREE.DoubleSide }));
  m.position.copy(mesh.position); m.quaternion.copy(mesh.quaternion); m.scale.copy(mesh.scale);
  m.renderOrder = 2;
  m.visible = showMarks;
  l.scene.add(m);
  l.marks.push(m);
  l.parts.push({ dispose() { m.material.dispose(); map.dispose(); } });
}
// a dot at each defect's centre, the same size at any zoom, hidden behind the device
let dotTex = null;
function dotTexture() {
  if (dotTex) return dotTex;
  const c = document.createElement('canvas');
  c.width = c.height = 64;
  const g = c.getContext('2d');
  const pin = getComputedStyle(document.documentElement).getPropertyValue('--pin').trim() || '#d92d20';
  g.fillStyle = '#ffffff'; g.beginPath(); g.arc(32, 32, 30, 0, 2 * Math.PI); g.fill();
  g.fillStyle = pin; g.beginPath(); g.arc(32, 32, 21, 0, 2 * Math.PI); g.fill();
  dotTex = new THREE.CanvasTexture(c);
  dotTex.colorSpace = THREE.SRGBColorSpace;
  return dotTex;
}
function addPins(l, spec) {
  if (!spec.pins?.length) return;
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.Float32BufferAttribute(spec.pins.flat(), 3));
  const mat = new THREE.PointsMaterial({ map: dotTexture(), size: 11, sizeAttenuation: false, transparent: true, depthWrite: false, alphaTest: 0.2 });
  const pts = new THREE.Points(g, mat);
  pts.renderOrder = 3;
  pts.visible = showMarks;
  l.scene.add(pts);
  l.marks.push(pts);
  l.parts.push({ dispose() { g.dispose(); mat.dispose(); } });
}
const marksBtn = $('marks');
marksBtn.addEventListener('click', () => {
  showMarks = !showMarks;
  marksBtn.setAttribute('aria-pressed', String(showMarks));
  for (const p of panels) for (const m of p.load.marks) m.visible = showMarks;
  markDirty(300);
});

// ------------------------------------------------------------------ what a panel can show
// the inspection surface (the plate, or the mesh prototype): the result viewer's material and lights
// before the realistic view (web/viewer.js)
async function loadSurface(l, spec, base) {
  const pmrem = new THREE.PMREMGenerator(l.renderer);
  const env = pmrem.fromScene(new RoomEnvironment(), 0.04).texture;
  l.parts.push({ dispose() { env.dispose(); pmrem.dispose(); } });
  l.scene.environment = env;
  l.scene.add(new THREE.HemisphereLight(0xffffff, 0x9aa0a8, 0.7));
  const head = new THREE.DirectionalLight(0xffffff, 0.9);
  l.scene.add(head);
  const f = spec.files;
  const [root, tex, rough] = await Promise.all([loadGltf(base + f.model), loadTex(base + f.texture),
    f.roughness ? loadTex(base + f.roughness, false).catch(() => null) : Promise.resolve(null)]);
  const mesh = firstMesh(root);
  mesh.material = new THREE.MeshStandardMaterial({ map: tex, roughness: rough ? 1.0 : 0.55, roughnessMap: rough, metalness: 0,
    envMapIntensity: 0.9, side: THREE.DoubleSide });
  l.scene.add(mesh);
  l.parts.push({ update(cam) { head.position.copy(cam.position); },
    dispose() { mesh.material.dispose(); tex.dispose(); rough?.dispose(); } });
  await addOverlay(l, mesh, spec, base);
}

// plain Gaussian splatting: one splat model per recording (gs_lite.js). A recording of the back has the
// floor where the screen is (and the other way round), so with two recordings each is drawn from its own face's side.
const FACE_N = { screen: 1, back: -1 };   // the face's outward normal along the device z
async function loadSplats(l, spec, base) {
  const faces = (spec.faces || []).filter((f) => f.gs);
  if (!faces.length) throw new Error('이 예시의 가우시안 결과가 없습니다');
  const only = faces.length > 1;
  await Promise.all(faces.map(async (f) => {
    const s = await loadSplat(base + f.gs.file, { shUrl: f.gs.sh && base + f.gs.sh, shRest: f.gs.sh_rest || 0, shScale: f.gs.sh_scale || 1 });
    l.scene.add(s.mesh);
    const side = FACE_N[f.face] ?? 1;
    l.parts.push({
      update(cam, renderer) {
        s.mesh.visible = !only || cam.position.z * side >= 0;
        if (s.mesh.visible) s.update(cam, renderer);
      },
      dispose() { s.dispose(); },
    });
  }));
}

// the realistic view (C7): one layer per filmed face; a second face's layer draws its own face only, over the first
let hybrid = null;
async function loadC7(l, spec, base) {
  hybrid = hybrid || await import('./recon/mesh_hybrid.js');
  let first = null;
  for (const [k, f] of spec.faces.entries()) {
    const dir = base + f.c7.replace(/[^/]*$/, '');
    const man = await (await fetch(base + f.c7)).json();
    if (man.ulr?.pack) {
      const blob = await (await fetch(dir + man.ulr.pack)).blob();
      for (const v of man.ulr.views) {
        const [off, len] = v.range;
        v.url = URL.createObjectURL(blob.slice(off, off + len, 'image/webp'));
        l.urls.push(v.url);
      }
    }
    const part = await hybrid.create({ base: dir, manifest: man, scene: l.scene, onlyFace: k > 0, depthBias: k > 0 ? 1 : 0,
      onLoad: () => markDirty(250) });
    l.parts.push(part);
    first = first || part.mesh;
  }
  await addOverlay(l, first, spec, base);
}

const LOADERS = { surface: loadSurface, splats: loadSplats, c7: loadC7 };
let current = null;

async function loadPanel(p, ex) {
  const spec = p.choices[p.pick];
  p.el.className = `mat tone-${spec.tone}`;
  p.chip.textContent = spec.chip;
  p.canvas.setAttribute('aria-label', spec.title);
  dropLoad(p.load);
  const l = newLoad(p);
  p.load = l;
  p.state.hidden = false;
  p.state.textContent = '불러오는 중…';
  try {
    const base = `${DATA}${ex.id}/`;
    await LOADERS[spec.kind](l, spec, base);
    if (spec.kind !== 'splats') addPins(l, spec);
    if (p.load === l) p.state.hidden = true;
  } catch (e) {
    if (p.load === l) p.state.textContent = `불러오지 못했습니다: ${e?.message || e}`;
  }
  if (p.load !== l) dropLoad(l);       // overtaken by another example or variant while loading
  markDirty(600);
}

function renderCap(p) {
  const spec = p.choices[p.pick];
  const sw = p.choices.length > 1
    ? `<div class="variants" role="group" aria-label="${esc(spec.chip)} 고르기">${p.choices.map((c, i) =>
      `<button type="button" class="btn small" data-i="${i}" aria-pressed="${i === p.pick}">${esc(c.variant)}</button>`).join('')}</div>`
    : '';
  p.cap.innerHTML = `<p><span class="dot tone-${spec.tone}" aria-hidden="true"></span><b>${esc(spec.title)}.</b> ${esc(spec.text)}</p>${sw}`;
  for (const b of p.cap.querySelectorAll('.variants .btn')) {
    b.addEventListener('click', () => {
      if (+b.dataset.i === p.pick) return;
      p.pick = +b.dataset.i;
      renderCap(p);
      loadPanel(p, current);
    });
  }
}

async function showExample(ex) {
  current = ex;
  renderNotes(ex);
  aimCamera(ex, 'oblique');
  const specs = ex.panels || DEFAULT_PANELS(ex);
  panels.forEach((p, i) => {
    p.choices = specs[i].variants || [specs[i]];
    p.pick = Math.min(specs[i].pick || 0, p.choices.length - 1);
    renderCap(p);
  });
  await Promise.all(panels.map((p) => loadPanel(p, ex)));
}

// ------------------------------------------------------------------ views
// For checks before publishing: look through one of the recording's cameras (T: device-frame pose in
// mm with OpenCV axes, row-major 4×4; K: its intrinsics). Dragging again leaves this view.
let lookMode = false;
window.__flawmapLook = (T, K, h) => {
  const m = new THREE.Matrix4().set(...T.flat()).multiply(new THREE.Matrix4().makeScale(1, -1, -1));
  camera.position.setFromMatrixPosition(m).multiplyScalar(1e-3);
  camera.quaternion.setFromRotationMatrix(m);
  camera.fov = THREE.MathUtils.radToDeg(2 * Math.atan(h / 2 / K[1][1]));
  camera.updateProjectionMatrix();
  lookMode = true;
  markDirty(1500);
};
controls.addEventListener('start', () => {
  if (!lookMode) return;
  lookMode = false;
  camera.fov = 30;
  camera.updateProjectionMatrix();
  const fwd = new THREE.Vector3(0, 0, -1).applyQuaternion(camera.quaternion);
  controls.target.copy(camera.position).addScaledVector(fwd, camera.position.length());
});
let upSign = 1;
function aimCamera(ex, how) {
  lookMode = false;
  camera.fov = 30;
  camera.updateProjectionMatrix();
  const main = ex.faces[0]?.face || 'screen';
  upSign = main === 'back' ? -1 : 1;
  camera.up.set(0, 0, upSign);
  const L = ex.size_mm[0] * 1e-3;
  const d = (L / 2) / Math.tan(THREE.MathUtils.degToRad(camera.fov / 2)) * 1.25;
  const el = { top: 89.5, oblique: 38, side: 6, flip: -55 }[how] ?? 38;
  const az = THREE.MathUtils.degToRad(-60);
  const e = THREE.MathUtils.degToRad(el);
  const dir = new THREE.Vector3(Math.cos(e) * Math.cos(az), Math.cos(e) * Math.sin(az), Math.sin(e) * upSign);
  camera.position.copy(dir.multiplyScalar(d));
  controls.target.set(0, 0, 0);
  controls.minDistance = d * 0.25;
  controls.maxDistance = d * 2.5;
  camera.lookAt(0, 0, 0);
  controls.update();
  markDirty(400);
}
for (const b of document.querySelectorAll('[data-view]')) {
  b.addEventListener('click', () => { if (current) aimCamera(current, b.dataset.view); });
}
const spinBtn = $('spin');
function setSpin(on) {
  controls.autoRotate = on;
  controls.autoRotateSpeed = 2.0;
  spinBtn.setAttribute('aria-pressed', String(on));
  spinBtn.textContent = on ? '돌리기 멈춤' : '천천히 돌리기';
  markDirty();
}
spinBtn.addEventListener('click', () => setSpin(!controls.autoRotate));

// ------------------------------------------------------------------ notes beside the bench
const esc = (s) => String(s ?? '').replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
function renderNotes(ex) {
  $('exTitle').textContent = ex.title;
  $('exKind').textContent = `${ex.kind} · ${ex.device}`;
  $('exLook').textContent = ex.look;
  const rows = ex.facts || [
    ['놓인 상태', ex.place],
    ['잰 크기', `${ex.size_mm[0]} × ${ex.size_mm[1]} × ${ex.size_mm[2]} mm`],
    ['찾은 하자', `${ex.defects}곳 (검수 결과, 세 모델과 무관)`],
  ];
  $('exFacts').innerHTML = rows.map(([k, v]) => `<div><dt>${esc(k)}</dt><dd>${esc(v)}</dd></div>`).join('');
  $('exFaces').innerHTML = ex.items
    ? ex.items.map(([k, v]) => `<li><b>${esc(k)}</b>: ${esc(v)}</li>`).join('')
    : ex.faces.map((f) => {
      const c = f.choice || {};
      const sep = c.min_view_sep_deg ? `거의 같은 방향의 사진을 3° 간격으로 줄임 (모든 사진으로는 회전 튐 ${c.turn_jump_every_view}배)` : `사진 ${f.active || f.views}장 모두 사용 (회전 튐 ${c.turn_jump_every_view}배)`;
      const val = f.frames?.val ? `검증 프레임 ${f.frames.val}장으로 고름` : '녹화가 짧아 검증 구간이 없어 기본값';
      return `<li><b>${esc(FACE_KO[f.face] || f.face)}</b>: 학습 프레임 ${f.frames?.train ?? '?'}장, ${sep}.
        설정 fade ${(c.fade_deg || []).join('–')}°, β ${c.beta} (${val}).${f.gs ? ` 가우시안 ${f.gs.splats.toLocaleString()}개 (학습된 ${f.gs.splats_trained.toLocaleString()}개 중 기기 주변).` : ''}</li>`;
    }).join('');
}

// ------------------------------------------------------------------ example picker (and #name links)
const hashName = (ex) => ex.id.replace(/_/g, '-');
let list = [];
function renderPicker() {
  const nav = $('picker');
  const groups = [];
  for (const [i, ex] of list.entries()) {
    const g = ex.group || '';
    if (!groups.length || groups[groups.length - 1].name !== g) groups.push({ name: g, items: [] });
    groups[groups.length - 1].items.push([i, ex]);
  }
  nav.innerHTML = groups.map((g) => `<div class="pick-group" role="group" aria-label="${esc(g.name || '예시')}">
      ${g.name ? `<span class="pick-g">${esc(g.name)}</span>` : ''}
      ${g.items.map(([i, ex]) => `<button type="button" class="pick" data-i="${i}" aria-pressed="false">
        <span class="pick-t">${esc(ex.title)}</span><span class="pick-k">${esc(ex.kind)}</span></button>`).join('')}
    </div>`).join('');
  for (const b of nav.querySelectorAll('.pick')) {
    b.addEventListener('click', () => {
      const ex = list[+b.dataset.i];
      if (location.hash.slice(1) !== hashName(ex)) {
        try { location.hash = hashName(ex); } catch { /* the frame may refuse; the example still opens */ }
      }
      openExample(ex);
    });
  }
}
function openExample(ex) {
  if (!ex || ex === current) return;
  for (const o of document.querySelectorAll('.pick')) o.setAttribute('aria-pressed', String(list[+o.dataset.i] === ex));
  showExample(ex);
}
const fromHash = () => list.find((ex) => hashName(ex) === location.hash.slice(1));
addEventListener('hashchange', () => openExample(fromHash()));

// ------------------------------------------------------------------ size and drawing
function resize() {
  let aspect = 4 / 3;
  for (const p of panels) {
    const r = p.canvas.getBoundingClientRect();
    if (r.width < 2 || r.height < 2) continue;
    p.renderer.setSize(r.width, r.height, false);
    aspect = r.width / r.height;
  }
  camera.aspect = aspect;
  camera.updateProjectionMatrix();
  markDirty(200);
}
new ResizeObserver(resize).observe(bench);

let visible = true;
new IntersectionObserver((es) => { visible = es.some((e) => e.isIntersecting); if (visible) markDirty(300); }).observe(bench);
function frame(now) {
  requestAnimationFrame(frame);
  if (!visible || (!controls.autoRotate && now > dirtyUntil)) return;
  if (!lookMode) controls.update();
  camera.updateMatrixWorld();
  for (const p of panels) {
    for (const x of p.load.parts) x.update?.(camera, p.renderer);
    p.renderer.render(p.load.scene, camera);
  }
}
requestAnimationFrame(frame);

// ------------------------------------------------------------------ start
try {
  list = await (await fetch(`${DATA}examples.json`)).json();
  renderPicker();
  resize();
  openExample(fromHash() || list[0]);
} catch (e) {
  for (const p of panels) { p.state.hidden = false; p.state.textContent = `예시 목록을 읽지 못했습니다: ${e?.message || e}`; }
}
