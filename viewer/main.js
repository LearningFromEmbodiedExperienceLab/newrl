import * as THREE from "three";
import { Line2NodeMaterial, WebGPURenderer } from "three/webgpu";
import { uniform } from "three/tsl";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { LineGeometry } from "three/addons/lines/LineGeometry.js";
import { LineSegmentsGeometry } from "three/addons/lines/LineSegmentsGeometry.js";
import { Line2 } from "three/addons/lines/webgpu/Line2.js";
import { LineSegments2 } from "three/addons/lines/webgpu/LineSegments2.js";
import { GaussianSplatRenderer, SplatMesh } from "gaussian-splat-lite";
import { Axis3d, Camera, createIcons, Layers3 } from "lucide";
import { buildGhost, buildMeshBatches, buildTerrainWireframes, instanceUpdater } from "./batches.js";
import { setupOffice } from "./office.js";
import { setupCameraPreview } from "./camera-preview.js";
import { setupRecording } from "./recording.js";
import { setupTimeline } from "./timeline.js";

const status = document.querySelector("#status");
const targetSelect = document.querySelector("#target");
const follow = document.querySelector("#follow");
const entities = document.querySelector("#entities");
const freeCameraKeys = document.querySelector("#free-camera-keys");
const updateCameraHint = () => { freeCameraKeys.hidden = follow.checked; };
follow.addEventListener("change", updateCameraHint);
updateCameraHint();

function visibilityControl(name, checked, container = entities) {
  const row = document.createElement("label");
  const input = document.createElement("input");
  input.type = "checkbox";
  input.checked = checked;
  const message = document.createElement("span");
  message.className = "asset-status";
  message.setAttribute("role", "status");
  row.append(input, ` ${name}`, message);
  container.append(row);
  return {input, message};
}

async function latest(url, onHeaders) {
  const response = await fetch(url, {cache: "no-store"});
  if (!response.ok) throw new Error(`HTTP ${response.status} for ${url}`);
  onHeaders?.(response.headers);
  if (response.status === 204) return null;
  try {
    return await response.json();
  } catch (cause) {
    throw new Error(`Invalid JSON from ${url}: ${cause.message}`, {cause});
  }
}
const delay = ms => new Promise(resolve => setTimeout(resolve, ms));

async function loadTexture({url, width, height}) {
  const response = await fetch(url);
  if (!response.ok) throw new Error(`HTTP ${response.status} for ${url}`);
  const pixels = new Uint8Array(await response.arrayBuffer());
  if (pixels.length !== width * height * 4) throw new Error(`Incomplete texture from ${url}`);
  const map = new THREE.DataTexture(pixels, width, height);
  map.colorSpace = THREE.SRGBColorSpace;
  map.wrapS = map.wrapT = THREE.RepeatWrapping;
  map.magFilter = THREE.LinearFilter;
  map.minFilter = THREE.LinearMipmapLinearFilter;
  map.generateMipmaps = true;
  map.needsUpdate = true;
  return map;
}

function cameraFrustum({fovY, aspect, mount}, material) {
  // Both sensor types provide an OpenGL mount with -Z forward and +Y up.
  const depth = 0.55;
  const height = depth * Math.tan(fovY / 2);
  const width = height * aspect;
  const corners = [
    [-width, -height, -depth], [width, -height, -depth],
    [width, height, -depth], [-width, height, -depth],
  ];
  const vertices = corners.flatMap((corner, i) => [
    0, 0, 0, ...corner, ...corner, ...corners[(i + 1) % 4],
  ]);
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute("position", new THREE.Float32BufferAttribute(vertices, 3));
  const wireframe = new THREE.LineSegments(geometry, material);
  wireframe.position.fromArray(mount);
  wireframe.quaternion.fromArray(mount, 3);
  const image = new THREE.Mesh(
    new THREE.PlaneGeometry(2 * width, 2 * height),
    new THREE.MeshBasicMaterial({side: THREE.DoubleSide, toneMapped: false})
  );
  image.position.z = -depth;
  image.visible = false;
  wireframe.add(image);
  const body = new THREE.Group();
  body.add(wireframe);
  body.visible = false;
  return {body, image};
}

const MARKER_SECTIONS = ["Sensors", "Task", "Estimators", "Scene"];

function markerSections(panel) {
  const root = panel.querySelector("div");
  const sections = new Map();
  const controls = new Map();
  function bucket(section) {
    if (!section) return root;
    if (!sections.has(section)) {
      const block = document.createElement("div");
      block.className = "marker-section";
      const title = document.createElement("label");
      title.className = "marker-section-title";
      const master = document.createElement("input");
      master.type = "checkbox";
      master.checked = true;
      title.append(master, ` ${section}`);
      const body = document.createElement("div");
      const inputs = [];
      master.addEventListener("change", () => {
        for (const input of inputs) {
          input.checked = master.checked;
          input.dispatchEvent(new Event("change"));
        }
      });
      block.append(title, body);
      sections.set(section, {block, body, master, inputs});
    }
    return sections.get(section).body;
  }
  function control(section, group, visible) {
    const container = bucket(section);
    const key = `${section ?? ""}\0${group}`;
    if (!controls.has(key)) {
      const input = visibilityControl(group, visible, container).input;
      controls.set(key, input);
      const entry = section ? sections.get(section) : null;
      if (entry) {
        entry.inputs.push(input);
        input.addEventListener("change", () => {
          const on = entry.inputs.filter(item => item.checked).length;
          entry.master.checked = on === entry.inputs.length;
          entry.master.indeterminate = on > 0 && on < entry.inputs.length;
        });
      }
    }
    return controls.get(key);
  }
  function finish() {
    const names = [
      ...MARKER_SECTIONS.filter(name => sections.has(name)),
      ...[...sections.keys()].filter(name => !MARKER_SECTIONS.includes(name)),
    ];
    for (const name of names) {
      const entry = sections.get(name);
      const on = entry.inputs.filter(input => input.checked).length;
      entry.master.checked = on === entry.inputs.length;
      entry.master.indeterminate = on > 0 && on < entry.inputs.length;
      root.append(entry.block);
    }
    panel.hidden = !root.childElementCount;
  }
  return {control, finish};
}

// Bernstein weights of a degree at segments + 1 evenly spaced parameters, cached per pair.
const bernsteinTables = new Map();
function bernsteinTable(degree, segments) {
  const key = `${degree}/${segments}`;
  let table = bernsteinTables.get(key);
  if (!table) {
    table = new Float32Array((segments + 1) * (degree + 1));
    for (let k = 0; k <= segments; k++) {
      const t = k / segments;
      let binomial = 1;
      for (let i = 0; i <= degree; i++) {
        table[k * (degree + 1) + i] = binomial * t ** i * (1 - t) ** (degree - i);
        binomial = binomial * (degree - i) / (i + 1);
      }
    }
    bernsteinTables.set(key, table);
  }
  return table;
}

// Rewrite a Bézier marker's segments from packed control points; grow its buffer only when needed.
function drawCurves(marker, degree, controls) {
  const {spec} = marker;
  const width = 3 * (degree + 1);
  const count = controls.length / width;
  const capacity = count * spec.segments;
  if (!marker.curves || marker.curves.geometry.attributes.instanceStart.count < capacity) {
    marker.curves?.removeFromParent();
    marker.curves?.geometry.dispose();
    marker.curves?.material.dispose();
    const geometry = new LineSegmentsGeometry();
    geometry.setPositions(new Float32Array(6 * Math.max(capacity, 2 * spec.segments)));
    marker.curves = new LineSegments2(geometry, new Line2NodeMaterial({
      color: spec.color, linewidth: spec.size, worldUnits: true,
    }));
    marker.curves.frustumCulled = false;
    marker.geometry.add(marker.curves);
  }
  const weights = bernsteinTable(degree, spec.segments);
  const segments = marker.curves.geometry.attributes.instanceStart.data;
  const out = segments.array;
  const point = [0, 0, 0];
  let offset = 0;
  for (let c = 0; c < count; c++) {
    const base = c * width;
    for (let k = 0; k <= spec.segments; k++) {
      point[0] = point[1] = point[2] = 0;
      for (let i = 0; i <= degree; i++) {
        const w = weights[k * (degree + 1) + i];
        point[0] += w * controls[base + 3 * i];
        point[1] += w * controls[base + 3 * i + 1];
        point[2] += w * controls[base + 3 * i + 2];
      }
      // Each interior point ends one segment and starts the next.
      if (k > 0) { out.set(point, offset + 3); offset += 6; }
      if (k < spec.segments) out.set(point, offset);
    }
  }
  segments.needsUpdate = true;
  marker.curves.geometry.instanceCount = capacity;
}

function signedMeter(spec, input, arrow) {
  const row = document.createElement("div");
  row.className = "signed-meter";
  const track = document.createElement("div");
  const bar = document.createElement("div");
  const reading = document.createElement("span");
  track.append(bar);
  row.append(spec.name.split("/").at(-1), track, reading);
  input.parentElement.parentElement.append(row);
  row.hidden = !input.checked;
  input.addEventListener("change", () => { row.hidden = !input.checked; });

  // Keep site arrows legible through opaque geometry, even at low loads.
  const material = new THREE.MeshBasicMaterial({
    depthTest: false, depthWrite: false, transparent: true, toneMapped: false,
  });
  const shaft = new THREE.Mesh(new THREE.CylinderGeometry(1, 1, 1, 8), material);
  arrow.line.visible = false;
  arrow.cone.material = material;
  shaft.renderOrder = arrow.cone.renderOrder = 5;
  arrow.add(shaft);
  return value => {
    const ratio = THREE.MathUtils.clamp(value / spec.signed_limit, -1, 1);
    const color = value < 0 ? 0xff893e : spec.color;
    row.style.color = value === 0 ? "#aab5c0" : "#" + color.toString(16).padStart(6, "0");
    bar.style.transform = "scaleX(" + ratio + ")";
    const label = (value > 0 ? "+" : "") + value.toFixed(2);
    if (reading.textContent !== label) reading.textContent = label;
    const length = spec.size * (0.15 + 0.85 * Math.sqrt(Math.abs(ratio)));
    const head = Math.min(length * 0.45, spec.size * 0.14);
    const radius = spec.size * (row.matches(":hover") ? 0.032 : 0.016);
    material.color.setHex(color);
    arrow.setLength(length, head, radius * 6);
    shaft.scale.set(radius, length - head, radius);
    shaft.position.y = (length - head) / 2;
  };
}

function addMarkers(scene, specifications, sections) {
  const panel = document.querySelector("#markers");
  return specifications.map(spec => {
    const group = spec.group ?? {
      frame: "Frames", arrow: "Arrows", point: "Points", points: "Points", trajectory: "Trajectories",
      bezier: "Curves",
    }[spec.kind];
    const input = sections.control(spec.section, group, spec.visible);
    let geometry;
    let arrow;
    let line = null;
    if (spec.kind === "trajectory") {
      // Allocate every segment once; frames only rewrite the used prefix.
      const lineGeometry = new LineGeometry();
      lineGeometry.setPositions(new Float32Array(3 * spec.length));
      line = new Line2(lineGeometry, new Line2NodeMaterial({
        color: spec.color, linewidth: spec.size, worldUnits: true,
      }));
      line.frustumCulled = false;
      geometry = new THREE.Group();
      geometry.add(line);
    } else if (spec.kind === "frame") {
      geometry = new THREE.AxesHelper(spec.size);
      geometry.material.depthTest = false;
      geometry.renderOrder = 2;
    } else if (spec.kind === "arrow") {
      arrow = new THREE.ArrowHelper(
        new THREE.Vector3(1, 0, 0), new THREE.Vector3(), spec.size, spec.color
      );
      geometry = new THREE.Group();
      geometry.add(arrow);
    } else if (spec.kind === "points" || spec.kind === "bezier") {
      geometry = new THREE.Group();
    } else {
      geometry = new THREE.Mesh(
        new THREE.SphereGeometry(spec.size, 12, 8),
        new THREE.MeshBasicMaterial({color: spec.color})
      );
    }
    const root = new THREE.Group();
    root.add(geometry);
    root.position.fromArray(spec.offset);
    geometry.position.fromArray(spec.pose);
    geometry.quaternion.fromArray(spec.pose, 3);
    root.visible = input.checked && spec.body === null;
    scene.add(root);
    const meter = spec.signed_limit != null ? signedMeter(spec, input, arrow) : null;
    return {spec, root, geometry, input, arrow, meter, points: null, line, trajectory: null, curves: null, drawn: null};
  });
}

function freeCameraMovement(camera, orbit, canvas) {
  const keys = new Set();
  const movementKeys = new Set(["KeyW", "KeyA", "KeyS", "KeyD", "KeyQ", "KeyE"]);
  const modifierKeys = new Set(["ControlLeft", "ControlRight", "ShiftLeft", "ShiftRight"]);
  const forward = new THREE.Vector3();
  const right = new THREE.Vector3();
  const movement = new THREE.Vector3();
  canvas.tabIndex = 0;
  canvas.addEventListener("pointerdown", () => canvas.focus({preventScroll: true}));

  addEventListener("keydown", event => {
    if (follow.checked || event.metaKey || event.altKey ||
        event.target.closest?.("select, textarea, input:not([type=checkbox]), [contenteditable]")) return;
    if (modifierKeys.has(event.code)) {
      keys.add(event.code);
    } else if (movementKeys.has(event.code) || (event.code === "KeyX" && event.target === canvas)) {
      event.preventDefault();
      keys.add(event.code);
    }
  });
  addEventListener("keyup", event => keys.delete(event.code));
  addEventListener("blur", () => keys.clear());
  document.addEventListener("visibilitychange", () => keys.clear());
  follow.addEventListener("change", () => keys.clear());

  return dt => {
    if (follow.checked) return;
    const ahead = Number(keys.has("KeyW")) - Number(keys.has("KeyS"));
    const sideways = Number(keys.has("KeyD")) - Number(keys.has("KeyA"));
    const vertical = Number(keys.has("KeyE")) - Number(keys.has("KeyQ"));
    if (!ahead && !sideways && !vertical) return;

    forward.subVectors(orbit.target, camera.position);
    forward.z = 0;
    forward.normalize();
    right.crossVectors(forward, camera.up);
    movement.copy(forward).multiplyScalar(ahead).addScaledVector(right, sideways);
    movement.z = vertical;
    const fine = keys.has("ControlLeft") || keys.has("ControlRight") || keys.has("KeyX");
    const fast = keys.has("ShiftLeft") || keys.has("ShiftRight");
    const speed = fine ? 0.75 : fast ? 12 : 3;
    movement.normalize().multiplyScalar(speed * dt);
    camera.position.add(movement);
    orbit.target.add(movement);
  };
}

async function main() {
  createIcons({icons: {Axis3d, Camera, Layers3}});
  let receivedBytes = performance.getEntriesByType("navigation")[0]?.transferSize ?? 0;
  const networkObserver = new PerformanceObserver(list => {
    for (const entry of list.getEntries()) {
      if (new URL(entry.name).origin === location.origin) receivedBytes += entry.transferSize;
    }
  });
  networkObserver.observe({type: "resource", buffered: true});
  const forceWebGL = new URLSearchParams(location.search).get("renderer") === "webgl";
  const renderer = new WebGPURenderer({antialias: false, forceWebGL});
  await renderer.init();
  renderer.shadowMap.enabled = true;
  document.querySelector("#backend").textContent = renderer.backend.isWebGPUBackend ? "WebGPU" : "WebGL2";
  const viewport = document.querySelector("#viewport");
  viewport.prepend(renderer.domElement);
  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0x1c2127);
  const camera = new THREE.PerspectiveCamera(55, 1, 0.04, 1000);
  camera.coordinateSystem = renderer.coordinateSystem;
  camera.up.set(0, 0, 1);
  camera.position.set(3, -4, 2.3);
  const orbit = new OrbitControls(camera, renderer.domElement);
  const moveFreeCamera = freeCameraMovement(camera, orbit, renderer.domElement);
  orbit.target.set(0, 0, 0.45);
  orbit.enableDamping = true;
  // Keep the combined diffuse lighting below the output clipping point.
  // Bright authored tints (such as the AS2W's pale blue) otherwise wash out.
  scene.add(new THREE.HemisphereLight(0xffffff, 0x777f89, 1.2));
  const keyIntensity = 1.7;
  const light = new THREE.DirectionalLight(0xffffff, keyIntensity);
  const lightOffset = new THREE.Vector3(5, -7, 12);
  light.position.copy(lightOffset);
  light.castShadow = true;
  light.shadow.mapSize.set(1024, 1024);
  Object.assign(light.shadow.camera, {
    left: -9, right: 9, top: 9, bottom: -9, near: 0.1, far: 36,
  });
  light.shadow.camera.updateProjectionMatrix();
  light.shadow.bias = -0.0003;
  light.shadow.normalBias = 0.015;
  const fill = new THREE.DirectionalLight(0xffffff, keyIntensity);
  fill.position.copy(lightOffset);
  fill.visible = false;
  scene.add(light, light.target, fill);
  const splats = new GaussianSplatRenderer({renderer});
  scene.add(splats);
  let recordingActive = () => false;
  const resize = () => {
    if (recordingActive()) return;
    renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
    const width = Math.max(1, viewport.clientWidth);
    const height = Math.max(1, viewport.clientHeight);
    renderer.setSize(width, height);
    camera.aspect = width / height;
    camera.updateProjectionMatrix();
  };
  addEventListener("resize", resize);
  new ResizeObserver(resize).observe(viewport);
  resize();

  let manifest;
  status.textContent = "Loading scene…";
  while (!(manifest = await latest("/scene.json"))) await delay(150);
  const sceneTiming = performance.getEntriesByName(new URL("/scene.json", location.href).href).at(-1);
  if (sceneTiming) {
    document.querySelector("#scene-transfer").textContent =
      `${(sceneTiming.encodedBodySize / 1048576).toFixed(2)} MiB / ${(sceneTiming.duration / 1000).toFixed(2)} s`;
  }
  if (manifest.protocol !== 12) {
    throw new Error("Viewer protocol mismatch. Rebuild the viewer on the simulation host and reload.");
  }
  recordingActive = setupRecording(renderer.domElement, resize);
  const geometries = new Map();
  const textures = new Map();
  await Promise.all(Object.entries(manifest.meshes).map(async ([name, mesh]) => {
    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute("position", new THREE.BufferAttribute(new Float32Array(Uint8Array.fromBase64(mesh.points).buffer), 3));
    geometry.setIndex(new THREE.BufferAttribute(new Uint32Array(Uint8Array.fromBase64(mesh.indices).buffer), 1));
    if (mesh.normals) geometry.setAttribute("normal", new THREE.BufferAttribute(new Float32Array(Uint8Array.fromBase64(mesh.normals).buffer), 3));
    else geometry.computeVertexNormals();
    if (mesh.texture) {
      const {url, hasAlpha} = mesh.texture;
      geometry.setAttribute("uv", new THREE.BufferAttribute(new Float32Array(Uint8Array.fromBase64(mesh.uvs).buffer), 2));
      if (!textures.has(url)) textures.set(url, loadTexture(mesh.texture));
      const map = await textures.get(url);
      geometry.userData.baseColor = {map, hasAlpha};
    }
    geometries.set(name, geometry);
  }));
  const layers = new Map();
  for (const batch of Object.values(manifest.instances)) {
    for (const name of batch.layers.flat()) layers.set(name, null);
  }
  for (const name of [...layers.keys()].sort()) {
    layers.set(name, visibilityControl(name, !name.endsWith(" collision") && !(manifest.office && name === "Scan mesh")).input);
  }
  const shadows = visibilityControl("Shadows", true);
  const gridInput = visibilityControl("1 m grid", true).input;
  const gridEnabled = uniform(Number(gridInput.checked));
  gridInput.addEventListener("change", () => { gridEnabled.value = Number(gridInput.checked); });
  const hasTerrainMesh = Object.values(manifest.instances).some(batch =>
    batch.meshGeometry && batch.layers.some(categories =>
      categories.includes("Ground") || categories.includes("Scan mesh")));
  const tessellation = hasTerrainMesh ? visibilityControl("Terrain triangles", false).input : null;
  let terrainWireframes;
  const batches = buildMeshBatches(scene, manifest.instances, geometries, layers, gridEnabled, !!manifest.office);
  const office = manifest.office && setupOffice(scene, manifest.office, layers.get("Ground"), gridEnabled);
  const offsets = [];
  for (const target of manifest.targets) {
    offsets[target.world] ??= new THREE.Vector3().fromArray(target.offset);
  }
  const markerPanel = document.querySelector("#markers");
  const sections = markerSections(markerPanel);
  const ghosts = manifest.ghosts.map(spec => {
    const input = spec.section
      ? sections.control(spec.section, spec.name, true)
      : visibilityControl(spec.name, true).input;
    return {...buildGhost(scene, spec, geometries, offsets), input};
  });
  manifest.targets.forEach(({world, name}, index) => {
    targetSelect.add(new Option(`World ${world} · ${name}`, index));
  });
  const frustumMaterial = new THREE.LineBasicMaterial({color: 0x40c0ff});
  const frustums = manifest.cameras.map(spec => {
    const {input} = visibilityControl(`Camera frustum · ${spec.name}`, false);
    const {body, image} = cameraFrustum(spec, frustumMaterial);
    scene.add(body);
    return {input, body, image};
  });
  const markers = addMarkers(scene, manifest.markers, sections);
  sections.finish();
  const cloudOffset = new THREE.Vector3();
  function placeCloud(cloud, spec) {
    cloudOffset.fromArray(manifest.targets[Number(targetSelect.value)]?.offset ?? [0, 0, 0]);
    cloud.position.fromArray(spec.transform).add(cloudOffset);
    cloud.quaternion.fromArray(spec.transform, 3);
  }
  const clouds = new Map();
  for (const spec of manifest.clouds) {
    const {input, message} = visibilityControl(`Gaussians · ${spec.name}`, false);
    let pending;
    input.addEventListener("change", async () => {
      if (!input.checked) {
        clouds.get(spec)?.removeFromParent();
        message.textContent = "";
        return;
      }
      if (!clouds.has(spec)) {
        message.textContent = " · Loading…";
        try {
          pending ??= (async () => {
            const cloud = new SplatMesh({url: spec.url});
            try {
              await cloud.initialized;
              clouds.set(spec, cloud);
            } catch (error) {
              cloud.dispose();
              throw error;
            }
          })();
          await pending;
        } catch (error) {
          if (input.checked) {
            input.checked = false;
            message.textContent = ` · ${error.message}`;
          }
          return;
        } finally {
          pending = undefined;
        }
      }
      if (input.checked) {
        const cloud = clouds.get(spec);
        placeCloud(cloud, spec);
        scene.add(cloud);
        message.textContent = "";
      }
    });
  }
  targetSelect.addEventListener("change", () => {
    for (const [spec, cloud] of clouds) placeCloud(cloud, spec);
  });

  const frames = [];
  let liveFrame;
  let lastRender = performance.now();
  let statsAt = lastRender;
  let renderCount = 0;
  let cpuMs = 0;
  let drawCount = 0;
  let simulationTime;
  let previousSimulationTime;
  let previousReceivedBytes = receivedBytes;
  let receivedFrames = 0;
  let requestTimeSum = 0;
  let requestCount = 0;
  const stats = Object.fromEntries(
    ["fps", "cpu", "draws", "sim-speed", "gpu-util", "gpu-memory", "network-total", "network-rate", "frame-latency", "frame-rate", "first-frame"]
      .map(id => [id, document.getElementById(id)])
  );
  async function pollGpu() {
    let gpu;
    try {
      gpu = await latest("/gpu.json");
    } catch {
      // The viewer may have closed while the browser tab stays open.
    }
    stats["gpu-util"].textContent = gpu?.utilization == null ? "Unavailable" : `${gpu.utilization}%`;
    stats["gpu-memory"].textContent = gpu?.usedMiB == null || gpu?.totalMiB == null
      ? "Unavailable" : `${gpu.usedMiB} / ${gpu.totalMiB} MiB`;
    setTimeout(pollGpu, 1000);
  }
  const position = new THREE.Vector3();
  const arrowVector = new THREE.Vector3();
  const rotation = new THREE.Quaternion();
  const worldOffset = new THREE.Vector3();
  function interpolatePose(object, from, to, alpha, offset = 0) {
    object.position.fromArray(from, offset);
    position.fromArray(to, offset);
    const t = object.position.distanceToSquared(position) > 1 ? 1 : alpha;
    object.position.lerp(position, t);
    object.quaternion.fromArray(from, offset + 3);
    rotation.fromArray(to, offset + 3);
    object.quaternion.slerp(rotation, t);
  }
  const updateInstances = instanceUpdater(interpolatePose);
  const followTarget = new THREE.Vector3();
  const delta = new THREE.Vector3();
  const pauseButton = document.querySelector("#pause");
  let paused = false;
  let pauseRequest = 0;
  function updatePauseButton(value) {
    paused = value;
    pauseButton.textContent = paused ? "Resume simulation" : "Pause simulation";
  }
  async function setPaused(value) {
    pauseRequest++;
    pauseButton.disabled = true;
    try {
      const action = value ? "pause" : "resume";
      const response = await fetch(`/playback/${action}`, {method: "POST"});
      if (!response.ok) throw new Error(`HTTP ${response.status}`);
      updatePauseButton((await response.json()).paused);
    } finally {
      pauseButton.disabled = false;
    }
  }
  function showFrame(frame, jump = false) {
    for (const poses of [frame.poses, frame.ghostPoses]) {
      for (const name in poses) {
        if (typeof poses[name] === "string") {
          poses[name] = new Float32Array(Uint8Array.fromBase64(poses[name]).buffer);
        }
      }
    }
    if (jump || (frames.length && frames.at(-1).frame.epoch !== frame.epoch)) frames.length = 0;
    frames.push({time: performance.now(), frame});
    if (frames.length > 16) frames.shift();
  }
  const resetSelectedButton = document.querySelector("#reset-selected");
  const resetAllButton = document.querySelector("#reset-all");
  function setResetEnabled(live) {
    resetSelectedButton.disabled = !live;
    resetAllButton.disabled = !live;
    const title = live ? "" : "Reset is only available in live playback";
    resetSelectedButton.title = title;
    resetAllButton.title = title;
  }
  const speed = document.querySelector("#playback-speed");
  let speedRequest = 0;
  speed.disabled = false;
  speed.addEventListener("change", async () => {
    speed.disabled = true;
    speedRequest++;
    try {
      const response = await fetch("/playback/speed", {
        method: "POST",
        headers: {"Content-Type": "application/json"},
        body: JSON.stringify({speed: Number(speed.value)}),
      });
      if (!response.ok) throw new Error(`HTTP ${response.status}`);
    } catch (error) {
      status.textContent = `Could not change playback speed. ${error.message}`;
    } finally {
      speed.disabled = false;
    }
  });
  const timeline = manifest.timeline ? setupTimeline({
    getSpeed: () => Number(speed.value),
    setPaused,
    showFrame,
    showLive: () => {
      if (liveFrame) showFrame(liveFrame, true);
    },
    onViewModeChange: setResetEnabled,
  }) : null;
  const previewTexture = setupCameraPreview(
    manifest.cameras,
    () => manifest.targets[Number(targetSelect.value)]?.world,
    () => timeline?.isHistorical()
  );
  function togglePause() {
    if (!pauseButton.disabled) {
      if (timeline?.isHistorical()) timeline.returnToLive();
      setPaused(!paused).catch(error => {
        status.textContent = `Could not change simulation pause. ${error.message}`;
      });
    }
  }
  pauseButton.disabled = false;
  pauseButton.addEventListener("click", togglePause);
  async function requestReset(scope) {
    if (timeline?.isHistorical()) {
      throw new Error("Reset is only available in live playback");
    }
    const world = manifest.targets[Number(targetSelect.value)]?.world;
    if (scope === "selected" && world === undefined) {
      throw new Error("Select a world to reset");
    }
    const response = await fetch("/playback/reset", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify(scope === "all" ? {scope: "all"} : {scope: "selected", world}),
    });
    if (!response.ok) {
      let detail = `HTTP ${response.status}`;
      try {
        detail = (await response.json()).error || detail;
      } catch {
      }
      throw new Error(detail);
    }
  }
  function bindReset(button, scope) {
    button.addEventListener("click", () => {
      if (button.disabled || timeline?.isHistorical()) return;
      requestReset(scope).catch(error => {
        status.textContent = `Could not reset. ${error.message}`;
      });
    });
  }
  setResetEnabled(!timeline?.isHistorical());
  bindReset(resetSelectedButton, "selected");
  bindReset(resetAllButton, "all");
  addEventListener("keydown", event => {
    if (event.code !== "Space" || event.ctrlKey || event.metaKey || event.altKey ||
        event.target.closest?.("button, input, select, textarea, summary, a, [contenteditable]")) return;
    event.preventDefault();
    if (!event.repeat) {
      if (timeline?.isHistorical()) timeline.toggleHistory();
      else togglePause();
    }
  });
  async function poll() {
    try {
      const request = pauseButton.disabled ? null : pauseRequest;
      const speedVersion = speed.disabled ? null : speedRequest;
      const requestStart = performance.now();
      const frame = await latest("/frame.json", headers => {
        if (speedVersion === speedRequest) {
          const value = String(Number(headers.get("X-Playback-Speed")));
          if (speed.value !== value) speed.value = value;
        }
        if (request === pauseRequest) {
          updatePauseButton(headers.get("X-Simulation-Paused") === "1");
        }
      });
      requestTimeSum += performance.now() - requestStart;
      requestCount++;
      if (frame && frame.id !== liveFrame?.id) {
        receivedFrames++;
        if (!liveFrame) stats["first-frame"].textContent = `${(performance.now() / 1000).toFixed(2)} s`;
        if (frame.epoch !== liveFrame?.epoch) previousSimulationTime = undefined;
        liveFrame = frame;
        simulationTime = frame.time;
        if (!timeline?.isHistorical()) showFrame(frame);
      }
    } catch {
      status.textContent = "Playback disconnected";
    }
    setTimeout(poll, 20);
  }
  status.textContent = "Live";
  poll();
  pollGpu();
  renderer.setAnimationLoop(() => {
    const now = performance.now();
    const dt = Math.min((now - lastRender) / 1000, 0.1);
    lastRender = now;
    let poseFrame;
    if (frames.length) {
      // Render behind the newest packet so regular jitter cannot skip poses.
      const renderTime = now - Math.max(60, 30 / Number(speed.value));
      while (frames.length > 1 && frames[1].time <= renderTime) frames.shift();
      const start = frames[0];
      const end = frames[1] ?? start;
      const from = start.frame;
      const to = end.frame;
      const alpha = start === end ? 1 :
        THREE.MathUtils.clamp((renderTime - start.time) / (end.time - start.time), 0, 1);
      poseFrame = {from, to, alpha};
      const target = Number(targetSelect.value);
      const selected = manifest.targets[target];
      if (selected) worldOffset.fromArray(selected.offset);
      for (let i = 0; i < frustums.length; i++) {
        const {input, body, image} = frustums[i];
        const texture = previewTexture(i);
        body.visible = selected !== undefined && (input.checked || texture !== null);
        image.visible = texture !== null;
        if (texture && texture !== image.material.map) {
          image.material.map = texture;
          image.material.needsUpdate = true;
        }
        if (!body.visible) continue;
        const world = selected.world;
        interpolatePose(body, from.cameraBodies[i][world], to.cameraBodies[i][world], alpha);
        body.position.add(worldOffset);
      }
      for (const marker of markers) {
        const {spec, root, geometry, input, arrow} = marker;
        root.visible = input.checked;
        if (!root.visible) continue;
        if (spec.kind === "trajectory") {
          const encoded = to.markerTrajectories?.[spec.name]?.[selected?.world];
          root.visible = Boolean(encoded);
          if (!root.visible) continue;
          root.position.fromArray(selected.offset);
          if (marker.trajectory !== encoded) {
            marker.trajectory = encoded;
            const points = new Float32Array(Uint8Array.fromBase64(encoded).buffer);
            const segments = marker.line.geometry.attributes.instanceStart.data;
            const count = points.length / 3 - 1;
            for (let i = 0; i < count; i++) segments.array.set(points.subarray(3 * i, 3 * i + 6), 6 * i);
            segments.needsUpdate = true;
            marker.line.geometry.instanceCount = Math.max(count, 0);
          }
          root.visible = marker.line.geometry.instanceCount > 0;
          continue;
        }
        if (spec.kind === "bezier") {
          const entry = to.markerCurves?.[spec.name];
          const encoded = entry?.worlds[selected?.world];
          root.visible = Boolean(encoded);
          if (!root.visible) continue;
          root.position.fromArray(selected.offset);
          if (marker.drawn !== encoded) {
            marker.drawn = encoded;
            drawCurves(marker, entry.degree, new Float32Array(Uint8Array.fromBase64(encoded).buffer));
          }
          root.visible = marker.curves.geometry.instanceCount > 0;
          continue;
        }
        if (spec.kind === "points") {
          const positions = to.markerPoints[spec.name]?.[selected?.world];
          root.visible = Boolean(positions?.length);
          if (!root.visible) continue;
          root.position.fromArray(selected.offset);
          if (!marker.points || marker.points.instanceMatrix.count < positions.length) {
            marker.points?.removeFromParent();
            marker.points?.dispose();
            marker.points?.geometry.dispose();
            marker.points?.material.dispose();
            marker.points = new THREE.InstancedMesh(
              new THREE.SphereGeometry(spec.size, 8, 6),
              new THREE.MeshBasicMaterial({color: spec.color}),
              positions.length
            );
            marker.points.frustumCulled = false;
            root.add(marker.points);
          }
          const matrix = new THREE.Matrix4();
          positions.forEach((point, i) => {
            matrix.makeTranslation(...point);
            marker.points.setMatrixAt(i, matrix);
          });
          marker.points.count = positions.length;
          marker.points.instanceMatrix.needsUpdate = true;
          continue;
        }
        if (marker.meter || Object.hasOwn(to.markerVectors, spec.name)) {
          const next = to.markerVectors[spec.name]?.[selected?.world];
          const previous = from.markerVectors[spec.name]?.[selected?.world] ?? next;
          if (!next) {
            marker.meter?.(0);
            root.visible = false;
            continue;
          }
          geometry.position.fromArray(previous);
          position.fromArray(next);
          const t = geometry.position.distanceToSquared(position) > 1 ? 1 : alpha;
          geometry.position.lerp(position, t);
          root.position.fromArray(selected.offset);
          arrowVector.fromArray(previous, 3).lerp(position.fromArray(next, 3), t);
          let value;
          if (marker.meter) {
            value = THREE.MathUtils.lerp(previous[6], next[6], t);
            if (Math.abs(value) < 0.005) value = 0;
            marker.meter(value);
            if (value < 0) arrowVector.negate();
          }
          const magnitude = arrowVector.length();
          root.visible = magnitude > 1e-5 && value !== 0;
          if (root.visible) {
            arrow.setDirection(arrowVector.multiplyScalar(1 / magnitude));
            if (!marker.meter) arrow.setLength(spec.size * magnitude);
          }
          continue;
        }
        if (spec.body !== null) {
          interpolatePose(root, from.markerBodies[spec.body], to.markerBodies[spec.body], alpha);
          root.position.add(worldOffset.fromArray(spec.offset));
        }
        const previous = Object.hasOwn(from.markerPoses, spec.name) ? from.markerPoses[spec.name] : spec.pose;
        const next = Object.hasOwn(to.markerPoses, spec.name) ? to.markerPoses[spec.name] : spec.pose;
        interpolatePose(geometry, previous, next, alpha);
      }
      if (to.targets[target]) {
        followTarget.fromArray(from.targets[target]);
        position.fromArray(to.targets[target]);
        followTarget.lerp(position, followTarget.distanceToSquared(position) > 1 ? 1 : alpha);
        if (follow.checked) {
          delta.subVectors(followTarget, orbit.target).multiplyScalar(1 - Math.exp(-12 * dt));
          orbit.target.add(delta);
          camera.position.add(delta);
        }
      }
    }
    moveFreeCamera(dt);
    orbit.update(dt);
    office?.(camera.position, followTarget);
    const gaussianVisible = Array.from(clouds.values()).some(cloud => cloud.parent === scene);
    if (shadows.input.disabled !== gaussianVisible) {
      shadows.input.disabled = gaussianVisible;
      shadows.message.textContent = gaussianVisible ? " · Off with Gaussians" : "";
    }
    light.visible = shadows.input.checked && !gaussianVisible;
    fill.visible = !light.visible;
    if (light.visible) {
      light.target.position.copy(orbit.target);
      light.position.copy(light.target.position).add(lightOffset);
    }
    if (poseFrame) {
      const {from, to, alpha} = poseFrame;
      updateInstances(camera, batches, ghosts, from, to, alpha);
      const showTriangles = !!tessellation?.checked;
      if (showTriangles && !terrainWireframes) {
        terrainWireframes = buildTerrainWireframes(manifest.instances, geometries, to.poses);
        scene.add(terrainWireframes);
      }
      if (terrainWireframes) {
        let anyVisible = false;
        for (const child of terrainWireframes.children) {
          const layer = child.userData.terrainLayer;
          child.visible = showTriangles && (layers.get(layer)?.checked ?? false);
          anyVisible ||= child.visible;
        }
        terrainWireframes.visible = anyVisible;
        if (anyVisible) {
          // Keep edge depth slightly in front of the surface on slopes and vertical faces.
          camera.getWorldDirection(terrainWireframes.position).multiplyScalar(-0.002);
        }
      }
    }
    renderer.render(scene, camera);
    renderCount++;
    cpuMs += performance.now() - now;
    drawCount += renderer.info.render.drawCalls;
    const elapsed = now - statsAt;
    if (elapsed >= 1000) {
      stats["network-total"].textContent = `${(receivedBytes / 1048576).toFixed(2)} MiB`;
      stats["network-rate"].textContent = `${((receivedBytes - previousReceivedBytes) * 1000 / elapsed / 1024).toFixed(1)} KiB/s`;
      stats["frame-latency"].textContent = requestCount ? `${(requestTimeSum / requestCount).toFixed(1)} ms` : "—";
      stats["frame-rate"].textContent = (1000 * receivedFrames / elapsed).toFixed(1);
      previousReceivedBytes = receivedBytes;
      receivedFrames = requestCount = requestTimeSum = 0;
      stats.fps.textContent = (1000 * renderCount / elapsed).toFixed(1);
      stats.cpu.textContent = `${(cpuMs / renderCount).toFixed(1)} ms`;
      stats.draws.textContent = (drawCount / renderCount).toFixed(0);
      if (previousSimulationTime !== undefined) {
        stats["sim-speed"].textContent = `${(1000 * (simulationTime - previousSimulationTime) / elapsed).toFixed(2)}×`;
      }
      previousSimulationTime = simulationTime;
      renderCount = cpuMs = drawCount = 0;
      statsAt = now;
    }
  });
}

main().catch(error => {
  status.textContent = error.message;
  console.error(error);
});
