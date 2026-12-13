import * as THREE from "three";
import { mergeGeometries } from "three/addons/utils/BufferGeometryUtils.js";
import { MeshStandardNodeMaterial } from "three/webgpu";
import { groundGridColor } from "./batches.js";

const accents = {A: "#287caf", B: "#c86326"};

const finishes = {
  wide: {desktop: "#d9ae7c", seat: "#226475", screen: "#498ba2"},
  dual: {desktop: "#c8a486", seat: "#384e78", screen: "#6388ab"},
  laptop: {desktop: "#ede2ca", seat: "#aa5c39", screen: "#699b91"},
};
const hardware = {
  oak: "#d8ad79", fabric: "#467578", screen: "#467d96",
  frame: "#36414d", monitor: "#1f2530", metal: "#9ea8b3",
  cabinet: "#e5e3db", book: "#cf713a", keyboard: "#232b35", mouse: "#36414d",
};

// One draw per station. Keep its bounds separate for cutaway and floor selection.
function furnitureGeometry(parts, palette, cube) {
  const pieces = parts.map(({kind, low, high}) => {
    const box = new THREE.Box3(new THREE.Vector3(...low), new THREE.Vector3(...high));
    const geometry = cube.clone();
    geometry.scale(...box.getSize(new THREE.Vector3()).toArray());
    geometry.translate(...box.getCenter(new THREE.Vector3()).toArray());
    const tint = new THREE.Color(palette[kind] ?? hardware[kind]);
    const colors = new Float32Array(geometry.attributes.position.count * 3);
    for (let i = 0; i < colors.length; i += 3) tint.toArray(colors, i);
    geometry.setAttribute("color", new THREE.BufferAttribute(colors, 3));
    return geometry;
  });
  return mergeGeometries(pieces);
}

function floorSign(name, floor, point) {
  const canvas = document.createElement("canvas");
  canvas.width = 256;
  canvas.height = 96;
  const ctx = canvas.getContext("2d");
  ctx.fillStyle = accents[name];
  ctx.fillRect(0, 0, 256, 96);
  ctx.textAlign = "center";
  ctx.font = "bold 62px system-ui";
  ctx.fillStyle = "white";
  ctx.fillText(name + "   L" + (floor + 1), 128, 70);
  const map = new THREE.CanvasTexture(canvas);
  map.colorSpace = THREE.SRGBColorSpace;
  const sign = new THREE.Mesh(new THREE.PlaneGeometry(1, 0.375), new THREE.MeshBasicMaterial({map}));
  sign.position.fromArray(point);
  sign.position.x -= Math.sign(point[0]) * 0.55;
  sign.position.z += 0.005;
  sign.rotation.z = -Math.sign(point[0]) * Math.PI / 2;
  return sign;
}

export function setupOffice(scene, layout, ground, gridEnabled) {
  document.querySelector("#office").hidden = false;
  const view = document.querySelector("#office-view");
  const walls = document.querySelector("#office-walls");
  const opacity = document.querySelector("#office-opacity");
  const stairs = document.querySelector("#office-stairs");
  const fixtures = document.querySelector("#office-furniture");
  fixtures.parentElement.hidden = !layout.rooms.length;
  const plants = document.querySelector("#office-plants");
  plants.parentElement.hidden = !layout.plants.length;
  const desks = document.querySelector("#office-desks");
  const lower = document.querySelector("#office-lower");
  const cube = new THREE.BoxGeometry();
  const stepGeometry = cube.clone();
  const {normal} = stepGeometry.attributes;
  const colors = [];
  for (let i = 0; i < normal.count; i++) {
    const tint = normal.getZ(i) > 0 ? "#c4ccd1" : "#63717c";
    colors.push(...new THREE.Color(tint).toArray());
  }
  stepGeometry.setAttribute("color", new THREE.Float32BufferAttribute(colors, 3));
  const stepMaterial = new THREE.MeshStandardMaterial({vertexColors: true});
  const grid = groundGridColor(gridEnabled);
  const parts = layout.parts.map(({low, high, kind, well, floor}) => {
    const bounds = new THREE.Box3(new THREE.Vector3(...low), new THREE.Vector3(...high));
    const wall = ["wall", "guard", "parapet", "partition", "trim", "glass"].includes(kind);
    const stair = kind === "landing" || kind === "step";
    const tones = {balcony: "#c6aa87", parapet: "#657b85", partition: "#e2ded1", trim: "#546c71", glass: "#8bcee2"};
    const color = tones[kind] ?? (wall ? (well ? accents[well] : "#e9e4d9") : "#b0b8be");
    const opaque = stair ? stepMaterial : new MeshStandardNodeMaterial({color});
    if (kind === "glass") Object.assign(opaque, {transparent: true, opacity: 0.28, depthWrite: false});
    if (kind === "slab") opaque.colorNode = grid;
    const faded = new THREE.MeshStandardMaterial({color, transparent: true, depthWrite: false});
    const mesh = new THREE.Mesh(stair ? stepGeometry : cube, opaque);
    bounds.getCenter(mesh.position);
    bounds.getSize(mesh.scale);
    mesh.receiveShadow = true;
    scene.add(mesh);
    return {mesh, floor, wall, stair, bounds, opaque, faded};
  });
  const furniture = new THREE.MeshStandardMaterial({vertexColors: true});
  const ghost = new THREE.MeshStandardMaterial({vertexColors: true, transparent: true, depthWrite: false});
  function addFurniture(floor, geometry, toggle) {
    geometry.computeBoundingBox();
    const mesh = new THREE.Mesh(geometry, furniture);
    mesh.receiveShadow = true;
    scene.add(mesh);
    parts.push({
      mesh, floor, toggle, bounds: geometry.boundingBox,
      opaque: furniture, faded: ghost,
    });
  }
  for (const station of layout.workstations) {
    addFurniture(station.floor, furnitureGeometry(station.parts, finishes[station.variant], cube), desks);
  }
  for (const {bounds, vertices, triangles, colors} of layout.plants) {
    const geometry = new THREE.BufferGeometry();
    const positions = [], tints = [];
    triangles.forEach((triangle, index) => {
      const color = new THREE.Color(colors[index]);
      for (const vertex of triangle) {
        positions.push(...vertices[vertex]);
        tints.push(color.r, color.g, color.b);
      }
    });
    geometry.setAttribute("position", new THREE.Float32BufferAttribute(positions, 3));
    geometry.setAttribute("color", new THREE.Float32BufferAttribute(tints, 3));
    geometry.computeVertexNormals();
    addFurniture(bounds.floor, geometry, plants);
  }
  const signs = [];
  const roomColors = {Office: "#386678", Meeting: "#35538a", Lounge: "#997044", Kitchen: "#46755b"};
  for (const {floor, number, kind, low, high, doorway, furniture} of layout.rooms) {
    if (furniture.length) addFurniture(floor, furnitureGeometry(furniture, {}, cube), fixtures);
    const [x, y, z] = doorway;
    const side = Math.sign(y);
    const canvas = document.createElement("canvas");
    canvas.width = 512;
    canvas.height = 112;
    const ctx = canvas.getContext("2d");
    ctx.fillStyle = roomColors[kind];
    ctx.fillRect(0, 0, 512, 112);
    ctx.fillStyle = "white";
    ctx.font = "600 56px system-ui";
    ctx.textAlign = "center";
    ctx.fillText(number + "   " + kind, 256, 76);
    const map = new THREE.CanvasTexture(canvas);
    map.colorSpace = THREE.SRGBColorSpace;
    const sign = new THREE.Mesh(new THREE.PlaneGeometry(1.22, 0.27), new THREE.MeshBasicMaterial({map}));
    sign.rotation.x = Math.PI / 2;
    if (side < 0) sign.rotateY(Math.PI);
    sign.position.set(x, y - side * 0.065, z + Math.min(2.37, high[2] - z - 0.14));
    const carpet = new THREE.Mesh(new THREE.PlaneGeometry(high[0]-low[0], high[1]-low[1]),
      new THREE.MeshStandardMaterial({color: kind === "Kitchen" ? "#d8d0bc" : "#869ba1"}));
    carpet.receiveShadow = true;
    carpet.position.set((low[0]+high[0])/2, (low[1]+high[1])/2, z+0.002);
    scene.add(sign, carpet);
    signs.push({floor, sign, carpet});
  }
  for (const {name, entrance, exit} of layout.stairwells) {
    for (const [floor, point] of [entrance, exit].entries()) {
      const sign = floorSign(name, floor, point);
      scene.add(sign);
      signs.push({sign, floor});
    }
  }

  const ray = new THREE.Ray();
  const hit = new THREE.Vector3();
  let upstairs = false;
  return (camera, target) => {
    // Switch near the upper landing, with a dead band for gait oscillation.
    upstairs = target.z > layout.floors[1] - (upstairs ? 0.45 : 0.15);
    const full = view.value === "full";
    const floor = view.value === "auto" ? Number(upstairs) : Number(view.value);
    const visible = level => ground.checked && (full || level === floor || (level < floor && lower.checked));
    const cut = !full && walls.value === "cut";
    opacity.disabled = !cut;
    lower.disabled = full || floor === 0;
    ray.origin.copy(camera);
    ray.direction.subVectors(target, camera).normalize();
    const distance = camera.distanceToSquared(target);
    for (const {mesh, floor: level, wall, stair, toggle, bounds, opaque, faded} of parts) {
      mesh.visible = stair ? ground.checked && stairs.checked : visible(level);
      if (toggle && !toggle.checked) mesh.visible = false;
      if (wall && walls.value === "hide") mesh.visible = false;
      if (!mesh.visible) continue;
      const blocked = cut && ray.intersectBox(bounds, hit) && camera.distanceToSquared(hit) < distance;
      faded.opacity = opacity.valueAsNumber / 100;
      mesh.material = blocked ? faded : opaque;
      if (toggle) mesh.castShadow = !blocked && (full || level === floor);
      if (blocked && !faded.opacity) mesh.visible = false;
    }
    for (const {sign, floor: level, carpet} of signs) {
      sign.visible = visible(level) && (carpet ? walls.value !== "hide" : stairs.checked);
      if (carpet) carpet.visible = visible(level);
    }
  };
}
