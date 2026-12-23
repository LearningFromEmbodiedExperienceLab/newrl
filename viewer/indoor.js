import * as THREE from "three";
import { MeshBasicNodeMaterial } from "three/webgpu";
import { positionLocal, uniform } from "three/tsl";

export function setupIndoor(scene, geometry, visibilityControl) {
  const surface = visibilityControl("Baked interior", true).input;
  const cutaway = visibilityControl("Cutaway", true).input;
  const graph = visibilityControl("Navigation graph", false).input;
  const {map} = geometry.userData.baseColor;
  // Each triangle samples its own chart. Mipmaps would mix unrelated charts.
  map.generateMipmaps = false;
  map.minFilter = THREE.LinearFilter;
  const height = uniform(1.1);
  const material = new MeshBasicNodeMaterial({map, side: THREE.DoubleSide, alphaTest: 0.5});
  material.opacityNode = positionLocal.z.lessThan(height).select(1, 0);
  const mesh = new THREE.Mesh(geometry, material);
  const lines = new THREE.BufferGeometry();
  lines.setAttribute("position", new THREE.BufferAttribute(geometry.userData.edges, 3));
  const paths = new THREE.LineSegments(lines, new THREE.LineBasicMaterial({
    color: 0x0ddbe5, transparent: true, opacity: 0.55, depthWrite: false,
  }));
  paths.position.z = 0.025;
  const group = new THREE.Group();
  group.add(mesh, paths);
  scene.add(group);
  return offset => {
    group.position.fromArray(offset);
    height.value = cutaway.checked ? 1.1 : 1e6;
    mesh.visible = surface.checked;
    paths.visible = graph.checked;
  };
}
