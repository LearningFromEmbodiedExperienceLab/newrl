import { DataUtils } from "three";

// Match the row-major, yaw-aligned perspective grid in sensors/height_map.py.
export function scanDirections({rows, cols, spacing, forward, height}) {
  const directions = new Float32Array(rows * cols * 3);
  for (let row = 0; row < rows; row++) {
    const x = forward + ((rows - 1) / 2 - row) * spacing;
    for (let col = 0; col < cols; col++) {
      const y = ((cols - 1) / 2 - col) * spacing;
      const length = Math.hypot(x, y, height);
      directions.set([x / length, y / length, -height / length], (row * cols + col) * 3);
    }
  }
  return directions;
}

// Cache by chunk identity so a held scan, pause or interpolation costs no extra work.
const decoded = new WeakMap();
export function reconstructScan(bytes, directions) {
  if (decoded.has(bytes)) return decoded.get(bytes);
  const [x, y, z, yaw] = new Float32Array(bytes.buffer, bytes.byteOffset, 4);
  const ranges = new Uint16Array(bytes.buffer, bytes.byteOffset + 16, directions.length / 3);
  const c = Math.cos(yaw), s = Math.sin(yaw);
  const positions = new Float32Array(directions.length);
  let count = 0;
  for (let i = 0; i < ranges.length; i++) {
    const distance = DataUtils.fromHalfFloat(ranges[i]);
    if (distance < 0) continue;
    const dx = directions[i * 3], dy = directions[i * 3 + 1];
    positions[count++] = x + distance * (c * dx - s * dy);
    positions[count++] = y + distance * (s * dx + c * dy);
    positions[count++] = z + distance * directions[i * 3 + 2];
  }
  const points = positions.subarray(0, count);
  let lines;
  const scan = {
    points,
    get lines() {
      if (!lines) {
        lines = new Float32Array(2 * count);
        for (let i = 0; i < count; i += 3) {
          lines[2*i] = x;
          lines[2*i+1] = y;
          lines[2*i+2] = z;
          lines.set(points.subarray(i, i+3), 2*i+3);
        }
      }
      return lines;
    },
  };
  decoded.set(bytes, scan);
  return scan;
}
