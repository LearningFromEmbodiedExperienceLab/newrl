// Binary frames: "NRF2", a uint32 header length, a JSON header padded to four
// bytes, then little-endian chunks. The header maps each chunk key to its
// [offset, length] in the payload. A live frame carries only the chunks that
// changed since the server last sent them to this client, so the decoder
// merges them into the previous frame's chunks.
const MAGIC = 0x3246524e; // "NRF2"
const decoder = new TextDecoder();

function decodeChunk(key, bytes, numWorlds) {
  if (key.startsWith("scan/")) return bytes;
  const floats = (byteOffset, byteLength) =>
    new Float32Array(bytes.buffer, bytes.byteOffset + byteOffset, byteLength / 4);
  const ragged = (start, width) => {
    const counts = new Uint32Array(bytes.buffer, bytes.byteOffset + start, numWorlds);
    const values = floats(start + 4 * numWorlds, bytes.byteLength - start - 4 * numWorlds);
    const starts = new Uint32Array(numWorlds + 1);
    for (let world = 0; world < numWorlds; world++) starts[world + 1] = starts[world] + counts[world] * width;
    return {width, values, world: world => values.subarray(starts[world], starts[world + 1])};
  };
  if (key.startsWith("points/") || key.startsWith("trajectory/")) return ragged(0, 3);
  if (key.startsWith("curves/")) {
    const degree = new Uint32Array(bytes.buffer, bytes.byteOffset, 1)[0];
    return {degree, ...ragged(4, 3 * (degree + 1))};
  }
  if (key.startsWith("ghost/") && !bytes.byteLength) return null;
  return floats(0, bytes.byteLength);
}

export function decodeMessage(buffer, previousChunks, numWorlds) {
  const view = new DataView(buffer);
  if (buffer.byteLength < 8 || view.getUint32(0, true) !== MAGIC) {
    throw new Error("Invalid binary frame. Rebuild the viewer on the simulation host and reload.");
  }
  const headerLength = view.getUint32(4, true);
  const header = JSON.parse(decoder.decode(new Uint8Array(buffer, 8, headerLength)));
  if (header.id === undefined) return {header, chunks: previousChunks};
  const chunks = new Map(previousChunks);
  const base = 8 + headerLength;
  for (const [key, [offset, length]] of Object.entries(header.chunks)) {
    chunks.set(key, decodeChunk(key, new Uint8Array(buffer, base + offset, length), numWorlds));
  }
  return {header, chunks};
}

// Group chunks by kind. Unchanged chunks keep their identity across frames,
// which lets markers skip rebuilding geometry when their data did not change.
export function buildFrame(header, chunks) {
  const frame = {
    id: header.id, epoch: header.epoch, time: header.time,
    markerPoses: header.markerPoses, markerBodies: header.markerBodies,
    scans: {}, poses: {}, ghostPoses: {}, markerVectors: {}, markerPoints: {}, markerTrajectories: {}, markerCurves: {},
    cameraBodies: chunks.get("cameraBodies"), targets: chunks.get("targets"),
  };
  const groups = {
    scan: frame.scans, pose: frame.poses, ghost: frame.ghostPoses, vectors: frame.markerVectors,
    points: frame.markerPoints, trajectory: frame.markerTrajectories, curves: frame.markerCurves,
  };
  for (const [key, value] of chunks) {
    const split = key.indexOf("/");
    if (split > 0) groups[key.slice(0, split)][key.slice(split + 1)] = value;
  }
  return frame;
}

export async function fetchKeyframe(url, numWorlds, options) {
  const response = await fetch(url, options);
  if (!response.ok) return {response};
  const {header, chunks} = decodeMessage(await response.arrayBuffer(), new Map(), numWorlds);
  return {response, frame: buildFrame(header, chunks)};
}

// Keep one WebSocket open and reconnect after the viewer restarts or the
// tunnel drops. Each frame is acknowledged on arrival; the server stops sending
// while too many bytes are unacknowledged, so a slow link skips to newer frames
// instead of building a backlog.
export function connectStream({numWorlds, onFrame, onState, onStatus, onBytes, onReconnect}) {
  const url = new URL("/stream", location.href);
  url.protocol = url.protocol === "https:" ? "wss:" : "ws:";
  let socket;
  let chunks = new Map();
  let hidden = [];
  let opened = false;
  const send = message => {
    if (socket?.readyState === WebSocket.OPEN) socket.send(JSON.stringify(message));
  };
  const open = () => {
    socket = new WebSocket(url);
    socket.binaryType = "arraybuffer";
    chunks = new Map();
    socket.addEventListener("open", () => {
      if (opened) onReconnect();
      opened = true;
      send({hidden});
      onStatus("Live");
    });
    socket.addEventListener("message", event => {
      onBytes(event.data.byteLength);
      const message = decodeMessage(event.data, chunks, numWorlds);
      const {header} = message;
      onState(header);
      if (header.id === undefined) return;
      send({ack: header.id});
      chunks = message.chunks;
      onFrame(buildFrame(header, chunks));
    });
    socket.addEventListener("close", () => {
      onStatus("Playback disconnected · reconnecting…");
      setTimeout(open, 1000);
    });
  };
  open();
  return {
    // Hidden chunks are not sent. Showing one again makes the server resend it.
    setHidden(keys) {
      const next = [...keys].sort();
      if (next.length === hidden.length && next.every((key, i) => key === hidden[i])) return;
      hidden = next;
      for (const key of hidden) chunks.delete(key);
      send({hidden});
    },
  };
}
