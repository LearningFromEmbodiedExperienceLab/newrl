import io
import json
import struct
import unittest

import numpy as np
import warp as wp

from newrl.visualizations.browser import (
    FRAME_MAGIC, STREAM_BUDGET, STREAM_FRAMES, _Frame, _StreamClient, _shuffle, _transform_multiply,
    _websocket_receive, _websocket_send,
)


def _decode(message):
    """Mirror viewer/stream.js: return the header and each chunk's bytes."""
    assert message[:4] == FRAME_MAGIC
    (length,) = struct.unpack("<I", message[4:8])
    header = json.loads(message[8:8 + length])
    base = 8 + length
    assert base % 4 == 0
    return header, {
        key: message[base + offset:base + offset + size]
        for key, (offset, size) in header["chunks"].items()
    }


class TransformTests(unittest.TestCase):
    def test_host_pose_update_matches_warp(self):
        rng = np.random.default_rng(0)
        a = rng.normal(size=(16, 7)).astype(np.float32)
        b = rng.normal(size=(16, 7)).astype(np.float32)
        a[:, 3:] /= np.linalg.norm(a[:, 3:], axis=1, keepdims=True)
        b[:, 3:] /= np.linalg.norm(b[:, 3:], axis=1, keepdims=True)
        expected = np.array([
            np.array(wp.transform_multiply(wp.transform(*x), wp.transform(*y)))
            for x, y in zip(a, b, strict=True)
        ])
        np.testing.assert_allclose(_transform_multiply(a, b), expected, atol=1e-5)


class FrameTests(unittest.TestCase):
    def test_messages_are_aligned_and_carry_only_selected_chunks(self):
        frame = _Frame(3, {"id": 3, "time": 0.06}, {
            "pose/a": np.arange(7, dtype="<f4").tobytes(), "targets": b"\0" * 12,
        }, {"pose/a": 1, "targets": 3})
        header, chunks = _decode(frame.encode({"paused": False}, ["targets"]))
        self.assertEqual((header["id"], header["paused"]), (3, False))
        self.assertEqual(list(chunks), ["targets"])
        header, chunks = _decode(frame.keyframe())
        np.testing.assert_array_equal(np.frombuffer(chunks["pose/a"], "<f4"), np.arange(7))

    def test_client_budget_acknowledgements_and_reshown_chunks(self):
        client = _StreamClient(sent={"pose/a": 1, "pose/b": 1})
        frame = _Frame(2, {}, {}, {})
        self.assertTrue(client.deliverable(frame))
        client.frame_sent = 2
        client.inflight.extend([(1, STREAM_BUDGET), (2, 10)])
        client.inflight_bytes = STREAM_BUDGET + 10
        self.assertFalse(client.deliverable(_Frame(3, {}, {}, {})))
        client.acknowledge(1)
        self.assertEqual(client.inflight_bytes, 10)
        self.assertTrue(client.deliverable(_Frame(3, {}, {}, {})))
        client.inflight.extend((frame_id, 1) for frame_id in range(3, 3 + STREAM_FRAMES))
        self.assertFalse(client.deliverable(_Frame(20, {}, {}, {})))
        client.acknowledge(20)
        client.hide(frozenset({"pose/a"}))
        self.assertFalse(client.resend)
        client.hide(frozenset())
        # Shown again: forget what was sent so the current value goes out.
        self.assertTrue(client.resend)
        self.assertNotIn("pose/a", client.sent)
        self.assertIn("pose/b", client.sent)

    def test_shuffle_groups_bytes_by_significance(self):
        raw = np.array([0x04030201, 0x08070605], dtype="<u4").tobytes()
        self.assertEqual(_shuffle(raw), bytes([1, 5, 2, 6, 3, 7, 4, 8]))


class WebSocketTests(unittest.TestCase):
    def test_server_frames_and_masked_client_frames(self):
        for size in (5, 300, 70000):
            stream = io.BytesIO()
            _websocket_send(stream, b"x" * size)
            data = stream.getvalue()
            self.assertEqual(data[0], 0x82)
            self.assertTrue(data.endswith(b"x" * size))
        mask = bytes([1, 2, 3, 4])
        payload = b'{"ack":7}'
        masked = bytes(byte ^ mask[i % 4] for i, byte in enumerate(payload))
        message = _websocket_receive(io.BytesIO(bytes([0x81, 0x80 | len(payload)]) + mask + masked))
        self.assertEqual(message, (1, payload))
        self.assertIsNone(_websocket_receive(io.BytesIO(b"")))


class ServerTests(unittest.TestCase):
    def test_close_drops_kept_alive_connections(self):
        from http.client import HTTPConnection
        from http.server import BaseHTTPRequestHandler
        from threading import Thread

        from newrl.visualizations.browser import _ViewerServer

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def do_GET(self):
                self.send_response(200)
                self.send_header("Content-Length", "0")
                self.end_headers()

            def log_message(self, *args):
                pass

        server = _ViewerServer(("127.0.0.1", 0), Handler)
        Thread(target=server.serve_forever, daemon=True).start()
        client = HTTPConnection("127.0.0.1", server.server_port, timeout=5)
        self.addCleanup(client.close)
        client.request("GET", "/")
        client.getresponse().read()
        self.assertIsNotNone(client.sock)
        server.shutdown()
        server.server_close()
        self.assertEqual(client.sock.recv(1), b"")


class SelectionTests(unittest.TestCase):
    def make(self):
        from threading import Condition, Lock
        from types import SimpleNamespace

        from newrl.visualizations.browser import BrowserViewer

        # The selection methods touch only these fields, so a stub stands in for a viewer.
        stub = SimpleNamespace(_frame_condition=Condition(), _reset_lock=Lock(),
                               _selection=None, _pending_selection=None)
        return stub, BrowserViewer

    def test_request_is_taken_once_and_only_for_offered_options(self):
        stub, viewer = self.make()
        viewer.set_selection(stub, ["a.pt", "b.pt"], "a.pt")
        with self.assertRaises(ValueError):
            viewer.request_selection(stub, {"value": "c.pt"})
        viewer.request_selection(stub, {"value": "b.pt"})
        self.assertEqual(viewer.take_selection(stub), "b.pt")
        self.assertIsNone(viewer.take_selection(stub))

    def test_offer_needs_unique_options_and_a_selected_one(self):
        stub, viewer = self.make()
        with self.assertRaises(ValueError):
            viewer.set_selection(stub, ["a.pt", "a.pt"], "a.pt")
        with self.assertRaises(ValueError):
            viewer.set_selection(stub, ["a.pt"], "b.pt")
        with self.assertRaises(ValueError):
            viewer.request_selection(stub, {"value": "a.pt"})

if __name__ == "__main__":
    unittest.main()
