"""Local monitor store, series downsampling, and dashboard API."""

import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Thread
from time import sleep
import unittest
from urllib.request import Request, urlopen

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from newrl.monitor.catalog import find_run_directory
from newrl.monitor.health import run_status
from newrl.monitor.lifecycle import existing_monitor, stop_monitor
from newrl.monitor.proxy import inject_watch_prefix
from newrl.monitor.series import downsample, extract_series
from newrl.monitor.server import MonitorServer
from newrl.monitor.storage import delete_run, directory_bytes, invalidate_storage_cache, storage_summary
from newrl.monitor.store import RunStore
from newrl.utils.logging import RunLogger, TrackioConfig


class MonitorStoreTests(unittest.TestCase):
    def test_run_files_round_trip(self) -> None:
        with TemporaryDirectory() as raw:
            store = RunStore(Path(raw))
            store.create({"run_id": "abcd1234", "name": "demo", "campaign": "jump", "tags": ["seed-3"]})
            store.append_metrics({"iteration": 1, "env_frames": 8, "learning/return": 1.5})
            store.write_heartbeat({"iteration": 1, "env_frames": 8, "eta": "00:01:00"})
            store.add_note("looks stable", author="agent")
            store.set_tags(["seed-3", "c51"])
            self.assertEqual(store.read_run()["campaign"], "jump")
            self.assertEqual(store.read_metrics()[0]["learning/return"], 1.5)
            self.assertEqual(store.read_notes()[0]["text"], "looks stable")
            self.assertEqual(store.read_annotations()["tags"], ["c51", "seed-3"])
            self.assertEqual(store.read_run()["status"], "running")

    def test_logger_writes_monitor_files(self) -> None:
        with TemporaryDirectory() as raw:
            directory = Path(raw)
            logger = RunLogger(
                TrackioConfig(enabled=False),
                {"task": "G1Jump", "algo": "sac", "seed": 3},
                run_id="abcd1234",
                directory=directory,
            )
            self.assertIsNone(logger.name)
            self.assertFalse((directory / "run.json").exists())

        with TemporaryDirectory() as raw:
            directory = Path(raw)
            from unittest.mock import patch
            with patch("trackio.init") as init:
                init.return_value.log = lambda *args, **kwargs: None
                init.return_value.finish = lambda: None
                init.return_value.name = "abcd1234-demo"
                logger = RunLogger(
                    TrackioConfig(campaign="jump-v3", tags=("seed-3",)),
                    {"task": "G1Jump", "algo": "sac", "seed": 3},
                    run_id="abcd1234",
                    directory=directory,
                )
                logger.log({"env_frames": 16, "train/return": 2.0}, iteration=1)
                logger.heartbeat(iteration=1, env_frames=16)
                logger.finish()
            record = json.loads((directory / "run.json").read_text())
            self.assertEqual(record["campaign"], "jump-v3")
            self.assertEqual(record["status"], "finished")
            rows = (directory / "metrics.jsonl").read_text().strip().splitlines()
            self.assertEqual(json.loads(rows[0])["learning/return"], 2.0)

    def test_make_logger_accepts_train_config(self) -> None:
        from newrl.commands.train import TrainConfig, _make_logger
        from newrl.utils.config import resolve
        cfg = resolve(TrainConfig, ["task=AnymalLocoFlat", "algo=ppo", "logger.trackio=false"])
        with TemporaryDirectory() as raw:
            logger = _make_logger(cfg, run_id="abcd1234", directory=Path(raw))
            logger.log({"env_frames": 8, "train/return": 1.0}, iteration=1)
            logger.finish()
            record = json.loads((Path(raw) / "run.json").read_text())
            self.assertEqual(record["run_id"], "abcd1234")
            self.assertEqual(record["status"], "finished")


class SeriesTests(unittest.TestCase):
    def test_downsample_keeps_ends(self) -> None:
        points = [[float(i), float(i)] for i in range(10)]
        sampled = downsample(points, 4)
        self.assertEqual(sampled[0], points[0])
        self.assertEqual(sampled[-1], points[-1])
        self.assertLessEqual(len(sampled), 4)

    def test_downsample_keeps_spike(self) -> None:
        points = [[float(i), 0.0] for i in range(100)]
        points[50] = [50.0, 9.0]
        sampled = downsample(points, 20)
        self.assertTrue(any(point[1] == 9.0 for point in sampled))

    def test_extract_series(self) -> None:
        rows = [
            {"iteration": 1, "env_frames": 10, "learning/return": 1.0},
            {"iteration": 2, "env_frames": 20, "learning/return": 2.0},
        ]
        series = extract_series(rows, ["learning/return"])
        self.assertEqual(series["learning/return"], [[10.0, 1.0, 1.0, None], [20.0, 2.0, 2.0, None]])

    def test_extract_series_includes_wall_time(self) -> None:
        rows = [
            {"time": "2027-01-01T00:00:00+00:00", "iteration": 1, "env_frames": 10, "learning/return": 1.0},
            {"time": "2027-01-01T00:00:30+00:00", "iteration": 2, "env_frames": 20, "learning/return": 2.0},
        ]
        series = extract_series(rows, ["learning/return"])
        self.assertEqual(series["learning/return"][0][3], 0.0)
        self.assertEqual(series["learning/return"][1][3], 30.0)


class MonitorApiTests(unittest.TestCase):
    def test_dashboard_lists_a_written_run(self) -> None:
        with TemporaryDirectory() as raw:
            root = Path(raw)
            directory = root / "G1Jump" / "checkpoints" / "20260101-000000Z-abcd1234"
            store = RunStore(directory)
            store.create({
                "run_id": "abcd1234", "name": "demo", "task": "G1Jump", "algo": "sac",
                "campaign": "jump", "tags": ["seed-3"],
            })
            store.append_metrics({"iteration": 3, "env_frames": 12, "learning/return": 4.0})
            store.finish()

            from newrl.monitor import catalog
            original_iter = catalog.iter_run_directories
            original_find = catalog.find_run_directory
            catalog.iter_run_directories = lambda: [directory]
            catalog.find_run_directory = lambda run_id: directory if run_id == "abcd1234" else None
            server = MonitorServer("127.0.0.1", 0)
            thread = Thread(target=server.httpd.serve_forever, daemon=True)
            thread.start()
            try:
                sleep(0.05)
                base = f"http://127.0.0.1:{server.port}"
                runs = json.loads(urlopen(base + "/api/runs").read())
                self.assertEqual(runs["runs"][0]["run_id"], "abcd1234")
                index = json.loads(urlopen(base + "/api/run-index").read())
                self.assertEqual(index["runs"][0]["run_id"], "abcd1234")
                status = json.loads(urlopen(base + "/api/runs/abcd1234/status").read())
                self.assertEqual(status["run_id"], "abcd1234")
                self.assertEqual(status["return"], 4.0)
                metrics = json.loads(urlopen(base + "/api/runs/abcd1234/metrics?keys=learning/return").read())
                self.assertEqual(metrics["series"]["learning/return"][0][1], 4.0)
                request = Request(
                    base + "/api/runs/abcd1234/notes",
                    data=json.dumps({"text": "overnight ok", "author": "agent"}).encode(),
                    headers={
                        "Content-Type": "application/json",
                        "Origin": base,
                    },
                    method="POST",
                )
                note = json.loads(urlopen(request).read())
                self.assertEqual(note["text"], "overnight ok")
                home = urlopen(base + "/").read().decode()
                self.assertIn("NewRL monitor", home)
            finally:
                server.httpd.shutdown()
                catalog.iter_run_directories = original_iter
                catalog.find_run_directory = original_find

    def test_untracked_checkpoint_dir_is_listed(self) -> None:
        with TemporaryDirectory() as raw:
            directory = Path(raw)
            status = run_status(directory, {}, {})
            self.assertEqual(status["status"], "untracked")
            self.assertFalse(status["tracked"])

    def test_progress_uses_configured_iterations(self) -> None:
        with TemporaryDirectory() as raw:
            directory = Path(raw)
            store = RunStore(directory)
            store.create({"run_id": "abcd1234", "config": {"iterations": 200}})
            store.write_heartbeat({"iteration": 50})
            status = run_status(directory, {}, {})
            self.assertEqual(status["iterations"], 200)
            self.assertEqual(status["progress"], 0.25)

    def test_watch_proxy_rewrites_viewer_html(self) -> None:
        class Viewer(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: object) -> None:
                return

            def do_GET(self) -> None:
                payload = b"<html><head><title>viewer</title></head><body>scene</body></html>"
                self.send_response(200)
                self.send_header("Content-Type", "text/html")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

        backend = ThreadingHTTPServer(("127.0.0.1", 0), Viewer)
        backend_thread = Thread(target=backend.serve_forever, daemon=True)
        backend_thread.start()
        from newrl.monitor import server as monitor_server
        original = monitor_server._ATTACH.current
        monitor_server._ATTACH.current = lambda: {
            "run_id": "abcd1234",
            "running": True,
            "url": "/watch/abcd1234/",
            "backend_url": f"http://127.0.0.1:{backend.server_address[1]}",
        }
        server = MonitorServer("127.0.0.1", 0)
        thread = Thread(target=server.httpd.serve_forever, daemon=True)
        thread.start()
        try:
            sleep(0.05)
            html = urlopen(f"http://127.0.0.1:{server.port}/watch/abcd1234/").read().decode()
            self.assertIn("scene", html)
            self.assertIn("/watch/abcd1234", html)
            self.assertIn("window.fetch", html)
        finally:
            server.httpd.shutdown()
            backend.shutdown()
            monitor_server._ATTACH.current = original


class MonitorLifecycleTests(unittest.TestCase):
    def test_existing_monitor_is_detected_and_stopped(self) -> None:
        server = MonitorServer("127.0.0.1", 0)
        thread = Thread(target=server.httpd.serve_forever, daemon=True)
        thread.start()
        try:
            sleep(0.05)
            found = existing_monitor("127.0.0.1", server.port)
            self.assertIsNotNone(found)
            self.assertEqual(found["url"], f"http://127.0.0.1:{server.port}")
            self.assertIn(os.getpid(), found["pids"])
        finally:
            server.httpd.shutdown()
            server.httpd.server_close()

        child = subprocess.Popen(
            [sys.executable, "-c", (
                "from newrl.monitor.server import MonitorServer\n"
                "MonitorServer('127.0.0.1', 0).serve_forever()\n"
            )],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        try:
            assert child.stdout is not None
            line = child.stdout.readline()
            port = int(line.rsplit(":", 1)[1])
            found = existing_monitor("127.0.0.1", port)
            self.assertIsNotNone(found)
            stop_monitor("127.0.0.1", port)
            self.assertIsNone(existing_monitor("127.0.0.1", port))
            child.wait(timeout=5)
        finally:
            if child.poll() is None:
                child.kill()
                child.wait(timeout=5)
            if child.stdout is not None:
                child.stdout.close()


class StorageTests(unittest.TestCase):
    def test_storage_and_delete_a_finished_run(self) -> None:
        with TemporaryDirectory() as raw:
            root = Path(raw)
            directory = root / "G1Jump" / "checkpoints" / "20260101-000000Z-abcd1234"
            evaluations = root / "G1Jump" / "evaluations" / directory.name
            store = RunStore(directory)
            store.create({"run_id": "abcd1234", "status": "finished"})
            store.finish()
            (directory / "checkpoint_000001.pt").write_bytes(b"checkpoint")
            evaluations.mkdir(parents=True)
            (evaluations / "results.json").write_text("{}")

            from newrl.monitor import catalog
            original_roots = catalog.output_roots
            original_iter = catalog.iter_run_directories
            catalog.output_roots = lambda: [root]
            catalog.iter_run_directories = lambda: [directory]
            invalidate_storage_cache()
            try:
                summary = storage_summary(refresh=True)
                self.assertEqual(summary["runs"][0]["run_id"], "abcd1234")
                self.assertGreaterEqual(summary["runs"][0]["bytes"], directory_bytes(directory))
                result = delete_run(directory)
                self.assertTrue(result["deleted"])
                self.assertFalse(directory.exists())
                self.assertFalse(evaluations.exists())
            finally:
                catalog.output_roots = original_roots
                catalog.iter_run_directories = original_iter
                invalidate_storage_cache()


class WatchPrefixTests(unittest.TestCase):
    def test_inject_keeps_relative_assets(self) -> None:
        html = inject_watch_prefix(b"<html><head></head><body></body></html>", "/watch/abcd1234")
        self.assertIn(b"/watch/abcd1234", html)
        self.assertIn(b"<head><script>", html)


class CatalogLookupTests(unittest.TestCase):
    def test_find_run_directory_uses_suffix(self) -> None:
        self.assertIsNone(find_run_directory("no-such-run"))
