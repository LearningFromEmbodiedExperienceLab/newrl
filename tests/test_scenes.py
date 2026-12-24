import hashlib
import os
import unittest
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import override
from unittest.mock import patch
from zipfile import ZipFile

from newrl import scenes


class SceneTests(unittest.TestCase):
    @override
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.source = Path(folder.name)
        self.cache = self.source / "cache"
        self.enterContext(
            patch.dict(
                os.environ,
                NEWRL_SCENE_SOURCE=str(self.source),
                NEWRL_SCENE_CACHE=str(self.cache),
            )
        )
        parts = {}
        for component, name in (
            ("core", "navigation.npz"),
            ("visual", "optix/surface.npz"),
        ):
            archive = self.source / f"{component}.zip"
            with ZipFile(archive, "w") as bundle:
                bundle.writestr(name, b"test")
            parts[component] = {
                "archive": archive.name,
                "size": archive.stat().st_size,
                "sha256": scenes._digest(archive),
                "files": {name: hashlib.sha256(b"test").hexdigest()},
            }
        self.enterContext(patch.dict(scenes.CATALOG, {"test@1": parts}))

    def test_lazy_and_offline(self):
        root = scenes.scene_directory("scene:test@1")
        self.assertFalse((root / "optix").exists())
        self.assertEqual(
            scenes.surface_path("scene:test@1/optix/surface.npz").read_bytes(), b"test"
        )
        (root / "navigation.npz").write_bytes(b"bad")
        scenes.fetch("test@1")
        self.assertEqual((root / "navigation.npz").read_bytes(), b"test")
        os.environ["NEWRL_SCENE_SOURCE"] = "/missing"
        self.assertEqual(scenes.fetch("test@1", visual=True), root)
        self.assertEqual(scenes.scene_directory("custom"), Path("custom"))

    def test_corrupt_archive(self):
        archive = self.source / "core.zip"
        archive.write_bytes(bytes(archive.stat().st_size))
        with self.assertRaisesRegex(ValueError, "Checksum"):
            scenes.fetch("test@1")
        self.assertFalse((self.cache / "test@1/navigation.npz").exists())

    def test_resume(self):
        os.environ["NEWRL_SCENE_SOURCE"] = "https://example.invalid"
        data = (self.source / "core.zip").read_bytes()
        root = self.cache / "test@1"
        root.mkdir(parents=True)
        (root / "core.zip.part").write_bytes(data[:5])
        response = BytesIO(data[5:])
        response.status = 206
        with patch.object(scenes, "urlopen", return_value=response) as request:
            scenes.fetch("test@1")
        self.assertEqual(request.call_args.args[0].get_header("Range"), "bytes=5-")
