"""CPU-only tests for the release entry point and GLB structural inspector."""
from __future__ import annotations

import json
from pathlib import Path
import struct
import tempfile
import unittest

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from drawgrad import validate_glb, write_json


class ContractTests(unittest.TestCase):
    def test_atomic_manifest(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "job.json"
            write_json(path, {"resolution": 1536, "seed": 42})
            self.assertEqual(json.loads(path.read_text()), {"resolution": 1536, "seed": 42})
            self.assertFalse(path.with_suffix(".tmp").exists())

    def test_structural_glb(self):
        doc = {
            "meshes": [{"primitives": [{"attributes": {"POSITION": 0}, "indices": 1}]}],
            "accessors": [{"count": 3}, {"count": 3}],
        }
        metadata = json.dumps(doc).encode("utf-8")
        metadata += b" " * (-len(metadata) % 4)
        data = b"\0" * 4
        total = 12 + 8 + len(metadata) + 8 + len(data)
        file = struct.pack("<4sII", b"glTF", 2, total)
        file += struct.pack("<I4s", len(metadata), b"JSON") + metadata
        file += struct.pack("<I4s", len(data), b"BIN\0") + data
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "test.glb"
            path.write_bytes(file)
            stats = validate_glb(path)
            self.assertEqual(stats["vertices"], 3)
            self.assertEqual(stats["triangles"], 1)
            path.write_bytes(file[:-1])
            with self.assertRaises(ValueError):
                validate_glb(path)

    def test_dense_pbr_export(self):
        import numpy as np
        from dense_pbr_glb import export_dense_pbr
        vertices = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=np.float32)
        faces = np.array([[0, 1, 2]], dtype=np.uint32)
        normals = np.array([[0, 0, 1]] * 3, dtype=np.float32)
        materials = np.array([[0.5, 0.2, 0.1, 0.7, 0.3, 1.0]] * 3, dtype=np.float32)
        with tempfile.TemporaryDirectory() as temporary:
            file = Path(temporary) / "pbr.glb"
            export_dense_pbr(file, vertices, faces, normals, materials)
            self.assertEqual(validate_glb(file)["triangles"], 1)
            with file.open("rb") as stream:
                stream.seek(12)
                size, chunk = struct.unpack("<I4s", stream.read(8))
                self.assertEqual(chunk, b"JSON")
                document = json.loads(stream.read(size))
            self.assertIn("DrawGrad 3D", document["asset"]["generator"])
            self.assertIn("metallicRoughnessTexture", document["materials"][0]["pbrMetallicRoughness"])

