from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from floor_replace.checkpoint import resolve_checkpoint_path


class CheckpointAssemblyTest(unittest.TestCase):
    def test_resolves_checkpoint_from_shards(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            checkpoint_path = root / "segmentation_model.pt"
            payload = (b"checkpoint-data-" * 4096) + b"tail"
            part_names = []

            for index, offset in enumerate(range(0, len(payload), 16000)):
                part_path = root / f"segmentation_model.pt.part.{index:02d}"
                part_path.write_bytes(payload[offset : offset + 16000])
                part_names.append(part_path.name)

            manifest = {
                "filename": checkpoint_path.name,
                "size": len(payload),
                "sha256": hashlib.sha256(payload).hexdigest(),
                "parts": part_names,
            }
            (root / "segmentation_model.pt.parts.json").write_text(
                json.dumps(manifest),
                encoding="utf-8",
            )

            resolved_path = resolve_checkpoint_path(checkpoint_path)

            self.assertEqual(resolved_path, checkpoint_path)
            self.assertTrue(checkpoint_path.exists())
            self.assertEqual(checkpoint_path.read_bytes(), payload)


if __name__ == "__main__":
    unittest.main()
