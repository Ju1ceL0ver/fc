from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from floor_replace.api import FloorReplaceAPI, FloorReplaceAPIConfig


class FloorReplaceAPITest(unittest.TestCase):
    def test_replace_room_from_catalog_with_external_mask(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            room_path = root / "room.jpg"
            mask_path = root / "mask.png"
            catalog_dir = root / "catalog"
            output_dir = root / "output"
            catalog_dir.mkdir(parents=True, exist_ok=True)

            room = np.full((320, 480, 3), 220, dtype=np.uint8)
            cv2.imwrite(str(room_path), room)

            mask = np.zeros((320, 480), dtype=np.uint8)
            polygon = np.array([[120, 140], [360, 140], [479, 319], [0, 319]], dtype=np.int32)
            cv2.fillConvexPoly(mask, polygon, 255)
            cv2.imwrite(str(mask_path), mask)

            for index, color in enumerate(((180, 170, 160), (140, 150, 180)), start=1):
                texture = np.full((256, 256, 3), color, dtype=np.uint8)
                cv2.imwrite(str(catalog_dir / f"{index}.jpg"), texture)

            api = FloorReplaceAPI(FloorReplaceAPIConfig(checkpoint_path=None))
            result = api.replace_room_from_catalog(
                str(room_path),
                str(catalog_dir),
                str(output_dir),
                floor_mask_path=str(mask_path),
            )

            self.assertEqual(len(result["results"]), 2)
            self.assertTrue((output_dir / "manifest.json").exists())
            self.assertTrue((output_dir / "floor_mask.png").exists())
            self.assertTrue((output_dir / "geometry_overlay.jpg").exists())
            for item in result["results"]:
                self.assertTrue(Path(item["composite_path"]).exists())
                self.assertTrue(Path(item["metadata_path"]).exists())

            manifest = json.loads((output_dir / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(len(manifest), 2)


if __name__ == "__main__":
    unittest.main()
