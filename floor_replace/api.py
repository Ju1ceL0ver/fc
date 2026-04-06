from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from .geometry import FloorGeometryEstimator, GeometryEstimate
from .pipeline import (
    _colorize_semantic_map,
    _ensure_dir,
    _load_floor_mask,
    _overlay_geometry,
    _read_image,
    _write_image,
)
from .render import canonicalize_texture, render_floor
from .runtime import install_runtime_warning_filters
from .segmentation import Mask2FormerSegmenter


@dataclass
class FloorReplaceAPIConfig:
    checkpoint_path: Optional[str] = "segmentation_model.pt"
    base_config_id: str = "facebook/mask2former-swin-base-ade-semantic"
    processor_id: Optional[str] = None
    floor_label_id: Optional[int] = None
    wall_label_id: Optional[int] = None
    device: str = "auto"
    edge_softness: float = 7.0
    max_geometry_side: int = 1600
    texture_scale: float = 1.0


@dataclass
class PreparedRoom:
    room_name: str
    room_bgr: np.ndarray
    floor_mask: np.ndarray
    wall_mask: np.ndarray
    semantic_map: np.ndarray
    segmentation_debug: Dict[str, Any]
    geometry: GeometryEstimate


class FloorReplaceAPI:
    def __init__(self, config: Optional[FloorReplaceAPIConfig] = None) -> None:
        install_runtime_warning_filters()
        self.config = config or FloorReplaceAPIConfig()
        self._segmenter: Optional[Mask2FormerSegmenter] = None
        self._geometry_estimator = FloorGeometryEstimator(max_image_side=self.config.max_geometry_side)

    def _get_segmenter(self) -> Mask2FormerSegmenter:
        if self._segmenter is None:
            if not self.config.checkpoint_path:
                raise RuntimeError(
                    "Checkpoint path is not configured. "
                    "Either set `checkpoint_path` or provide an external floor mask."
                )
            self._segmenter = Mask2FormerSegmenter(
                checkpoint_path=self.config.checkpoint_path,
                base_config_id=self.config.base_config_id,
                processor_id=self.config.processor_id,
                floor_label_id=self.config.floor_label_id,
                wall_label_id=self.config.wall_label_id,
                device=self.config.device,
            )
        return self._segmenter

    def prepare_room(self, room_path: str, *, floor_mask_path: Optional[str] = None) -> PreparedRoom:
        room_image = _read_image(room_path, color=1)
        room_name = Path(room_path).stem

        if floor_mask_path:
            floor_mask = _load_floor_mask(floor_mask_path, room_image.shape[:2])
            wall_mask = np.zeros_like(floor_mask, dtype=bool)
            semantic_map = np.where(floor_mask, 1, 0).astype(np.int32)
            segmentation_debug: Dict[str, Any] = {"mode": "external_mask"}
        else:
            segmentation = self._get_segmenter().segment(room_image)
            floor_mask = segmentation.floor_mask
            wall_mask = segmentation.wall_mask
            semantic_map = segmentation.semantic_map
            segmentation_debug = segmentation.debug

        geometry = self._geometry_estimator.estimate(room_image, floor_mask)
        return PreparedRoom(
            room_name=room_name,
            room_bgr=room_image,
            floor_mask=floor_mask,
            wall_mask=wall_mask,
            semantic_map=semantic_map,
            segmentation_debug=segmentation_debug,
            geometry=geometry,
        )

    def _save_room_debug(self, prepared_room: PreparedRoom, room_dir: Path) -> None:
        _ensure_dir(room_dir)
        _write_image(room_dir / "room_input.jpg", prepared_room.room_bgr)
        _write_image(room_dir / "semantic_map.png", _colorize_semantic_map(prepared_room.semantic_map))
        _write_image(room_dir / "floor_mask.png", (prepared_room.floor_mask.astype(np.uint8)) * 255)
        _write_image(room_dir / "wall_mask.png", (prepared_room.wall_mask.astype(np.uint8)) * 255)
        _write_image(
            room_dir / "geometry_overlay.jpg",
            _overlay_geometry(prepared_room.room_bgr, prepared_room.floor_mask, prepared_room.geometry.quad),
        )

    def replace_floor(
        self,
        prepared_room: PreparedRoom,
        floor_path: str,
        output_dir: str,
        *,
        texture_scale: Optional[float] = None,
    ) -> Dict[str, Any]:
        pair_dir = Path(output_dir)
        _ensure_dir(pair_dir)

        texture_raw = _read_image(floor_path, color=1)
        texture = canonicalize_texture(texture_raw)
        render = render_floor(
            prepared_room.room_bgr,
            prepared_room.floor_mask,
            texture,
            prepared_room.geometry.quad,
            prepared_room.geometry.plane_size,
            texture_scale=texture_scale if texture_scale is not None else self.config.texture_scale,
            edge_softness=self.config.edge_softness,
        )

        _write_image(pair_dir / "composite.jpg", render.composite)
        _write_image(pair_dir / "warped_floor.jpg", render.warped_floor)
        _write_image(pair_dir / "alpha.png", np.clip(render.alpha * 255.0, 0.0, 255.0).astype(np.uint8))

        metadata = {
            "room_name": prepared_room.room_name,
            "floor": str(floor_path),
            "geometry": {
                "quad": prepared_room.geometry.quad.tolist(),
                "plane_size": list(prepared_room.geometry.plane_size),
                "confidence": prepared_room.geometry.confidence,
                **prepared_room.geometry.debug,
            },
            "segmentation": prepared_room.segmentation_debug,
            "render": render.debug,
        }
        (pair_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

        return {
            "pair_dir": str(pair_dir),
            "composite_path": str(pair_dir / "composite.jpg"),
            "warped_floor_path": str(pair_dir / "warped_floor.jpg"),
            "alpha_path": str(pair_dir / "alpha.png"),
            "metadata_path": str(pair_dir / "metadata.json"),
        }

    def replace_room_from_catalog(
        self,
        room_path: str,
        catalog_dir: str,
        output_dir: str,
        *,
        floor_mask_path: Optional[str] = None,
        texture_scale: Optional[float] = None,
    ) -> Dict[str, Any]:
        prepared_room = self.prepare_room(room_path, floor_mask_path=floor_mask_path)
        room_dir = Path(output_dir)
        _ensure_dir(room_dir)
        self._save_room_debug(prepared_room, room_dir)

        catalog_path = Path(catalog_dir)
        floor_files = sorted(path for path in catalog_path.iterdir() if path.is_file())
        if not floor_files:
            raise RuntimeError(f"No floor textures found in catalog: {catalog_dir}")

        results: List[Dict[str, Any]] = []
        for floor_file in floor_files:
            floor_name = floor_file.stem
            pair_dir = room_dir / floor_name
            pair_result = self.replace_floor(
                prepared_room,
                str(floor_file),
                str(pair_dir),
                texture_scale=texture_scale,
            )
            results.append(
                {
                    "floor_name": floor_file.name,
                    **pair_result,
                }
            )

        manifest_path = room_dir / "manifest.json"
        manifest_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
        return {
            "room_name": prepared_room.room_name,
            "room_dir": str(room_dir),
            "manifest_path": str(manifest_path),
            "results": results,
        }
