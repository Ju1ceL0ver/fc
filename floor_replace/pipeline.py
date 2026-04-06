from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np

from .geometry import FloorGeometryEstimator
from .render import build_texture_preview, canonicalize_texture, render_floor
from .segmentation import Mask2FormerSegmenter


@dataclass
class PipelineConfig:
    room_path: str
    floor_texture_path: str
    output_dir: str
    checkpoint_path: Optional[str] = "segmentation_model.pt"
    base_config_id: str = "facebook/mask2former-swin-base-ade-semantic"
    processor_id: Optional[str] = None
    floor_label_id: Optional[int] = None
    wall_label_id: Optional[int] = None
    floor_mask_path: Optional[str] = None
    device: str = "auto"
    texture_scale: float = 1.0
    edge_softness: float = 7.0
    max_geometry_side: int = 1600


def _ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def _read_image(path: str, *, color: int):
    import cv2

    image = cv2.imread(path, color)
    if image is None:
        raise FileNotFoundError(f"Could not read image: {path}")
    return image


def _write_image(path: Path, image: np.ndarray) -> None:
    import cv2

    cv2.imwrite(str(path), image)


def _colorize_semantic_map(semantic_map: np.ndarray) -> np.ndarray:
    import cv2

    labels = semantic_map.astype(np.int32)
    max_label = int(labels.max()) if labels.size else 0
    if max_label < 0:
        max_label = 0

    colors = np.zeros((max_label + 1, 3), dtype=np.uint8)
    for idx in range(max_label + 1):
        colors[idx] = (
            (37 * idx) % 255,
            (17 * idx + 80) % 255,
            (97 * idx + 160) % 255,
        )
    visual = colors[np.clip(labels, 0, max_label)]
    return cv2.cvtColor(visual, cv2.COLOR_RGB2BGR)


def _overlay_geometry(image_bgr: np.ndarray, floor_mask: np.ndarray, quad: np.ndarray) -> np.ndarray:
    import cv2

    overlay = image_bgr.copy()
    tinted = overlay.copy()
    tinted[floor_mask] = (
        0.7 * tinted[floor_mask].astype(np.float32) + 0.3 * np.array([40, 180, 40], dtype=np.float32)
    ).astype(np.uint8)
    overlay = cv2.addWeighted(overlay, 0.4, tinted, 0.6, 0.0)
    cv2.polylines(overlay, [np.round(quad).astype(np.int32)], True, (0, 0, 255), 4, cv2.LINE_AA)
    for index, point in enumerate(quad):
        cv2.circle(overlay, tuple(np.round(point).astype(int)), 8, (255, 0, 0), -1, cv2.LINE_AA)
        cv2.putText(
            overlay,
            str(index),
            tuple(np.round(point + np.array([10, -10])).astype(int)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
    return overlay


def _load_floor_mask(path: str, target_shape: tuple[int, int]) -> np.ndarray:
    import cv2

    mask = _read_image(path, color=cv2.IMREAD_GRAYSCALE)
    if mask.shape != target_shape:
        mask = cv2.resize(mask, (target_shape[1], target_shape[0]), interpolation=cv2.INTER_NEAREST)
    return mask > 127


def run_pipeline(config: PipelineConfig) -> Dict[str, Any]:
    import cv2

    room = _read_image(config.room_path, color=cv2.IMREAD_COLOR)
    output_dir = Path(config.output_dir)
    _ensure_dir(output_dir)

    if config.floor_mask_path:
        floor_mask = _load_floor_mask(config.floor_mask_path, room.shape[:2])
        wall_mask = np.zeros_like(floor_mask, dtype=bool)
        segmentation_debug: Dict[str, Any] = {"mode": "external_mask"}
        semantic_map = np.where(floor_mask, 1, 0).astype(np.int32)
    else:
        if not config.checkpoint_path:
            raise RuntimeError("Either `floor_mask_path` or `checkpoint_path` must be provided.")
        segmenter = Mask2FormerSegmenter(
            checkpoint_path=config.checkpoint_path,
            base_config_id=config.base_config_id,
            processor_id=config.processor_id,
            floor_label_id=config.floor_label_id,
            wall_label_id=config.wall_label_id,
            device=config.device,
        )
        segmentation = segmenter.segment(room)
        floor_mask = segmentation.floor_mask
        wall_mask = segmentation.wall_mask
        semantic_map = segmentation.semantic_map
        segmentation_debug = segmentation.debug

    texture_raw = _read_image(config.floor_texture_path, color=cv2.IMREAD_COLOR)
    texture = canonicalize_texture(texture_raw)
    texture_preview = build_texture_preview(texture)

    geometry = FloorGeometryEstimator(max_image_side=config.max_geometry_side).estimate(room, floor_mask)
    render = render_floor(
        room,
        floor_mask,
        texture,
        geometry.quad,
        geometry.plane_size,
        texture_scale=config.texture_scale,
        edge_softness=config.edge_softness,
    )

    floor_mask_u8 = (floor_mask.astype(np.uint8)) * 255
    wall_mask_u8 = (wall_mask.astype(np.uint8)) * 255
    alpha_u8 = np.clip(render.alpha * 255.0, 0.0, 255.0).astype(np.uint8)

    _write_image(output_dir / "room_input.jpg", room)
    _write_image(output_dir / "material_tile.jpg", texture)
    _write_image(output_dir / "texture_preview.jpg", texture_preview)
    _write_image(output_dir / "semantic_map.png", _colorize_semantic_map(semantic_map))
    _write_image(output_dir / "floor_mask.png", floor_mask_u8)
    _write_image(output_dir / "wall_mask.png", wall_mask_u8)
    _write_image(output_dir / "geometry_overlay.jpg", _overlay_geometry(room, floor_mask, geometry.quad))
    _write_image(output_dir / "warped_floor.jpg", render.warped_floor)
    _write_image(output_dir / "alpha.png", alpha_u8)
    _write_image(output_dir / "composite.jpg", render.composite)

    metadata = {
        "config": asdict(config),
        "segmentation": segmentation_debug,
        "geometry": {
            "quad": geometry.quad.tolist(),
            "confidence": geometry.confidence,
            **geometry.debug,
        },
        "render": render.debug,
    }
    (output_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    return {
        "output_dir": str(output_dir),
        "composite_path": str(output_dir / "composite.jpg"),
        "geometry_overlay_path": str(output_dir / "geometry_overlay.jpg"),
        "metadata_path": str(output_dir / "metadata.json"),
    }
