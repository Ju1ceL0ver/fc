from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np

from .checkpoint import resolve_checkpoint_path


@dataclass
class SegmentationResult:
    semantic_map: np.ndarray
    floor_mask: np.ndarray
    wall_mask: np.ndarray
    debug: Dict[str, Any]


def _require_segmentation_deps() -> None:
    try:
        import torch  # noqa: F401
        import transformers  # noqa: F401
        from PIL import Image  # noqa: F401
    except ImportError as exc:
        raise RuntimeError(
            "Segmentation dependencies are missing. Activate `.venv` and install "
            "`requirements.txt` before running the pipeline."
        ) from exc


def _largest_component(mask: np.ndarray, *, must_touch_bottom: bool = False) -> np.ndarray:
    import cv2

    mask_u8 = mask.astype(np.uint8)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask_u8, connectivity=8)
    if num_labels <= 1:
        return mask.astype(bool)

    best_index = None
    best_area = -1
    height = mask.shape[0]
    for label_idx in range(1, num_labels):
        area = stats[label_idx, cv2.CC_STAT_AREA]
        if area <= best_area:
            continue
        candidate = labels == label_idx
        if must_touch_bottom and not candidate[height - 1].any():
            continue
        best_area = int(area)
        best_index = label_idx

    if best_index is None:
        best_index = int(np.argmax(stats[1:, cv2.CC_STAT_AREA]) + 1)
    return labels == best_index


def _cleanup_mask(mask: np.ndarray, *, keep_bottom_component: bool) -> np.ndarray:
    import cv2

    kernel = np.ones((7, 7), dtype=np.uint8)
    cleaned = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, kernel, iterations=2)
    cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_OPEN, kernel, iterations=1)
    return _largest_component(cleaned > 0, must_touch_bottom=keep_bottom_component)


def _score_floor(mask: np.ndarray) -> float:
    h, w = mask.shape
    if not mask.any():
        return -1e9

    ys, xs = np.nonzero(mask)
    area = mask.mean()
    bottom_contact = float(mask[h - 1].mean())
    bottom_band = float(mask[int(h * 0.66) :].mean())
    top_band = float(mask[: max(1, int(h * 0.18))].mean())
    y_mean = float(ys.mean() / max(h - 1, 1))
    x_centered = np.abs((xs.mean() / max(w - 1, 1)) - 0.5)
    return (
        3.5 * bottom_contact
        + 1.5 * bottom_band
        + 1.0 * area
        + 1.0 * y_mean
        - 2.0 * top_band
        - 0.35 * x_centered
    )


def _score_wall(mask: np.ndarray) -> float:
    h, w = mask.shape
    if not mask.any():
        return -1e9

    ys, _ = np.nonzero(mask)
    area = mask.mean()
    top_half = float(mask[: h // 2].mean())
    bottom_contact = float(mask[h - 1].mean())
    left_contact = float(mask[:, 0].mean())
    right_contact = float(mask[:, w - 1].mean())
    y_mean = float(ys.mean() / max(h - 1, 1))
    return (
        1.8 * top_half
        + 0.8 * area
        + 0.6 * (left_contact + right_contact)
        - 2.2 * bottom_contact
        - 0.8 * y_mean
    )


def _pick_floor_and_wall_labels(
    semantic_map: np.ndarray,
    *,
    floor_label_id: Optional[int],
    wall_label_id: Optional[int],
) -> tuple[int, int]:
    labels = [int(label) for label in np.unique(semantic_map) if int(label) >= 0]
    if not labels:
        raise RuntimeError("Segmentation output is empty.")

    if floor_label_id is None:
        scored = sorted(
            ((label, _score_floor(semantic_map == label)) for label in labels),
            key=lambda item: item[1],
            reverse=True,
        )
        floor_label_id = scored[0][0]

    if wall_label_id is None:
        scored = sorted(
            (
                (label, _score_wall(semantic_map == label))
                for label in labels
                if label != floor_label_id
            ),
            key=lambda item: item[1],
            reverse=True,
        )
        wall_label_id = scored[0][0] if scored else floor_label_id

    return int(floor_label_id), int(wall_label_id)


def _checkpoint_state_dict(checkpoint: Dict[str, Any]) -> Dict[str, Any]:
    if "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]
    elif "state_dict" in checkpoint:
        state_dict = checkpoint["state_dict"]
    else:
        state_dict = checkpoint

    normalized = {}
    for key, value in state_dict.items():
        if key.startswith("module."):
            key = key[len("module.") :]
        normalized[key] = value
    return normalized


def _infer_num_labels(state_dict: Dict[str, Any]) -> int:
    candidate_suffixes = (
        "class_predictor.weight",
        "class_queries_classifier.weight",
        "class_queries_logits.weight",
        "sem_seg_head.predictor.class_embed.weight",
    )
    for suffix in candidate_suffixes:
        for key, value in state_dict.items():
            if key.endswith(suffix) and getattr(value, "ndim", 0) == 2:
                rows = int(value.shape[0])
                return max(1, rows - 1)
    raise RuntimeError(
        "Could not infer `num_labels` from the Mask2Former checkpoint. "
        "Pass a compatible checkpoint or extend `_infer_num_labels` for this training code."
    )


class Mask2FormerSegmenter:
    def __init__(
        self,
        *,
        checkpoint_path: str,
        base_config_id: str,
        processor_id: Optional[str] = None,
        floor_label_id: Optional[int] = None,
        wall_label_id: Optional[int] = None,
        device: str = "auto",
    ) -> None:
        _require_segmentation_deps()
        self.checkpoint_path = Path(checkpoint_path)
        self.base_config_id = base_config_id
        self.processor_id = processor_id or base_config_id
        self.floor_label_id = floor_label_id
        self.wall_label_id = wall_label_id
        self.device_name = device
        self._model = None
        self._processor = None
        self._meta: Dict[str, Any] = {}

    def _resolve_device(self):
        import torch

        if self.device_name != "auto":
            return torch.device(self.device_name)
        if torch.backends.mps.is_available():
            return torch.device("mps")
        if torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("cpu")

    def _load_model(self) -> None:
        if self._model is not None:
            return

        import torch
        from transformers import AutoImageProcessor, Mask2FormerConfig, Mask2FormerForUniversalSegmentation

        checkpoint_file = resolve_checkpoint_path(self.checkpoint_path)
        checkpoint = torch.load(checkpoint_file, map_location="cpu")
        state_dict = _checkpoint_state_dict(checkpoint)
        num_labels = _infer_num_labels(state_dict)

        config = Mask2FormerConfig.from_pretrained(self.base_config_id)
        config.num_labels = num_labels
        config.id2label = {index: str(index) for index in range(num_labels)}
        config.label2id = {str(index): index for index in range(num_labels)}

        model = Mask2FormerForUniversalSegmentation(config)
        missing, unexpected = model.load_state_dict(state_dict, strict=False)

        tolerated_missing = {
            "criterion.empty_weight",
            "criterion.weight_dict",
        }
        significant_missing = [
            key for key in missing if not any(key.startswith(prefix) for prefix in tolerated_missing)
        ]
        if len(significant_missing) > 16 or len(unexpected) > 16:
            raise RuntimeError(
                "Mask2Former checkpoint does not match the selected base config. "
                f"Missing={len(significant_missing)}, unexpected={len(unexpected)}. "
                "Try another `--base-config-id` or adapt the loader."
            )

        processor = AutoImageProcessor.from_pretrained(self.processor_id)
        device = self._resolve_device()
        model.to(device)
        model.eval()

        self._meta = {
            "num_labels": num_labels,
            "missing_keys": significant_missing,
            "unexpected_keys": unexpected,
            "device": str(device),
            "checkpoint_path": str(checkpoint_file),
        }
        self._model = model
        self._processor = processor

    def segment(self, image_bgr: np.ndarray) -> SegmentationResult:
        self._load_model()

        import torch
        from PIL import Image

        height, width = image_bgr.shape[:2]
        image_rgb = image_bgr[:, :, ::-1]
        pil_image = Image.fromarray(image_rgb)
        device = self._resolve_device()

        inputs = self._processor(images=pil_image, return_tensors="pt")
        inputs = {key: value.to(device) for key, value in inputs.items()}

        with torch.inference_mode():
            outputs = self._model(**inputs)

        semantic = self._processor.post_process_semantic_segmentation(
            outputs,
            target_sizes=[(height, width)],
        )[0]
        semantic_map = semantic.detach().cpu().numpy().astype(np.int32)

        floor_label_id, wall_label_id = _pick_floor_and_wall_labels(
            semantic_map,
            floor_label_id=self.floor_label_id,
            wall_label_id=self.wall_label_id,
        )
        floor_mask = _cleanup_mask(semantic_map == floor_label_id, keep_bottom_component=True)
        wall_mask = _cleanup_mask(semantic_map == wall_label_id, keep_bottom_component=False)

        return SegmentationResult(
            semantic_map=semantic_map,
            floor_mask=floor_mask,
            wall_mask=wall_mask,
            debug={
                **self._meta,
                "floor_label_id": floor_label_id,
                "wall_label_id": wall_label_id,
                "unique_labels": [int(label) for label in np.unique(semantic_map)],
            },
        )
