from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Tuple

import numpy as np


@dataclass
class RenderResult:
    warped_floor: np.ndarray
    composite: np.ndarray
    alpha: np.ndarray
    debug: Dict[str, Any]


def canonicalize_texture(texture_bgr: np.ndarray) -> np.ndarray:
    height, width = texture_bgr.shape[:2]
    crop_size = int(min(height, width) * 0.9)
    top = max(0, (height - crop_size) // 2)
    left = max(0, (width - crop_size) // 2)
    tile = texture_bgr[top : top + crop_size, left : left + crop_size].copy()
    top_row = np.concatenate([tile, tile[:, ::-1]], axis=1)
    bottom_row = np.concatenate([tile[::-1, :], tile[::-1, ::-1]], axis=1)
    mirrored = np.concatenate([top_row, bottom_row], axis=0)
    return mirrored


def build_texture_preview(tile_bgr: np.ndarray) -> np.ndarray:
    import cv2

    tile = cv2.resize(tile_bgr, (256, 256), interpolation=cv2.INTER_CUBIC)
    return np.tile(tile, (3, 3, 1))


def _shading_field(room_bgr: np.ndarray, floor_mask: np.ndarray) -> np.ndarray:
    import cv2

    gray = cv2.cvtColor(room_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    sigma = max(9.0, min(room_bgr.shape[:2]) / 28.0)
    blurred = cv2.GaussianBlur(gray, (0, 0), sigmaX=sigma, sigmaY=sigma)
    floor_values = blurred[floor_mask]
    reference = float(np.median(floor_values)) if floor_values.size else float(np.median(blurred))
    shading = np.clip(blurred / max(reference, 1e-4), 0.65, 1.35)
    return shading.astype(np.float32)


def _alpha_mask(floor_mask: np.ndarray, edge_softness: float) -> np.ndarray:
    import cv2

    mask_u8 = (floor_mask.astype(np.uint8)) * 255
    distance = cv2.distanceTransform(mask_u8, cv2.DIST_L2, 5)
    alpha = np.clip(distance / max(edge_softness, 1.0), 0.0, 1.0)
    alpha[~floor_mask] = 0.0
    return alpha.astype(np.float32)


def _texture_pyramid(tile_bgr: np.ndarray, max_levels: int = 7) -> List[np.ndarray]:
    import cv2

    levels = [tile_bgr]
    for _ in range(1, max_levels):
        previous = levels[-1]
        if min(previous.shape[:2]) <= 16:
            break
        levels.append(cv2.pyrDown(previous))
    return levels


def _safe_mod(coords: np.ndarray, modulus: float) -> np.ndarray:
    wrapped = np.mod(coords, modulus)
    wrapped[wrapped < 0.0] += modulus
    return wrapped


def _render_periodic_plane(
    floor_mask: np.ndarray,
    quad: np.ndarray,
    plane_size: Tuple[float, float],
    tile_bgr: np.ndarray,
    *,
    texture_scale: float,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    import cv2

    height, width = floor_mask.shape
    ys, xs = np.nonzero(floor_mask)
    if ys.size == 0:
        raise RuntimeError("Floor mask is empty.")

    y0 = max(0, int(ys.min()) - 2)
    y1 = min(height, int(ys.max()) + 3)
    x0 = max(0, int(xs.min()) - 2)
    x1 = min(width, int(xs.max()) + 3)

    local_mask = floor_mask[y0:y1, x0:x1]
    grid_x, grid_y = np.meshgrid(
        np.arange(x0, x1, dtype=np.float32),
        np.arange(y0, y1, dtype=np.float32),
    )

    plane_w, plane_h = plane_size
    destination = np.array(
        [
            [0.0, 0.0],
            [plane_w, 0.0],
            [plane_w, plane_h],
            [0.0, plane_h],
        ],
        dtype=np.float32,
    )
    image_to_plane = cv2.getPerspectiveTransform(quad.astype(np.float32), destination)

    a, b, c = image_to_plane[0]
    d, e, f = image_to_plane[1]
    g, h, i = image_to_plane[2]

    denom = g * grid_x + h * grid_y + i
    denom = np.where(np.abs(denom) < 1e-6, 1e-6, denom)
    num_u = a * grid_x + b * grid_y + c
    num_v = d * grid_x + e * grid_y + f

    u = num_u / denom
    v = num_v / denom

    du_dx = (a * denom - num_u * g) / (denom * denom)
    du_dy = (b * denom - num_u * h) / (denom * denom)
    dv_dx = (d * denom - num_v * g) / (denom * denom)
    dv_dy = (e * denom - num_v * h) / (denom * denom)

    tl, tr, br, bl = quad
    near_width = float(np.linalg.norm(br - bl))
    depth_extent = float(0.5 * (np.linalg.norm(bl - tl) + np.linalg.norm(br - tr)))
    target_tile_px = max(180.0, 420.0 * texture_scale)
    repeat_u = max(1.0, near_width / target_tile_px)
    repeat_v = max(1.0, depth_extent / target_tile_px)

    tile_h, tile_w = tile_bgr.shape[:2]
    tex_u = u * (repeat_u / plane_w) * tile_w
    tex_v = v * (repeat_v / plane_h) * tile_h
    tex_du_dx = du_dx * (repeat_u / plane_w) * tile_w
    tex_du_dy = du_dy * (repeat_u / plane_w) * tile_w
    tex_dv_dx = dv_dx * (repeat_v / plane_h) * tile_h
    tex_dv_dy = dv_dy * (repeat_v / plane_h) * tile_h

    rho_x = np.sqrt(tex_du_dx * tex_du_dx + tex_dv_dx * tex_dv_dx)
    rho_y = np.sqrt(tex_du_dy * tex_du_dy + tex_dv_dy * tex_dv_dy)
    rho = np.maximum(rho_x, rho_y)
    lod = np.clip(np.log2(np.maximum(rho, 1e-6)), 0.0, 32.0)

    pyramid = _texture_pyramid(tile_bgr)
    max_level = len(pyramid) - 1
    lod = np.clip(lod, 0.0, float(max_level))
    level0 = np.floor(lod).astype(np.int32)
    level1 = np.clip(level0 + 1, 0, max_level)
    blend = (lod - level0).astype(np.float32)

    sampled0 = np.zeros((y1 - y0, x1 - x0, 3), dtype=np.float32)
    sampled1 = np.zeros_like(sampled0)

    unique_levels = sorted(int(level) for level in np.unique(level0[local_mask]))
    required_levels = sorted(set(unique_levels + [int(level) for level in np.unique(level1[local_mask])]))

    for level in required_levels:
        image_level = pyramid[level]
        scale = 2**level
        map_x = _safe_mod(tex_u / scale, float(image_level.shape[1]))
        map_y = _safe_mod(tex_v / scale, float(image_level.shape[0]))
        remapped = cv2.remap(
            image_level,
            map_x.astype(np.float32),
            map_y.astype(np.float32),
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_WRAP,
        ).astype(np.float32)

        mask0 = local_mask & (level0 == level)
        if np.any(mask0):
            sampled0[mask0] = remapped[mask0]
        mask1 = local_mask & (level1 == level)
        if np.any(mask1):
            sampled1[mask1] = remapped[mask1]

    mixed = sampled0 * (1.0 - blend[:, :, None]) + sampled1 * blend[:, :, None]
    output = np.zeros((height, width, 3), dtype=np.uint8)
    output[y0:y1, x0:x1][local_mask] = np.clip(mixed[local_mask], 0.0, 255.0).astype(np.uint8)

    return output, {
        "plane_size": [float(plane_w), float(plane_h)],
        "repeat_u": float(repeat_u),
        "repeat_v": float(repeat_v),
        "lod_min": float(lod[local_mask].min()) if np.any(local_mask) else 0.0,
        "lod_max": float(lod[local_mask].max()) if np.any(local_mask) else 0.0,
        "bbox": [x0, y0, x1, y1],
    }


def render_floor(
    room_bgr: np.ndarray,
    floor_mask: np.ndarray,
    tile_bgr: np.ndarray,
    quad: np.ndarray,
    plane_size: Tuple[float, float],
    *,
    texture_scale: float = 1.0,
    edge_softness: float = 7.0,
) -> RenderResult:
    warped, sampling_debug = _render_periodic_plane(
        floor_mask,
        quad,
        plane_size,
        tile_bgr,
        texture_scale=texture_scale,
    )

    shading = _shading_field(room_bgr, floor_mask)
    shaded = np.clip(warped.astype(np.float32) * shading[:, :, None], 0.0, 255.0).astype(np.uint8)
    alpha = _alpha_mask(floor_mask, edge_softness=edge_softness)

    composite = (
        room_bgr.astype(np.float32) * (1.0 - alpha[:, :, None])
        + shaded.astype(np.float32) * alpha[:, :, None]
    )
    composite = np.clip(composite, 0.0, 255.0).astype(np.uint8)

    return RenderResult(
        warped_floor=shaded,
        composite=composite,
        alpha=alpha,
        debug={
            "shading_min": float(shading.min()),
            "shading_max": float(shading.max()),
            "edge_softness": float(edge_softness),
            **sampling_debug,
        },
    )
