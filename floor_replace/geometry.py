from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Tuple

import numpy as np


@dataclass
class GeometryEstimate:
    quad: np.ndarray
    homography: np.ndarray
    plane_size: Tuple[float, float]
    confidence: float
    debug: Dict[str, Any]


def _line_from_points(p0: np.ndarray, p1: np.ndarray) -> np.ndarray:
    x0, y0 = float(p0[0]), float(p0[1])
    x1, y1 = float(p1[0]), float(p1[1])
    return np.array([y0 - y1, x1 - x0, x0 * y1 - x1 * y0], dtype=np.float32)


def _intersect_lines(line_a: np.ndarray, line_b: np.ndarray) -> np.ndarray:
    point = np.cross(line_a, line_b)
    if abs(point[2]) < 1e-6:
        raise RuntimeError("Degenerate line intersection during quadrilateral fit.")
    return (point[:2] / point[2]).astype(np.float32)


def _order_quad(points: np.ndarray) -> np.ndarray:
    points = np.asarray(points, dtype=np.float32)
    order = np.argsort(points[:, 1], kind="mergesort")
    top = points[order[:2]]
    bottom = points[order[2:]]
    top = top[np.argsort(top[:, 0], kind="mergesort")]
    bottom = bottom[np.argsort(bottom[:, 0], kind="mergesort")]
    return np.stack([top[0], top[1], bottom[1], bottom[0]], axis=0)


def _largest_component(mask: np.ndarray) -> np.ndarray:
    import cv2

    mask_u8 = mask.astype(np.uint8)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask_u8, connectivity=8)
    if num_labels <= 1:
        return mask.astype(bool)
    best = int(np.argmax(stats[1:, cv2.CC_STAT_AREA]) + 1)
    return labels == best


def _extract_contour(mask: np.ndarray) -> np.ndarray:
    import cv2

    mask_u8 = (mask.astype(np.uint8)) * 255
    contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        raise RuntimeError("Could not extract a floor contour from the mask.")
    contour = max(contours, key=cv2.contourArea)
    points = contour[:, 0, :].astype(np.float32)
    height, width = mask.shape

    extras = []
    bottom_x = np.where(mask[height - 1])[0]
    if bottom_x.size:
        extras.append(np.stack([bottom_x, np.full_like(bottom_x, height - 1)], axis=1))

    top_x = np.where(mask[0])[0]
    if top_x.size:
        extras.append(np.stack([top_x, np.zeros_like(top_x)], axis=1))

    cols = np.where(mask.any(axis=0))[0]
    if cols.size:
        top_y = np.argmax(mask[:, cols], axis=0)
        extras.append(np.stack([cols, top_y], axis=1))

    left_y = np.where(mask[:, 0])[0]
    if left_y.size:
        extras.append(np.stack([np.zeros_like(left_y), left_y], axis=1))

    right_y = np.where(mask[:, width - 1])[0]
    if right_y.size:
        extras.append(np.stack([np.full_like(right_y, width - 1), right_y], axis=1))

    if extras:
        border_points = np.concatenate(extras, axis=0).astype(np.float32)
        points = np.concatenate([points, border_points], axis=0)

    return points


def _extreme_corners(contour: np.ndarray, image_shape: Tuple[int, int]) -> np.ndarray:
    h, w = image_shape
    x_min, y_min = contour.min(axis=0)
    x_max, y_max = contour.max(axis=0)
    cx = float((x_min + x_max) * 0.5)

    y_bottom = np.quantile(contour[:, 1], 0.92)
    bottom_band = contour[contour[:, 1] >= y_bottom]
    if len(bottom_band) < 2:
        raise RuntimeError("Floor mask does not touch the lower part of the frame strongly enough.")

    top_band_limit = y_min + 0.42 * max(1.0, y_max - y_min)
    top_band = contour[contour[:, 1] <= top_band_limit]
    left_top_band = top_band[top_band[:, 0] <= cx]
    right_top_band = top_band[top_band[:, 0] >= cx]

    if len(left_top_band) == 0:
        left_top_band = contour[contour[:, 0] <= cx]
    if len(right_top_band) == 0:
        right_top_band = contour[contour[:, 0] >= cx]

    bottom_left = bottom_band[np.argmin(bottom_band[:, 0])]
    bottom_right = bottom_band[np.argmax(bottom_band[:, 0])]
    bottom_width = max(1.0, float(bottom_right[0] - bottom_left[0]))

    left_scores = left_top_band[:, 1] + 0.15 * (left_top_band[:, 0] / max(w - 1, 1))
    right_scores = right_top_band[:, 1] - 0.15 * (right_top_band[:, 0] / max(w - 1, 1))
    top_left = left_top_band[np.argmin(left_scores)]
    top_right = right_top_band[np.argmin(right_scores)]

    top_width = float(np.linalg.norm(top_left - top_right))
    if top_width < 0.08 * max(h, w):
        apex = contour[np.argmin(contour[:, 1])]
        depth_fraction = 0.12
        synthetic_top_left = apex + depth_fraction * (bottom_left - apex)
        synthetic_top_right = apex + depth_fraction * (bottom_right - apex)
        if np.linalg.norm(synthetic_top_left - synthetic_top_right) > 0.04 * bottom_width:
            return _order_quad(
                np.stack(
                    [synthetic_top_left, synthetic_top_right, bottom_right, bottom_left],
                    axis=0,
                )
            )

        hull = contour
        directions = np.array(
            [
                [-1.0, -1.0],
                [1.0, -1.0],
                [1.0, 1.0],
                [-1.0, 1.0],
            ],
            dtype=np.float32,
        )
        quad = []
        for direction in directions:
            scores = hull @ direction
            quad.append(hull[np.argmax(scores)])
        return _order_quad(np.asarray(quad, dtype=np.float32))

    return _order_quad(np.stack([top_left, top_right, bottom_right, bottom_left], axis=0))


def _fit_line(points: np.ndarray) -> np.ndarray:
    import cv2

    if len(points) < 2:
        raise RuntimeError("Not enough points to fit a line.")
    vx, vy, x0, y0 = cv2.fitLine(points.astype(np.float32), cv2.DIST_L2, 0, 0.01, 0.01)
    direction = np.array([float(vx[0]), float(vy[0])], dtype=np.float32)
    point = np.array([float(x0[0]), float(y0[0])], dtype=np.float32)
    p0 = point - direction * 4096.0
    p1 = point + direction * 4096.0
    return _line_from_points(p0, p1)


def _points_near_segment(points: np.ndarray, a: np.ndarray, b: np.ndarray, tolerance: float) -> np.ndarray:
    segment = b - a
    length_sq = float(np.dot(segment, segment))
    if length_sq < 1e-6:
        return points[:0]

    rel = points - a
    t = np.clip((rel @ segment) / length_sq, -0.2, 1.2)
    proj = a + t[:, None] * segment
    distances = np.linalg.norm(points - proj, axis=1)
    return points[distances <= tolerance]


def _refine_quad(contour: np.ndarray, quad: np.ndarray, image_shape: Tuple[int, int]) -> Tuple[np.ndarray, Dict[str, Any]]:
    h, w = image_shape
    tolerance = 0.035 * max(h, w)
    fitted_lines: List[np.ndarray] = []
    support_counts: List[int] = []

    for index in range(4):
        a = quad[index]
        b = quad[(index + 1) % 4]
        edge_points = _points_near_segment(contour, a, b, tolerance=tolerance)
        if len(edge_points) < 12:
            fitted_lines.append(_line_from_points(a, b))
            support_counts.append(int(len(edge_points)))
            continue
        fitted_lines.append(_fit_line(edge_points))
        support_counts.append(int(len(edge_points)))

    try:
        refined = np.stack(
            [
                _intersect_lines(fitted_lines[0], fitted_lines[3]),
                _intersect_lines(fitted_lines[0], fitted_lines[1]),
                _intersect_lines(fitted_lines[1], fitted_lines[2]),
                _intersect_lines(fitted_lines[2], fitted_lines[3]),
            ],
            axis=0,
        )
        return _order_quad(refined), {"support_counts": support_counts, "used_fallback_quad": False}
    except RuntimeError:
        return _order_quad(quad), {"support_counts": support_counts, "used_fallback_quad": True}


def _line_intersection_from_quad(quad: np.ndarray) -> Dict[str, List[float]]:
    try:
        left_vp = _intersect_lines(
            _line_from_points(quad[0], quad[1]),
            _line_from_points(quad[3], quad[2]),
        )
        right_vp = _intersect_lines(
            _line_from_points(quad[0], quad[3]),
            _line_from_points(quad[1], quad[2]),
        )
        return {
            "vp_width": [float(left_vp[0]), float(left_vp[1])],
            "vp_depth": [float(right_vp[0]), float(right_vp[1])],
        }
    except RuntimeError:
        return {}


def _estimate_plane_size(quad: np.ndarray) -> Tuple[float, float]:
    tl, tr, br, bl = quad
    top_width = max(float(np.linalg.norm(tr - tl)), 1.0)
    bottom_width = max(float(np.linalg.norm(br - bl)), 1.0)
    left_depth = max(float(np.linalg.norm(bl - tl)), 1.0)
    right_depth = max(float(np.linalg.norm(br - tr)), 1.0)

    width = np.sqrt(top_width * bottom_width)
    depth = 0.5 * (left_depth + right_depth)
    aspect = float(np.clip(width / max(depth, 1e-6), 0.5, 4.0))
    return aspect, 1.0


def _homography_for_quad(quad: np.ndarray, plane_size: Tuple[float, float]) -> np.ndarray:
    import cv2

    plane_w, plane_h = plane_size
    src = np.array(
        [
            [0.0, 0.0],
            [plane_w, 0.0],
            [plane_w, plane_h],
            [0.0, plane_h],
        ],
        dtype=np.float32,
    )
    return cv2.getPerspectiveTransform(src, quad.astype(np.float32))


class FloorGeometryEstimator:
    def __init__(self, *, max_image_side: int = 1600) -> None:
        self.max_image_side = max_image_side

    def estimate(
        self,
        image_bgr: np.ndarray,
        floor_mask: np.ndarray,
    ) -> GeometryEstimate:
        import cv2

        height, width = image_bgr.shape[:2]
        scale = min(1.0, self.max_image_side / max(height, width))
        if scale < 1.0:
            scaled_image = cv2.resize(image_bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            scaled_mask = cv2.resize(
                floor_mask.astype(np.uint8),
                None,
                fx=scale,
                fy=scale,
                interpolation=cv2.INTER_NEAREST,
            ).astype(bool)
        else:
            scaled_image = image_bgr
            scaled_mask = floor_mask

        scaled_mask = _largest_component(scaled_mask)
        if scaled_mask.mean() < 0.01:
            raise RuntimeError("Floor mask is too small for a stable geometry estimate.")

        contour = _extract_contour(scaled_mask)
        initial_quad = _extreme_corners(contour, scaled_image.shape[:2])
        refined_quad, refine_debug = _refine_quad(contour, initial_quad, scaled_image.shape[:2])
        quad = refined_quad / scale
        plane_size = _estimate_plane_size(quad)

        homography = _homography_for_quad(quad, plane_size)
        filled_mask = np.zeros((height, width), dtype=np.uint8)
        cv2.fillConvexPoly(filled_mask, np.round(quad).astype(np.int32), 255)
        overlap = float((filled_mask > 0)[floor_mask].mean()) if floor_mask.any() else 0.0
        confidence = float(min(1.0, 0.45 + 0.55 * overlap))

        return GeometryEstimate(
            quad=quad.astype(np.float32),
            homography=homography.astype(np.float32),
            plane_size=plane_size,
            confidence=confidence,
            debug={
                "scale": scale,
                "plane_size": [float(plane_size[0]), float(plane_size[1])],
                "initial_quad": initial_quad.tolist(),
                "refined_quad": refined_quad.tolist(),
                "vanishing_points": _line_intersection_from_quad(refined_quad),
                **refine_debug,
            },
        )
