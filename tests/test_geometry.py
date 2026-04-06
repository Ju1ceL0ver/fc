from __future__ import annotations

import unittest

import numpy as np

from floor_replace.geometry import FloorGeometryEstimator
from floor_replace.render import canonicalize_texture


def _polygon_iou(shape: tuple[int, int], poly_a: np.ndarray, poly_b: np.ndarray) -> float:
    import cv2

    mask_a = np.zeros(shape, dtype=np.uint8)
    mask_b = np.zeros(shape, dtype=np.uint8)
    cv2.fillConvexPoly(mask_a, np.round(poly_a).astype(np.int32), 255)
    cv2.fillConvexPoly(mask_b, np.round(poly_b).astype(np.int32), 255)
    inter = np.logical_and(mask_a > 0, mask_b > 0).sum()
    union = np.logical_or(mask_a > 0, mask_b > 0).sum()
    return float(inter / union) if union else 0.0


class GeometryEstimatorTest(unittest.TestCase):
    def test_estimates_quad_for_simple_trapezoid_mask(self) -> None:
        import cv2

        image = np.zeros((480, 640, 3), dtype=np.uint8)
        expected_quad = np.array(
            [
                [170.0, 150.0],
                [470.0, 150.0],
                [600.0, 470.0],
                [40.0, 470.0],
            ],
            dtype=np.float32,
        )
        mask = np.zeros((480, 640), dtype=np.uint8)
        cv2.fillConvexPoly(mask, np.round(expected_quad).astype(np.int32), 255)

        estimate = FloorGeometryEstimator(max_image_side=640).estimate(
            image,
            mask > 0,
        )

        iou = _polygon_iou(mask.shape, expected_quad, estimate.quad)
        self.assertGreater(iou, 0.78)
        self.assertEqual(estimate.quad.shape, (4, 2))
        self.assertEqual(estimate.homography.shape, (3, 3))

    def test_canonicalize_texture_keeps_three_channels(self) -> None:
        texture = np.random.randint(0, 255, size=(300, 500, 3), dtype=np.uint8)
        tile = canonicalize_texture(texture)
        self.assertEqual(tile.ndim, 3)
        self.assertEqual(tile.shape[2], 3)

    def test_estimates_quad_when_floor_touches_image_border(self) -> None:
        import cv2

        image = np.zeros((480, 640, 3), dtype=np.uint8)
        mask = np.zeros((480, 640), dtype=np.uint8)
        cv2.rectangle(mask, (0, 220), (639, 479), 255, thickness=-1)

        estimate = FloorGeometryEstimator(max_image_side=640).estimate(
            image,
            mask > 0,
        )

        self.assertGreater(estimate.confidence, 0.6)
        self.assertGreater(estimate.quad[2, 1], estimate.quad[0, 1])
        self.assertGreater(estimate.quad[3, 1], estimate.quad[1, 1])

    def test_estimates_non_degenerate_quad_for_triangular_floor_mask(self) -> None:
        import cv2

        image = np.zeros((480, 640, 3), dtype=np.uint8)
        mask = np.zeros((480, 640), dtype=np.uint8)
        polygon = np.array([[320, 180], [0, 479], [639, 479]], dtype=np.int32)
        cv2.fillConvexPoly(mask, polygon, 255)

        estimate = FloorGeometryEstimator(max_image_side=640).estimate(
            image,
            mask > 0,
        )

        top_width = float(np.linalg.norm(estimate.quad[1] - estimate.quad[0]))
        self.assertGreater(top_width, 50.0)
        self.assertGreater(estimate.quad[2, 1], estimate.quad[0, 1])


if __name__ == "__main__":
    unittest.main()
