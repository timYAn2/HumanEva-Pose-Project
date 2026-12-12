import unittest

import cv2
import numpy as np

from matrix import enhance, filtered, fuse, global_map, motion, recolor


class MatrixTests(unittest.TestCase):
    def test_spatial(self):
        rng = np.random.default_rng(3)
        rgb = rng.integers(0, 256, (51, 75, 3), dtype=np.uint8)
        c = cv2.createCLAHE(2, (8, 8))
        self.assertIs(enhance(rgb, "original", c), rgb)
        for key in ("clahe", "glcae"):
            y = enhance(rgb, key, c)
            self.assertEqual(y.dtype, rgb.dtype)
            self.assertEqual(y.shape, rgb.shape)
            self.assertFalse(np.array_equal(y, rgb))
        lut = global_map(rgb[..., 0])
        self.assertTrue((lut[1:] >= lut[:-1]).all())
        for i in [0, 255]:
            const = np.full_like(rgb, i)
            np.testing.assert_array_equal(enhance(const, "glcae", c), const)

    def test_fusion_and_hue(self):
        x = np.random.default_rng(4).uniform(0, 255, (51, 77, 3)).astype("f")
        y = cv2.cvtColor(x, cv2.COLOR_RGB2GRAY)
        target = 255 - y
        z = recolor(x, y, target)
        np.testing.assert_allclose(
            cv2.cvtColor(z, cv2.COLOR_RGB2GRAY), target, atol=1e-4
        )
        np.testing.assert_allclose(fuse(x, z, np.ones_like(y)), x, atol=1e-4)
        np.testing.assert_allclose(fuse(x, z, np.zeros_like(y)), z, atol=1e-4)

    def test_no_gap_filling_or_cross_chunk_filtering(self):
        p = np.zeros((80, 1, 2))
        links = np.ones(79, bool)
        links[39] = False
        p[40:] = 100
        p[17] = np.nan
        p[18:40] = 20
        for method in ("butterworth", "savgol"):
            np.testing.assert_allclose(filtered(p, links, method, 60), p, atol=1e-8)

    def test_motion(self):
        gt = np.arange(20.0).reshape(10, 1, 2)
        keep = np.ones((10, 1), bool)
        links = np.ones(9, bool)
        links[4] = False
        m = motion(gt, gt, keep, links, 60)
        self.assertEqual((m["velocity_pairs"], m["accel_triples"]), (8, 6))
        self.assertEqual(
            (
                m["velocity_error_px_frame"],
                m["accel_error_px_frame2"],
                m["jitter_px_frame2"],
            ),
            (0, 0, 0),
        )
        pred = gt.copy()
        pred[:, 0, 0] += np.arange(10.0)
        self.assertAlmostEqual(
            motion(gt, pred, keep, links, 60)["velocity_error_px_frame"], 1.0
        )
