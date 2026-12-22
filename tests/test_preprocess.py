import unittest

import numpy as np

from src.features import FEATURE_NAMES, extract_features
from src.preprocess import histogram_equalize, normalize, preprocess_array


class TestPreprocess(unittest.TestCase):
    def test_output_shape_and_range(self):
        rng = np.random.default_rng(0)
        img = rng.integers(0, 256, (100, 80), dtype=np.uint8)
        out = preprocess_array(img, size=64)
        self.assertEqual(out.shape, (64, 64))
        self.assertEqual(out.dtype, np.float32)
        self.assertGreaterEqual(float(out.min()), 0.0)
        self.assertLessEqual(float(out.max()), 1.0)

    def test_rgb_input_becomes_grayscale(self):
        img = np.full((32, 32, 3), 128, dtype=np.uint8)
        out = preprocess_array(img, size=32)
        self.assertEqual(out.shape, (32, 32))

    def test_normalize_constant_image_is_zeros(self):
        out = normalize(np.full((8, 8), 200, dtype=np.uint8))
        self.assertTrue(np.all(out == 0))

    def test_histogram_equalize_spreads_values(self):
        img = np.array([[50, 50], [60, 200]], dtype=np.uint8)
        out = histogram_equalize(img)
        self.assertEqual(out.dtype, np.uint8)
        self.assertEqual(int(out.max()), 255)
        self.assertLess(int(out[0, 0]), int(out[1, 0]))

    def test_feature_vector_length_and_finiteness(self):
        rng = np.random.default_rng(1)
        img = rng.random((64, 64)).astype(np.float32)
        feats = extract_features(img)
        self.assertEqual(feats.shape, (len(FEATURE_NAMES),))
        self.assertTrue(np.all(np.isfinite(feats)))


if __name__ == "__main__":
    unittest.main()
