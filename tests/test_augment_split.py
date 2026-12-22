import unittest

import numpy as np

from src.augment import brightness, contrast, hflip, random_augment, rotate90
from src.split import stratified_split


class TestAugment(unittest.TestCase):
    def setUp(self):
        self.img = np.random.default_rng(0).random((64, 64)).astype(np.float32)

    def test_transforms_preserve_shape_and_range(self):
        rng = np.random.default_rng(3)
        for out in (hflip(self.img), rotate90(self.img),
                    brightness(self.img, 0.5), contrast(self.img, 2.0),
                    random_augment(self.img, rng)):
            self.assertEqual(out.shape, self.img.shape)
            self.assertGreaterEqual(float(out.min()), 0.0)
            self.assertLessEqual(float(out.max()), 1.0)

    def test_random_augment_is_seeded_deterministic(self):
        a = random_augment(self.img, np.random.default_rng(7))
        b = random_augment(self.img, np.random.default_rng(7))
        np.testing.assert_array_equal(a, b)


class TestSplit(unittest.TestCase):
    def test_stratified_no_leakage_full_coverage(self):
        labels = np.array([0] * 100 + [1] * 100)
        train, val, test = stratified_split(labels, seed=42)
        self.assertEqual(len(train) + len(val) + len(test), 200)
        combined = np.concatenate([train, val, test])
        self.assertEqual(len(np.unique(combined)), 200)  # no index twice
        for idx in (train, val, test):  # class balance preserved
            self.assertEqual(int((labels[idx] == 0).sum()),
                             int((labels[idx] == 1).sum()))

    def test_split_is_deterministic(self):
        labels = np.array([0] * 50 + [1] * 50)
        first = stratified_split(labels, seed=1)
        second = stratified_split(labels, seed=1)
        for a, b in zip(first, second):
            np.testing.assert_array_equal(a, b)


if __name__ == "__main__":
    unittest.main()
