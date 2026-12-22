import unittest

import numpy as np

from src.metrics import classification_metrics, confusion_matrix


class TestMetrics(unittest.TestCase):
    def test_hand_computed_multiclass(self):
        # cm rows=true: [[2,1,0],[0,2,1],[1,0,2]]; each class P=R=F1=2/3
        y_true = np.array([0, 0, 0, 1, 1, 1, 2, 2, 2])
        y_pred = np.array([0, 0, 1, 1, 1, 2, 2, 2, 0])
        m = classification_metrics(y_true, y_pred, labels=[0, 1, 2])
        self.assertEqual(m["confusion_matrix"],
                         [[2, 1, 0], [0, 2, 1], [1, 0, 2]])
        self.assertAlmostEqual(m["accuracy"], 6 / 9)
        for label in ("0", "1", "2"):
            self.assertAlmostEqual(m["per_class"][label]["precision"], 2 / 3)
            self.assertAlmostEqual(m["per_class"][label]["recall"], 2 / 3)
            self.assertAlmostEqual(m["per_class"][label]["f1"], 2 / 3)
            self.assertEqual(m["per_class"][label]["support"], 3)
        self.assertAlmostEqual(m["macro_f1"], 2 / 3)

    def test_perfect_and_zero_division(self):
        y = np.array([0, 1, 2, 3])
        self.assertEqual(classification_metrics(y, y)["accuracy"], 1.0)
        # Class 3 never predicted -> precision 0.0, no crash.
        m = classification_metrics(y, np.zeros(4, dtype=int), labels=[0, 1, 2, 3])
        self.assertEqual(m["per_class"]["3"]["precision"], 0.0)
        self.assertEqual(m["per_class"]["3"]["recall"], 0.0)

    def test_confusion_matrix_rows_are_true_labels(self):
        cm = confusion_matrix(np.array([0, 0, 1]), np.array([1, 1, 1]),
                              labels=[0, 1])
        np.testing.assert_array_equal(cm, [[0, 2], [0, 1]])


if __name__ == "__main__":
    unittest.main()
