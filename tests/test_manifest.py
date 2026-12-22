import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from src.ingest import build_manifest, discover_layout, write_manifest

CLASSES = ("glioma", "meningioma", "notumor", "pituitary")


class TestManifest(unittest.TestCase):
    def _make_kaggle_layout(self, root: Path) -> None:
        for split in ("Training", "Testing"):
            for cls in CLASSES:
                (root / split / cls).mkdir(parents=True)
                for i in range(2):
                    img = np.full((16, 16), 100 + i, dtype=np.uint8)
                    Image.fromarray(img).save(root / split / cls / f"{cls}_{i}.jpg")

    def test_kaggle_layout_manifest(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._make_kaggle_layout(root)
            records = build_manifest(root)
            self.assertEqual(len(records), 16)
            self.assertTrue(all(r["status"] == "ok" for r in records))
            self.assertTrue(all(len(r["sha256"]) == 64 for r in records))
            self.assertEqual({r["split"] for r in records},
                             {"Training", "Testing"})
            # Sorted class names -> deterministic labels, same across splits.
            labels = {r["class_name"]: r["label"] for r in records}
            self.assertEqual(labels, {"glioma": 0, "meningioma": 1,
                                      "notumor": 2, "pituitary": 3})
            self.assertEqual(len(discover_layout(root)), 8)

    def test_corrupt_file_is_quarantined_not_fatal(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._make_kaggle_layout(root)
            (root / "Training" / "glioma" / "broken.jpg").write_bytes(b"not a jpg")
            records = build_manifest(root)
            broken = [r for r in records if r["path"].endswith("broken.jpg")]
            self.assertEqual(len(broken), 1)
            self.assertEqual(broken[0]["status"], "corrupt")
            self.assertEqual(sum(r["status"] == "ok" for r in records), 16)

    def test_flat_layout_still_supported(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for cls in ("a_class", "b_class"):
                (root / cls).mkdir()
                Image.fromarray(np.zeros((8, 8), np.uint8)).save(root / cls / "x.png")
            records = build_manifest(root)
            self.assertEqual({r["split"] for r in records}, {"unsplit"})

    def test_write_manifest_artifacts(self):
        with tempfile.TemporaryDirectory() as tmp:
            root, out = Path(tmp) / "data", Path(tmp) / "reports"
            self._make_kaggle_layout(root)
            csv_path, card_path = write_manifest(
                build_manifest(root), out, "unit_test", seed=42)
            self.assertTrue(csv_path.is_file())
            self.assertIn("manifest_sha256", card_path.read_text(encoding="utf-8"))
            self.assertIn("ok_counts_by_split_and_class",
                          card_path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
