from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import matplotlib
import numpy as np
from PIL import Image, ImageDraw

matplotlib.use("Agg")

from examples.leaf_classification.Augmentation import all_variants, balance, single_image
from examples.leaf_classification.Distribution import plot_distribution
from examples.leaf_classification.Transformation import process
from examples.leaf_classification.project_io import class_folders


class LeafProgramsTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.source = self.root / "leaves"
        for plant, label, count in (
            ("Apple", "Apple_healthy", 4), ("Apple", "Apple_scab", 2),
            ("Grape", "Grape_healthy", 3), ("Grape", "Grape_black_rot", 3),
        ):
            folder = self.source / plant / label
            folder.mkdir(parents=True)
            for i in range(count):
                image = Image.new("RGB", (37, 39), (10, 10, 10))
                ImageDraw.Draw(image).ellipse((3 + i, 5, 33, 34), fill=(30, 190, 60))
                image.save(folder / f"leaf_{i}.jpg")

    def test_distribution_for_each_plant(self):
        files = plot_distribution(self.source, self.root / "charts", show=False)
        self.assertEqual(len(files), 2)
        self.assertTrue(all(path.stat().st_size > 1000 for path in files))

    def test_augmentation_and_balancing(self):
        src = self.source / "Apple" / "Apple_scab" / "leaf_0.jpg"
        output = self.root / "single"
        rng = np.random.default_rng(42)
        single_image(src, output, rng, show=False)
        self.assertEqual(len(list(output.glob("leaf_0_*.png"))), 6)

        variants = self.root / "variants"
        self.assertEqual(all_variants(self.source, variants, rng), 72)
        self.assertEqual(len(list(variants.rglob("*.png"))), 72)

        balanced = self.root / "balanced"
        self.assertEqual(balance(self.source, balanced, rng), 2)
        sizes = {key: len(paths) for key, paths in class_folders(balanced).items()}
        self.assertEqual(sizes, {"Apple/Apple_healthy": 4, "Apple/Apple_scab": 4,
                                 "Grape/Grape_black_rot": 3, "Grape/Grape_healthy": 3})
        self.assertEqual(len(list(self.source.rglob("*.jpg"))), 12)
        with self.assertRaises(ValueError):
            balance(self.source, self.source / "generated", rng)

    def test_transforms_file_and_directory(self):
        src = self.source / "Apple" / "Apple_scab" / "leaf_0.jpg"
        self.assertEqual(process(src, self.root / "one", show=False), 1)
        self.assertEqual(len(list((self.root / "one").glob("*.png"))), 6)
        self.assertEqual(process(self.source, self.root / "many", show=False), 12)
        self.assertEqual(len(list((self.root / "many").rglob("*.png"))), 72)
        self.assertTrue((self.root / "many" / "Apple" / "Apple_scab" / "leaf_0_jpg_mask.png").exists())


if __name__ == "__main__":
    unittest.main()
