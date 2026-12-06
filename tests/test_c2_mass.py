"""Checks C2's preprocessing and that MassRegressor loads a checkpoint and returns grams.

Uses a randomly initialized model saved in the same format as the training notebook,
so it runs without the real weights. Run: uv run --with torch --with torchvision python -m unittest tests/test_c2_mass.py
"""

import io
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from plate_check.c2_mass import INPUT_SIZE, MassRegressor, build_model, preprocess


def make_fake_photo(width=640, height=480) -> Image.Image:
    random_pixels = np.random.default_rng(0).integers(0, 255, (height, width, 3), dtype=np.uint8)
    return Image.fromarray(random_pixels)


class PreprocessTests(unittest.TestCase):
    def test_output_shape(self):
        tensor = preprocess(make_fake_photo())
        self.assertEqual(tuple(tensor.shape), (3, INPUT_SIZE, INPUT_SIZE))

    def test_wide_photo_is_padded_not_cropped(self):
        # 640 x 480 gets padded to 640 x 640, so the top and bottom strips are black padding.
        white_photo = Image.new("RGB", (640, 480), "white")
        tensor = preprocess(white_photo)
        black_after_normalizing = (0 - 0.485) / 0.229
        self.assertAlmostEqual(tensor[0, 0, INPUT_SIZE // 2].item(), black_after_normalizing, places=4)
        self.assertGreater(tensor[0, INPUT_SIZE // 2, INPUT_SIZE // 2].item(), 2.0)  # white in the middle


class MassRegressorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp_dir = tempfile.TemporaryDirectory()
        weights_path = Path(cls.temp_dir.name) / "fake_c2.pt"
        torch.manual_seed(0)
        torch.save({"model": build_model().state_dict(), "epoch": 1, "MU": 218.0, "SD": 163.0}, weights_path)
        cls.regressor = MassRegressor(weights_path, device="cpu")
        cls.photo = make_fake_photo()

    @classmethod
    def tearDownClass(cls):
        cls.temp_dir.cleanup()

    def test_returns_non_negative_grams(self):
        grams = self.regressor.predict(self.photo)
        self.assertIsInstance(grams, float)
        self.assertGreaterEqual(grams, 0.0)

    def test_same_answer_for_every_input_type(self):
        png_bytes = io.BytesIO()
        self.photo.save(png_bytes, format="PNG")

        from_pil = self.regressor.predict(self.photo)
        from_array = self.regressor.predict(np.array(self.photo))
        from_bytes = self.regressor.predict(png_bytes.getvalue())
        from_file_like = self.regressor.predict(io.BytesIO(png_bytes.getvalue()))

        for grams in (from_array, from_bytes, from_file_like):
            self.assertAlmostEqual(grams, from_pil, places=3)

    def test_missing_weights_gives_clear_error(self):
        with self.assertRaises(FileNotFoundError):
            MassRegressor("models/does_not_exist.pt")


if __name__ == "__main__":
    unittest.main()
