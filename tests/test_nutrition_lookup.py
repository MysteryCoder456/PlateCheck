"""Regression checks for the FoodSeg103 nutrition table used by the server and notebook."""

import json
import math
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LABELS = ROOT / "src/plate_check/segmentation/foodseg103_labels.json"
NUTRITION = ROOT / "server/src/inference_server/foodseg103_nutrition.json"
NUTRIENTS = ("kcal", "protein", "carbs", "fat")


class NutritionLookupTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.foods = json.loads(NUTRITION.read_text(encoding="utf-8"))["foods"]

    def test_all_c1_labels_are_represented(self):
        labels = json.loads(LABELS.read_text(encoding="utf-8"))
        self.assertEqual(len(self.foods), 104)
        self.assertEqual(set(self.foods), set(labels))
        self.assertEqual(
            {label for label, profile in self.foods.items() if profile is None},
            {"background", "other ingredients"},
        )

    def test_mapped_foods_have_nutrients_and_sources(self):
        for label, profile in self.foods.items():
            if profile is None:
                continue
            with self.subTest(label=label):
                for key in NUTRIENTS:
                    value = profile[key]
                    self.assertIn(type(value), (int, float))
                    self.assertTrue(math.isfinite(value))
                    self.assertGreaterEqual(value, 0)
                self.assertTrue(profile["sources"])
                for source in profile["sources"]:
                    self.assertIs(type(source["fdc_id"]), int)
                    self.assertGreater(source["fdc_id"], 0)
                    self.assertTrue(source["description"].strip())

    def test_reference_foods_per_100g(self):
        for label, fdc_id, expected in (
            ("rice", 168878, (130, 2.69, 28.2, 0.28)),
            ("shrimp", 175180, (99, 24.0, 0.2, 0.28)),
            ("crab", 174205, (83, 17.9, 0.0, 0.74)),
        ):
            with self.subTest(label=label):
                profile = self.foods[label]
                self.assertEqual(
                    [row["fdc_id"] for row in profile["sources"]], [fdc_id]
                )
                self.assertEqual(tuple(profile[key] for key in NUTRIENTS), expected)


if __name__ == "__main__":
    unittest.main()
