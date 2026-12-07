import base64
import io
import unittest
from threading import Lock
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
from fastapi.testclient import TestClient
from inference_server import CATALOG, app
from PIL import Image
from plate_check.segmentation import FOODSEG103_LABELS, SegmentationResult


class CalculateTests(unittest.TestCase):
    def setUp(self):
        # Test the HTTP contract without fetching checkpoints. The live smoke test
        # exercises the identical route with the real models.
        app.state.inference_lock = Lock()
        app.state.segmenter = Mock()
        app.state.regressor = Mock()
        app.state.regressor.predict.return_value = SimpleNamespace(grams=200.0)
        self.client = TestClient(app)
        self.addCleanup(self.client.close)
        buffer = io.BytesIO()
        Image.new("RGB", (6, 4)).save(buffer, "PNG")
        self.photo = {"image": base64.b64encode(buffer.getvalue()).decode()}

    def analyze(self, fractions):
        app.state.segmenter.segment.return_value = SegmentationResult(
            mask=np.zeros((4, 6), dtype=np.int64),
            area_fractions=fractions,
        )
        response = self.client.post("/calculate", json=self.photo)
        self.assertEqual(response.status_code, 200)
        return response.json()

    def test_area_allocation_and_per_item_units(self):
        out = self.analyze({"rice": 0.75, "egg": 0.25})
        self.assertEqual(sum(i["quantity"] for i in out["items"]), out["total_mass_g"])
        rice, egg = out["items"]
        self.assertEqual((rice["quantity"], egg["quantity"]), (150, 50))
        ref = out["catalog"]["rice"]["per_100g"]
        for field, nutrient in (
            ("kcal", "kcal"),
            ("protein", "protein_g"),
            ("carbs", "carbs_g"),
            ("fat", "fat_g"),
        ):
            self.assertAlmostEqual(rice[field], 1.5 * ref[nutrient])
        self.assertEqual(
            Image.open(io.BytesIO(base64.b64decode(out["overlay_png"]))).size, (6, 4)
        )
        self.assertEqual(app.state.regressor.predict.call_args.args[0].size, (6, 4))

    def test_no_food_and_unidentified_regions(self):
        self.assertEqual(self.analyze({})["items"], [])
        item = self.analyze({"other ingredients": 1.0})["items"][0]
        self.assertEqual(item["quantity"], 200)
        self.assertIsNone(item["kcal"])

    def test_catalog_covers_the_model_vocabulary(self):
        self.assertEqual(set(CATALOG), set(FOODSEG103_LABELS[1:]))
        for name, food in CATALOG.items():
            if name != "other ingredients":
                self.assertTrue(food.sources)
                self.assertIsNotNone(food.per_100g)

    def test_invalid_image_does_not_run_models(self):
        result = self.client.post("/calculate", json={"image": "SGVsbG8="})
        self.assertEqual(result.status_code, 422)
        app.state.segmenter.segment.assert_not_called()
        app.state.regressor.predict.assert_not_called()
