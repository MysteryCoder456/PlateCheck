"""Opt-in test of the running API and the actual Streamlit upload/edit controls."""

import os
import unittest
from pathlib import Path

from streamlit.testing.v1 import AppTest


@unittest.skipUnless(
    os.getenv("PLATECHECK_TEST_PHOTO"),
    "Set PLATECHECK_TEST_PHOTO to a meal photo and start the API.",
)
class LiveMealTests(unittest.TestCase):
    def test_upload_edit_and_clear(self):
        photo = Path(os.environ["PLATECHECK_TEST_PHOTO"])
        app = AppTest.from_file(
            str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=150
        )
        app.run()
        mime = "image/png" if photo.suffix.lower() == ".png" else "image/jpeg"
        app.get("file_uploader")[0].upload(photo.name, photo.read_bytes(), mime).run()
        next(
            button for button in app.button if button.label == "Analyze photo"
        ).click().run()
        self.assertFalse(list(app.exception))
        prediction = app.session_state["result"]
        self.assertTrue(
            prediction["items"], "Choose a meal with at least one recognized food."
        )
        self.assertAlmostEqual(
            sum(i["quantity"] for i in prediction["items"]), prediction["total_mass_g"]
        )
        self.assertFalse(
            list(app.warning), "Use a fully mapped meal for this numeric smoke test."
        )
        energy = sum(item["kcal"] for item in prediction["items"])
        self.assertEqual(app.metric[0].value, f"{energy:.1f} kcal")
        first = prediction["items"][0]
        grams = app.number_input[0]
        grams.set_value(grams.value + 30).run()
        expected = (
            energy + 0.3 * prediction["catalog"][first["name"]]["per_100g"]["kcal"]
        )
        self.assertEqual(app.metric[0].value, f"{expected:.1f} kcal")
        app.get("file_uploader")[0].set_value(None).run()
        self.assertIsNone(app.session_state["result"])
