"""Exercise multiple analyses in one Streamlit session with the actual V3 model."""
import unittest
from pathlib import Path

from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]


class WebAppTests(unittest.TestCase):
    def test_repeated_analysis_clear_and_recovery(self):
        at = AppTest.from_file(str(ROOT / "webapp/app.py"), default_timeout=30).run()
        self.assertFalse(at.exception)
        reviews = ["Excellent quality and easy to use.",
                   "A complete waste of money. It broke immediately.",
                   "I enjoyed using this product."]
        for review in reviews:
            at.text_area(key="review_text").set_value(review).run()
            self.assertFalse(at.exception)
            self.assertIsNone(at.session_state["prediction"])
            at.button(key="analyse").click().run()
            self.assertFalse(at.exception)
            result = at.session_state["prediction"]
            self.assertIsNotNone(result)
            self.assertAlmostEqual(result["positive_score"] + result["negative_score"], 1)
            self.assertEqual(result["label"], int(result["positive_score"] >= result["threshold"]))
        # Repeat the same input, then reset and recover from an invalid submission.
        at.button(key="analyse").click().run()
        self.assertFalse(at.exception)
        self.assertIsNotNone(at.session_state["prediction"])
        at.button(key="clear").click().run()
        self.assertFalse(at.exception)
        self.assertEqual(at.text_area(key="review_text").value, "")
        self.assertIsNone(at.session_state["prediction"])
        at.button(key="analyse").click().run()
        self.assertIsNone(at.session_state["prediction"])
        self.assertTrue(at.session_state["prediction_error"])
        at.text_area(key="review_text").set_value(reviews[0]).run()
        at.button(key="analyse").click().run()
        self.assertFalse(at.exception)
        self.assertIsNotNone(at.session_state["prediction"])
        self.assertIsNone(at.session_state["prediction_error"])


if __name__ == "__main__":
    unittest.main()
