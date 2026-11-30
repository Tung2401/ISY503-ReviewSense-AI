"""Check local inference against the committed V3 weights without reading any split."""
import unittest

import torch

from webapp.predictor import Predictor, MAX_CHARS


class InferenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.predictor = Predictor()

    def test_checkpoint_and_repeatability(self):
        p = self.predictor
        self.assertFalse(p.model.training)
        self.assertEqual(sum(x.numel() for x in p.model.parameters()), 2740401)
        a = p.predict("Excellent quality and easy to use.")
        b = p.predict("Excellent quality and easy to use.")
        self.assertEqual(a["positive_score"], b["positive_score"])
        self.assertAlmostEqual(a["positive_score"] + a["negative_score"], 1.0)
        self.assertEqual(a["label"], int(a["positive_score"] >= a["threshold"]))
        self.assertIn(a["sentiment"], ("Positive review", "Negative review"))

    def test_invalid_input(self):
        for text in ("", "   ", "!!!", "a" * (MAX_CHARS + 1)):
            with self.assertRaises(ValueError):
                self.predictor.predict(text)

    def test_truncation_and_padding(self):
        short = self.predictor.predict("very good")
        self.assertEqual(short["tokens_used"], 2)
        self.assertEqual(short["padding_tokens"], 254)
        long = self.predictor.predict("good " * 300)
        self.assertEqual(long["tokens_total"], 300)
        self.assertEqual(long["tokens_used"], 256)
        self.assertTrue(long["truncated"])
        self.assertEqual(long["padding_tokens"], 0)


if __name__ == "__main__":
    unittest.main()
