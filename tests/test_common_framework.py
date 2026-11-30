"""Basic integration checks; no training or dataset changes."""
import json
import unittest
from unittest.mock import patch

import numpy as np
import torch

from src.common import data_loader
from src.common.metrics import evaluate_predictions
from src.common.utils import get_device, set_seed


class CommonFrameworkTests(unittest.TestCase):
    def test_train_val_loader(self):
        with patch.object(data_loader, "_read", wraps=data_loader._read) as read:
            train, val = data_loader.load_train_val()
            self.assertEqual([c.args[0] for c in read.call_args_list], ["train.csv", "val.csv"])
        self.assertEqual((len(train), len(val)), (6279, 786))
        self.assertTrue(set(train.review_id).isdisjoint(val.review_id))

    def test_explicit_test_loader(self):
        test = data_loader.load_test()
        self.assertEqual(len(test), 786)
        self.assertEqual(list(test.columns), data_loader.SCHEMA)

    def test_seed_and_device(self):
        set_seed(42)
        a, b = np.random.rand(3), torch.rand(3)
        set_seed(42)
        np.testing.assert_array_equal(a, np.random.rand(3))
        self.assertTrue(torch.equal(b, torch.rand(3)))
        self.assertEqual(get_device("cpu").type, "cpu")
        self.assertIn(get_device().type, {"cpu", "cuda", "mps"})

    def test_metrics(self):
        result = evaluate_predictions(
            [0, 0, 1, 1], [0, 1, 0, 1], [.1, .8, .2, .9],
            ["books", "books", "dvd", "dvd"]
        )
        self.assertAlmostEqual(result["accuracy"], .5)
        self.assertAlmostEqual(result["macro_f1"], .5)
        self.assertAlmostEqual(result["roc_auc"], .75)
        self.assertEqual(result["confusion_matrix"], [[1, 1], [1, 1]])
        self.assertEqual(result["per_domain"]["books"]["n_samples"], 2)
        json.dumps(result, allow_nan=False)

    def test_metrics_edge_cases(self):
        self.assertIsNone(evaluate_predictions([0, 0], [0, 0], [.1, .2])["roc_auc"])
        for args in [([0, 1], [0]), ([0, 2], [0, 1]), ([0, 1], [0, 1], [0, 2])]:
            with self.assertRaises(ValueError):
                evaluate_predictions(*args)


if __name__ == "__main__":
    unittest.main()
