"""TextCNN synthetic smoke tests. No dataset or pretrained weights are used."""
import unittest

import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader

from src.models.textcnn.v2.model import TextCNN
from src.models.textcnn.v2.preprocessing import PAD, UNK, build_vocab, encode, tokenize, make_dataset
from src.models.textcnn.v2.train import run_epoch, validation_metrics


class TextCNNV2SmokeTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        torch.set_num_threads(1)
        self.frame = pd.DataFrame({
            "review_text": ["not good", "very good product", "never buy it", "excellent product"],
            "label": [0, 1, 0, 1],
            "category": ["books", "books", "dvd", "dvd"],
        })
        self.vocab = build_vocab(self.frame["review_text"], 20)
        self.model = TextCNN(len(self.vocab), 8, [3, 4, 5], 4, 0.0)
        self.loader = DataLoader(make_dataset(self.frame, self.vocab, 8),
                                 batch_size=3, shuffle=False)

    def test_vocabulary_and_encoding(self):
        self.assertEqual(tokenize("I don't like it!"), ["i", "don't", "like", "it", "!"])
        self.assertEqual(self.vocab[PAD], 0)
        self.assertEqual(self.vocab[UNK], 1)
        self.assertEqual(encode("unseenword", self.vocab, 5), [1, 0, 0, 0, 0])
        self.assertEqual(len(encode("good " * 20, self.vocab, 5)), 5)
        self.assertEqual(self.vocab, build_vocab(reversed(self.frame["review_text"].tolist()), 20))

    def test_padding_and_shape(self):
        self.model.eval()
        a = torch.tensor([encode("not good", self.vocab, 8)])
        b = torch.tensor([encode("not good", self.vocab, 12)])
        with torch.no_grad():
            self.assertEqual(tuple(self.model(a).shape), (1,))
            torch.testing.assert_close(self.model(a), self.model(b))
            self.assertTrue(torch.isfinite(self.model(a)).all())

    def test_embedding_dropout(self):
        layer = self.model.embedding_dropout
        self.assertEqual(layer.p, 0.2)
        x = torch.ones(1000)
        self.model.train()
        self.assertTrue((layer(x) == 0).any())
        self.model.eval()
        torch.testing.assert_close(layer(x), x)

    def test_training_and_validation(self):
        device = torch.device("cpu")
        criterion = nn.BCEWithLogitsLoss()
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=.001, weight_decay=.01)
        original = self.model.classifier.weight.detach().clone()
        train_loss, train_acc, _ = run_epoch(self.model, self.loader, criterion,
                                              device, optimizer)
        self.assertGreater(train_loss, 0)
        self.assertTrue(0 <= train_acc <= 1)
        self.assertFalse(torch.equal(original, self.model.classifier.weight))
        before = self.model.classifier.weight.detach().clone()
        val_loss, metrics = validation_metrics(self.model, self.loader, criterion,
                                                device, self.frame, .5)
        self.assertGreater(val_loss, 0)
        self.assertEqual(metrics["n_samples"], 4)
        self.assertTrue(0 <= metrics["macro_f1"] <= 1)
        self.assertTrue(torch.equal(before, self.model.classifier.weight))


if __name__ == "__main__":
    unittest.main()
