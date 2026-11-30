"""Local inference using the saved TextCNN V3 checkpoint; no training."""
import json
from pathlib import Path
from time import perf_counter

import torch

from src.common.prepare_data import clean
from src.models.textcnn.v3.model import TextCNN
from src.models.textcnn.v3.preprocessing import PAD, UNK, encode, tokenize

ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / "artifacts/textcnn/v3"
MAX_CHARS = 50000


class Predictor:
    def __init__(self, artifact_dir=ARTIFACTS):
        artifact_dir = Path(artifact_dir)
        self.config = json.loads((artifact_dir / "config.json").read_text(encoding="utf-8"))
        self.vocab = json.loads((artifact_dir / "vocab.json").read_text(encoding="utf-8"))
        c = self.config
        if c["model"] != "textcnn" or c["version"] != "v3" or c["pooling"] != "max_mean":
            raise ValueError("Expected TextCNN V3 artifacts")
        if (len(self.vocab) != c["actual_vocab_size"] or self.vocab.get(PAD) != 0
                or self.vocab.get(UNK) != 1
                or set(self.vocab.values()) != set(range(len(self.vocab)))):
            raise ValueError("Invalid or incompatible vocabulary")
        self.model = TextCNN(
            len(self.vocab), c["embedding_dim"], c["kernel_sizes"], c["filters"],
            c["dropout"], c["embedding_dropout"],
        )
        state = torch.load(artifact_dir / "best_model.pt", map_location="cpu", weights_only=True)
        self.model.load_state_dict(state, strict=True)
        self.model.eval()
        self.threshold = float(c["threshold"])
        if not 0 < self.threshold < 1 or c["max_length"] < max(c["kernel_sizes"]):
            raise ValueError("Invalid inference configuration")

    def predict(self, review):
        if not isinstance(review, str) or len(review) > MAX_CHARS:
            raise ValueError(f"Enter text with at most {MAX_CHARS:,} characters.")
        text = clean(review)
        tokens = tokenize(text)
        if not tokens or not any(ch.isalnum() for ch in text):
            raise ValueError("Enter a non-empty review containing words or numbers.")
        max_length = self.config["max_length"]
        used = tokens[:max_length]
        ids = torch.tensor([encode(text, self.vocab, max_length)], dtype=torch.long)
        start = perf_counter()
        with torch.inference_mode():
            logit = float(self.model(ids).item())
            positive = float(torch.sigmoid(torch.tensor(logit)).item())
        elapsed_ms = (perf_counter() - start) * 1000
        label = int(positive >= self.threshold)
        return {
            "model": "TextCNN V3",
            "label": label,
            "sentiment": "Positive review" if label else "Negative review",
            "positive_score": positive,
            "negative_score": 1 - positive,
            "predicted_class_score": positive if label else 1 - positive,
            "threshold": self.threshold,
            "logit": logit,
            "tokens_total": len(tokens),
            "tokens_used": len(used),
            "unknown_tokens": sum(t not in self.vocab for t in used),
            "padding_tokens": max_length - len(used),
            "truncated": len(tokens) > max_length,
            "inference_ms": elapsed_ms,
        }
