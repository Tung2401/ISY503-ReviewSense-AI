"""Train-only vocabulary and deterministic token encoding for TextCNN."""
import re
from collections import Counter

import torch
from torch.utils.data import TensorDataset

PAD = "<pad>"
UNK = "<unk>"
TOKEN_PATTERN = re.compile(r"\w+(?:'\w+)*|[^\w\s]", re.UNICODE)


def tokenize(text):
    # Keep negation, contractions and punctuation; no stop-word removal.
    return TOKEN_PATTERN.findall(text.lower().replace("’", "'"))


def build_vocab(texts, max_size=20000):
    if max_size < 2:
        raise ValueError("Vocabulary must include PAD and UNK")
    counts = Counter(token for text in texts for token in tokenize(text))
    # Stable tie breaking, independent of the ordering of training reviews.
    tokens = sorted(counts, key=lambda token: (-counts[token], token))
    return {token: index for index, token in enumerate(
        [PAD, UNK] + tokens[:max_size - 2]
    )}


def encode(text, vocab, max_length):
    ids = [vocab.get(token, vocab[UNK]) for token in tokenize(text)[:max_length]]
    if not ids:
        ids = [vocab[UNK]]
    return ids + [vocab[PAD]] * (max_length - len(ids))


def make_dataset(frame, vocab, max_length):
    ids = torch.tensor(
        [encode(text, vocab, max_length) for text in frame["review_text"]],
        dtype=torch.long,
    )
    labels = torch.tensor(frame["label"].to_numpy(), dtype=torch.float32)
    return TensorDataset(ids, labels)
