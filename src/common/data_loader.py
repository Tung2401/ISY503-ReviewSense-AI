"""Read the frozen splits without changing or regenerating the dataset."""
from pathlib import Path

import pandas as pd

DATA_DIR = Path(__file__).resolve().parents[2] / "data" / "processed"
SCHEMA = ["review_id", "review_text", "category", "label", "rating"]


def _read(filename, count):
    frame = pd.read_csv(DATA_DIR / filename, keep_default_na=False)
    if list(frame.columns) != SCHEMA or len(frame) != count:
        raise ValueError(f"Unexpected schema or row count in {filename}. Run the dataset tests.")
    if not frame["label"].isin([0, 1]).all():
        raise ValueError(f"Invalid labels in {filename}. Run the dataset tests.")
    return frame


def load_train_val():
    """Return independent DataFrames; use review_text as X and label as y."""
    return _read("train.csv", 6279), _read("val.csv", 786)


def load_test():
    """Load only for final evaluation after model selection and tuning."""
    return _read("test.csv", 786)
