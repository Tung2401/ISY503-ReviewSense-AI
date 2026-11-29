"""Read-only preflight for the frozen ReviewSense dataset (standard library)."""
import csv
import hashlib
import html
import json
import re
import unicodedata
import unittest
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed"
RAW = ROOT / "data" / "raw"
ARCHIVE = RAW / "domain_sentiment_data.tar.gz"
ARCHIVE_HASH = "e65d4dae3f223316a5db426b2c3f7f3667e9b165f03c024cb4875e11af4cd941"
# Independent pins from the approved dataset, not read from the mutable audit.
HASHES = {
    "train.csv": "ec8e4e04c88b47163449caf73f4014f02ec6237cc59bff3e14aa16c0d17dfcd1",
    "val.csv": "cdf5563aa1b9d8f1a7a341662b4cd3ec2c45e82b2435e92807e8d0cc4306db0b",
    "test.csv": "a8eadeabd35b3a94e8978334e2b1f22b3bba23994ab92e3b83096e49a43abf7d",
    "split_manifest.csv": "2246cc58240e3a3b17b6636861bd99628a69a54ed5e700a21d4d45fb4931b60a",
    "data_audit.json": "44aca22a8660d00e8d01a7dc644aeabf83b57d61be0e4b0f0346e1bd26e48c8c",
}
SPLITS = {"train": ("train.csv", 6279), "validation": ("val.csv", 786), "test": ("test.csv", 786)}
FIELDS = ["review_id", "review_text", "category", "label", "rating"]
DOMAINS = {"books", "dvd", "electronics", "kitchen_&_housewares"}


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def read_rows(path, fields):
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream, strict=True)
        if reader.fieldnames != fields:
            raise ValueError(f"Unexpected schema: {path.name}")
        return list(reader)


def normalized(text):
    return " ".join(unicodedata.normalize("NFC", html.unescape(text)).split()).casefold()


class FrozenDataTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = {
            name: read_rows(DATA / filename, FIELDS)
            for name, (filename, _) in SPLITS.items()
        }
        cls.audit = json.loads((DATA / "data_audit.json").read_text(encoding="utf-8"))
        cls.manifest = read_rows(DATA / "split_manifest.csv", ["review_id", "split"])

    def test_01_fingerprints(self):
        self.assertEqual(sha256(ARCHIVE), ARCHIVE_HASH, "Wrong original archive")
        for filename, expected in HASHES.items():
            with self.subTest(file=filename):
                self.assertEqual(sha256(DATA / filename), expected, f"Changed or wrong dataset: {filename}")

    def test_02_inventory(self):
        # reviews.csv is the one permitted local intermediate from prepare_data.py.
        allowed = set(HASHES) | {"README.md", "reviews.csv"}
        actual = {str(p.relative_to(DATA).as_posix()) for p in DATA.rglob("*") if p.is_file()}
        self.assertFalse(set(HASHES) - actual, "Required files missing")
        self.assertFalse(actual - allowed, f"Unexpected processed files: {sorted(actual - allowed)}")
        raw_files = {p.relative_to(RAW).as_posix() for p in RAW.rglob("*") if p.is_file()}
        self.assertFalse(raw_files - {"README.md", ARCHIVE.name}, f"Unexpected raw files: {sorted(raw_files - {'README.md', ARCHIVE.name})}")

    def test_03_schema_counts_labels(self):
        for split, (_, expected_count) in SPLITS.items():
            rows = self.rows[split]
            self.assertEqual(len(rows), expected_count, split)
            for row in rows:
                self.assertTrue(all(row.get(k) is not None for k in FIELDS))
                self.assertNotIn(None, row, "Extra CSV fields")
                self.assertIn(row["category"], DOMAINS)
                self.assertIn(row["label"], {"0", "1"})
                self.assertGreaterEqual(len(re.findall(r"\b\w+\b", row["review_text"])), 3)
                rating = float(row["rating"])
                self.assertIn(rating, {1.0, 2.0} if row["label"] == "0" else {4.0, 5.0})
                prefix = f"{row['category']}:{'positive' if row['label'] == '1' else 'negative'}:"
                self.assertTrue(row["review_id"].startswith(prefix))

    def test_04_no_exact_leakage(self):
        ids, texts = set(), set()
        for rows in self.rows.values():
            for row in rows:
                rid, key = row["review_id"], normalized(row["review_text"])
                self.assertTrue(rid not in ids, f"Duplicate review ID: {rid}")
                self.assertTrue(key not in texts, f"Duplicate normalized text at {rid}")
                ids.add(rid)
                texts.add(key)
        self.assertEqual(len(ids), 7851)
        self.assertEqual(len(texts), 7851)

    def test_05_manifest(self):
        expected = {row["review_id"]: split for split, rows in self.rows.items() for row in rows}
        observed = {row["review_id"]: row["split"] for row in self.manifest}
        self.assertEqual(len(self.manifest), 7851)
        self.assertEqual(len(observed), len(self.manifest), "Duplicate manifest IDs")
        self.assertTrue(observed == expected, "Manifest does not match frozen split membership")

    def test_06_audit_consistency(self):
        audit = self.audit
        self.assertEqual(audit["pipeline_version"], "1.1")
        self.assertEqual(audit["archive_sha256"], ARCHIVE_HASH)
        self.assertEqual(audit["manifest_sha256"], HASHES["split_manifest.csv"])
        self.assertEqual(audit["seed"], 42)
        self.assertEqual(audit["min_words"], 3)
        self.assertEqual(audit["raw_count"], 8000)
        self.assertEqual(audit["cleaned_count"], 7851)
        self.assertEqual(audit["dropped"], {"redundant_duplicate_rows": 148, "short_under_3_words": 1})
        self.assertEqual(audit["conflicting_duplicate_groups"], 0)
        for split, (filename, count) in SPLITS.items():
            info = audit["splits"][split]
            self.assertEqual(info["file"], filename)
            self.assertEqual(info["sha256"], HASHES[filename])
            self.assertEqual(info["count"], count)
            self.assertEqual(info["distribution"], dict(Counter(
                f"{row['category']}:{row['label']}" for row in self.rows[split]
            )))

    def test_07_optional_intermediate(self):
        path = DATA / "reviews.csv"
        if path.exists():
            rows = read_rows(path, FIELDS)
            expected = {row["review_id"]: row for split in self.rows.values() for row in split}
            observed = {row["review_id"]: row for row in rows}
            self.assertEqual(len(rows), 7851)
            self.assertEqual(len(observed), len(rows))
            self.assertTrue(observed == expected, "Local intermediate differs from frozen splits")


if __name__ == "__main__":
    unittest.main(verbosity=2)
