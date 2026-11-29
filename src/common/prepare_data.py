"""Prepare the fixed ISY503 dataset using Python's standard library only."""
import argparse
import csv
import hashlib
import html
import json
import re
import tarfile
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ARCHIVE_SHA256 = "e65d4dae3f223316a5db426b2c3f7f3667e9b165f03c024cb4875e11af4cd941"
DOMAINS = ("books", "dvd", "electronics", "kitchen_&_housewares")
LABELS = {"negative": 0, "positive": 1}
FIELDS = ["review_id", "review_text", "category", "label", "rating"]
SEED = 42
MIN_WORDS = 3
VERSION = "1.1"
SPLIT_FILES = {"train": "train.csv", "validation": "val.csv", "test": "test.csv"}

def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

def clean(text):
    return " ".join(unicodedata.normalize("NFC", html.unescape(text)).split())

def key(text):
    return clean(text).casefold()

def field(record, tag):
    matches = re.findall(rf"<{tag}>\s*(.*?)\s*</{tag}>", record, re.S)
    return matches[0] if len(matches) == 1 else ""

def read_archive(path):
    rows = []
    encodings = {}
    with tarfile.open(path, "r:gz") as archive:
        for domain in DOMAINS:
            for name, label in LABELS.items():
                member_path = f"sorted_data_acl/{domain}/{name}.review"
                member = archive.getmember(member_path)
                if not member.isfile():
                    raise ValueError(f"Expected regular file: {member_path}")
                raw = archive.extractfile(member).read()
                try:
                    text = raw.decode("utf-8")
                    encodings[member_path] = "utf-8"
                except UnicodeDecodeError:
                    text = raw.decode("cp1252")
                    encodings[member_path] = "cp1252"
                records = re.findall(r"<review>\s*(.*?)\s*</review>", text, re.S)
                if len(records) != 1000 or text.count("<review>") != len(records) or text.count("</review>") != len(records):
                    raise ValueError(f"Unexpected review structure/count in {member_path}")
                for i, record in enumerate(records, 1):
                    rows.append(dict(review_id=f"{domain}:{name}:{i:04d}",
                                     review_text=clean(field(record, "review_text")),
                                     category=domain, label=label,
                                     rating=field(record, "rating").strip()))
    return rows, encodings

def prepare(rows):
    groups = defaultdict(list)
    dropped = Counter()
    for row in rows:
        text = row["review_text"]
        if not text:
            dropped["empty"] += 1
        elif len(re.findall(r"\b\w+\b", text)) < MIN_WORDS:
            dropped["short_under_3_words"] += 1
        else:
            groups[key(text)].append(row)
    kept = []
    duplicate_groups = conflict_groups = 0
    for group in groups.values():
        duplicate_groups += len(group) > 1
        if len({r["label"] for r in group}) > 1:
            conflict_groups += 1
            dropped["conflicting_duplicate_rows"] += len(group)
        else:
            kept.append(min(group, key=lambda r: r["review_id"]))
            dropped["redundant_duplicate_rows"] += len(group) - 1
    return kept, dict(dropped), duplicate_groups, conflict_groups

def rank(row):
    return hashlib.sha256(f"{SEED}:{row['review_id']}".encode()).hexdigest()

def split_rows(rows):
    strata = defaultdict(list)
    for row in rows:
        strata[(row["category"], row["label"])].append(row)
    splits = {"train": [], "validation": [], "test": []}
    for stratum in sorted(strata):
        ordered = sorted(strata[stratum], key=rank)
        n = len(ordered)
        n_val = (n + 5) // 10
        n_test = (n + 5) // 10
        n_train = n - n_val - n_test
        splits["train"].extend(ordered[:n_train])
        splits["validation"].extend(ordered[n_train:n_train+n_val])
        splits["test"].extend(ordered[n_train+n_val:])
    return {name: sorted(items, key=rank) for name, items in splits.items()}

def distribution(rows):
    return dict(sorted(Counter(f"{r['category']}:{r['label']}" for r in rows).items()))

def write_csv(path, rows, fields):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)

def run(archive, output):
    sha = digest(archive)
    if sha != ARCHIVE_SHA256:
        raise ValueError(f"Archive checksum mismatch: {sha}; expected {ARCHIVE_SHA256}")
    raw, encodings = read_archive(archive)
    cleaned, dropped, dup_groups, conflict_groups = prepare(raw)
    splits = split_rows(cleaned)
    all_rows = [r for items in splits.values() for r in items]
    if len(all_rows) != len(cleaned) or len({r["review_id"] for r in all_rows}) != len(cleaned) or len({key(r["review_text"]) for r in all_rows}) != len(cleaned):
        raise RuntimeError("Split integrity check failed")
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "reviews.csv", sorted(cleaned, key=rank), FIELDS)
    manifest = []
    for name, items in splits.items():
        write_csv(output / SPLIT_FILES[name], items, FIELDS)
        manifest.extend({"review_id": r["review_id"], "split": name} for r in items)
    write_csv(output / "split_manifest.csv", manifest, ["review_id", "split"])
    audit = dict(pipeline_version=VERSION, archive_sha256=sha, seed=SEED,
                 target_ratios={"train": .8, "validation": .1, "test": .1},
                 min_words=MIN_WORDS, raw_count=len(raw), cleaned_count=len(cleaned),
                 dropped=dropped, duplicate_groups=dup_groups, conflicting_duplicate_groups=conflict_groups,
                 raw_distribution=distribution(raw), cleaned_distribution=distribution(cleaned),
                 rating_distribution=dict(sorted(Counter(f"{r['label']}:{r['rating']}" for r in raw).items())),
                 encodings=encodings,
                 splits={name: {"count": len(items), "file": SPLIT_FILES[name], "distribution": distribution(items),
                                "sha256": digest(output / SPLIT_FILES[name])} for name, items in splits.items()},
                 manifest_sha256=digest(output / "split_manifest.csv"))
    # Match the frozen JSON fingerprint on every OS, including Windows.
    (output / "data_audit.json").write_text(
        json.dumps(audit, indent=2, sort_keys=True) + "\n",
        encoding="utf-8", newline="\n"
    )
    print(f"Raw: {len(raw)} | Clean: {len(cleaned)} | Dropped: {sum(dropped.values())}")
    print(" | ".join(f"{name}: {len(items)}" for name, items in splits.items()))
    print(f"Manifest SHA-256: {audit['manifest_sha256']}")
    return audit

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=ROOT / "data/raw/domain_sentiment_data.tar.gz")
    parser.add_argument("--output", type=Path, default=ROOT / "data/processed")
    args = parser.parse_args()
    run(args.archive, args.output)
