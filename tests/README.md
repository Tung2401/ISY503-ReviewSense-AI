# Dataset verification

Run from the repository root before training:

```bash
python -m unittest discover -s tests -p test_data_pipeline.py -v
```

The seven checks verify independently pinned hashes, file inventory, schema/counts/labels, normalized exact-text and ID uniqueness, split manifest membership, audit consistency, and an optional local `reviews.csv`. No third-party packages are needed. The tests do not write to the dataset. A nonzero exit status means do not train: inspect the named file and restore the approved version with the maintainer. The inventory covers `data/raw/` and `data/processed/` only; always explicitly load the canonical files. Exact-text checks do not detect every near duplicate or semantic label error. Model integration tests will be added when model adapters exist.

## Shared model utilities

After installing the common ML dependencies, run:

```bash
python -m unittest discover -s tests -p test_common_framework.py -v
```

Five checks cover canonical loader paths, explicit test loading, seed/device behavior, known synthetic metrics and invalid metric inputs. They do not train models or modify the dataset. Run the dataset verification suite first.
