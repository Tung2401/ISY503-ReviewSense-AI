# Dataset verification

Run from the repository root before training:

```bash
python -m unittest discover -s tests -p test_data_pipeline.py -v
```

The seven checks verify independently pinned hashes, file inventory, schema/counts/labels, normalized exact-text and ID uniqueness, split manifest membership, audit consistency, and an optional local `reviews.csv`. No third-party packages are needed. The tests do not write to the dataset. A nonzero exit status means do not train: inspect the named file and restore the approved version with the maintainer. The inventory covers `data/raw/` and `data/processed/` only; always explicitly load the canonical files. Exact-text checks do not detect every near duplicate or semantic label error. Jupyter-generated .ipynb_checkpoints can cause inventory failures; remove or relocate only those generated copies, then rerun the checks.

## Shared model utilities

After installing the common ML dependencies, run:

```bash
python -m unittest discover -s tests -p test_common_framework.py -v
```

Five checks cover canonical loader paths, explicit test loading, seed/device behavior, known synthetic metrics and invalid metric inputs. They do not train models or modify the dataset. Run the dataset verification suite first.

## TextCNN and local application

Run after installing the shared dependencies:

```bash
python -m unittest discover -s tests -p test_textcnn.py -v
python -m unittest discover -s tests -p test_textcnn_v2.py -v
python -m unittest discover -s tests -p test_textcnn_v3.py -v
python -m unittest discover -s tests -p test_inference.py -v
```

The three architecture suites use synthetic data. The inference suite loads the committed V3 checkpoint and checks repeatability, invalid input and truncation. For the website install its dependencies first, then run:

```bash
python -m pip install -r webapp/requirements.txt
python -m unittest discover -s tests -p test_webapp.py -v
```

The web session test checks repeated analyses, reset and recovery. These checks do not establish sentiment accuracy or Workbench browser connectivity; verify the live demo separately. Each new model should have its own tests. Do not claim unexecuted tests passed.
