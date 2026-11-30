# ReviewSense AI

**Amazon Product Review Sentiment Analysis | ISY503 Intelligent Systems**

ReviewSense AI is a collaborative NLP project that compares three neural network approaches to binary sentiment classification on Amazon product reviews. The selected model will power an interactive application that classifies English review text as positive or negative.

## Objectives

- Train and compare TextCNN, BiLSTM and DistilBERT under a consistent evaluation protocol.
- Evaluate generalization on held-out reviews and independently designed challenge examples.
- Deploy a trained neural network through an accessible web interface.
- Document reproducibility, ethical considerations and individual contributions.

## Architecture

```mermaid
flowchart TD
    A[Original Amazon dataset] --> B[Shared data preparation]
    B --> C[Frozen train / validation / test splits]
    C --> D[TextCNN]
    C --> E[BiLSTM]
    C --> F[DistilBERT]
    D --> G[Common evaluation]
    E --> G
    F --> G
    G --> H[Selected model]
    H --> I[Web application]
```

## Dataset

The project uses the [Multi-Domain Sentiment Dataset](https://www.cs.jhu.edu/~mdredze/datasets/sentiment/index2.html), covering books, DVDs, electronics and kitchen products. Only the labelled positive and negative reviews are used.

| Split | Reviews | Approximate share |
| --- | ---: | ---: |
| Training | 6,279 | 80% |
| Validation | 786 | 10% |
| Test | 786 | 10% |
| Total | 7,851 | 100% |

Common preparation includes Unicode and whitespace normalization, HTML entity decoding, short/invalid review filtering, exact normalized-text deduplication and deterministic stratified splitting (seed 42). Negation, punctuation and spelling are retained for model-specific processing.

See [Data protocol](docs/DATA_PROTOCOL.md) and [Data audit](docs/DATA_AUDIT.md) for methodology, counts and SHA-256 fingerprints.

## Getting started

Use 64-bit Python 3.11.x and the pinned shared model dependencies. Clone the repository:

```bash
git clone https://github.com/Tung2401/ISY503-ReviewSense-AI.git
cd ISY503-ReviewSense-AI
```

Create an isolated Conda or virtual environment and select the appropriate CPU/CUDA/macOS PyTorch build before installing `requirements.txt`. Follow the [environment setup guide](docs/ENVIRONMENT.md) for platform-specific commands. Do not install into Conda base or silently change dependency versions.

After installing the correct PyTorch wheel:

```bash
python -m pip install -r requirements.txt
python -m pip check
python -m src.common.check_environment
```

The environment check verifies the pinned direct dependencies, reports accelerator availability and runs a synthetic neural-network forward pass without accessing the dataset or downloading weights. All checks must pass before training. The standard-library data pipeline and dataset tests can run independently of the ML dependencies.

### Shared training data

Use the frozen split files below. The maintainer generates these files once using the procedure below and commits the five approved files when redistribution is authorized. If they are not included in your clone, obtain the approved shared splits bundle from the team and extract it at the repository root. Do not independently clean or resplit these files.

```text
data/processed/
  train.csv
  val.csv
  test.csv
  split_manifest.csv
  data_audit.json
```

Each review row includes `review_id`, `review_text`, `category`, `label` and `rating`. The prediction input is review_text only. Labels are 0 (negative) and 1 (positive). Category and rating are audit metadata.

### Verify the frozen dataset (before every training run)

Run the read-only standard-library preflight from the repository root:

```bash
python -m unittest discover -s tests -p test_data_pipeline.py -v
```

All seven checks must pass. The suite compares the original archive and five approved files against independently pinned SHA-256 fingerprints, checks schema, counts, rating/label agreement, split membership, duplicate text and audit consistency, and rejects unexpected files under `data/raw/` and `data/processed/`. The optional generated `reviews.csv` is permitted only if it agrees with the frozen splits. Do not bypass a failure or regenerate splits independently; contact the data maintainer and restore the approved version. Model code should explicitly load `train.csv` and `val.csv` rather than discover data via wildcards; reserve `test.csv` for final evaluation. See [test instructions](tests/README.md).

### Exploratory data analysis (optional)

Install the separate EDA dependencies and open the notebook:

```bash
python -m pip install -r requirements-eda.txt
python -m jupyterlab
```

Open [notebooks/01_data_exploration.ipynb](notebooks/01_data_exploration.ipynb) and run all cells. The notebook requires the preflight to pass, uses training text only and aggregate audit metadata for held-out splits, and does not modify the dataset. See [notebook instructions](notebooks/README.md).

### Reproduce the data (maintainers and assessors)

This is optional for model developers who already have the frozen splits. Place the exact source archive at `data/raw/domain_sentiment_data.tar.gz` and run:

```bash
python -m src.common.prepare_data
```

The standard-library pipeline validates the original archive checksum and generates local CSVs, a split manifest and an audit report. It does not download data or require third-party libraries. Compare the generated fingerprints with the data audit before use. Commit only train.csv, val.csv, test.csv, split_manifest.csv and data_audit.json; reviews.csv is a local intermediate. The manifest and audit retain the logical split name `validation`.

Only share the original archive or frozen review CSVs in private Git if the dataset's redistribution terms and course requirements permit it. Otherwise use an authorized shared location or verified local copies. Raw reviewer metadata must not be used for prediction.

## Model development

| Model | Approach | Workspace |
| --- | --- | --- |
| TextCNN | Convolutional neural network | [src/models/textcnn](src/models/textcnn/) |
| BiLSTM | Bidirectional recurrent neural network | [src/models/bilstm](src/models/bilstm/) |
| DistilBERT | Fine-tuned pretrained transformer | [src/models/distilbert](src/models/distilbert/) |

All model developers use the same frozen review IDs and splits. Fit learned tokenizers/vocabularies on training only; architecture-specific encoding, padding and batching are permitted. Tune and select models using validation macro F1, with accuracy and deployment cost as secondary criteria. Keep test data out of training, tuning and model selection. Record real metrics, training settings, model artifacts and limitations.

### Shared model utilities

Follow the [model development guide](docs/MODEL_DEVELOPMENT.md) for the common loader, seed/device utilities, evaluation metrics and output conventions. Before development, run the existing dataset preflight and `python -m unittest discover -s tests -p test_common_framework.py -v` in the approved environment. Individual members implement their own architectures and training loops.

## Repository layout

```text
configs/          Shared experiment configuration
data/             Source archive and prepared splits
src/common/       Shared preparation and utilities
src/models/       Independent model workspaces
artifacts/        Local model weights and preprocessing artifacts
results/          Experiment reports and figures
notebooks/        Read-only exploratory analysis
webapp/           Shared application workspace
tests/            Verification and integration tests
docs/             Protocols, project plan and contribution log
```

## Evaluation and responsible AI

Report accuracy, per-class precision/recall, macro F1, confusion matrices and per-domain performance using a consistent protocol. Investigate rating-derived label bias, linguistic variation, misleading predictions and privacy risks. The binary classifier is not a reliable measure of every ambiguous, neutral or sarcastic statement.

## Collaboration

Use feature branches and reviewed pull requests. Document actual work in [Contributions](docs/CONTRIBUTIONS.md). See the [Project plan](docs/PROJECT_PLAN.md) for proposed responsibilities and assessment requirements. Never commit credentials, virtual environments, arbitrary raw data or large model checkpoints.

## Implementation status

Shared data preparation, frozen splits, data integrity checks, exploratory analysis and reference development environment and minimal shared model utilities are implemented; model workspaces and application workspace are initialized. Environment installation must be verified on each developer's machine. Model training, comparative results and web integration are not yet available. No accuracy claims are made before evaluation.

## Reference

Blitzer, J., Dredze, M., & Pereira, F. (2007). Biographies, Bollywood, boom-boxes and blenders: Domain adaptation for sentiment classification. In *Proceedings of the 45th Annual Meeting of the Association of Computational Linguistics* (pp. 440–447). https://aclanthology.org/P07-1056/
