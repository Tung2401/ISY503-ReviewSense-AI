# ReviewSense AI

**Amazon Product Review Sentiment Analysis | ISY503 Intelligent Systems**

ReviewSense AI is a collaborative NLP project that compares three neural network approaches to binary sentiment classification on Amazon product reviews. The application currently uses TextCNN V3 and will use the final selected model that classifies English review text as positive or negative.

## Objectives

- Train and compare three neural networks under a consistent evaluation protocol (TextCNN, BiLSTM and a third model, provisionally DistilBERT).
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
    G --> H[Final model selection]
    D --> J[Current TextCNN V3 local app]
    H --> I[Final web integration]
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

## Master notebook — fresh end-to-end training

[**ReviewSense_AI.ipynb**](ReviewSense_AI.ipynb) contains the current end-to-end notebook implementation. It rebuilds the dataset from the original archive, checks its fingerprints against the frozen group benchmark, trains TextCNN V1–V3 from random initialisation for up to 50 epochs each, and generates new validation metrics, training curves, confusion matrices, interactive predictions and a Streamlit application. The best validation macro F1 checkpoint is retained. Early stopping ends training after five consecutive epochs without an improvement in validation macro F1, so the actual number of completed epochs may differ across models. The older script-based experiments below are historical references only, not notebook inputs.

Use the approved Python 3.11 project kernel. Install the core environment first, then the optional notebook/web dependencies once:

```bash
python -m pip install -r requirements-eda.txt -r webapp/requirements.txt ipywidgets
python -m jupyterlab
```

Save the notebook at the repository root, select the project kernel, stop any old Streamlit process, then restart the kernel and run all cells. The defaults are `TRAIN_EPOCHS = 50` (maximum) and `EARLY_STOPPING_PATIENCE = 5`. Each execution has a unique run ID under `.cache/notebook_runs/RUN_ID/`, containing its newly rebuilt data, results, checkpoints and run summary. Do not delete this folder while the notebook or website is in use. No prior metrics or checkpoint are loaded. The notebook verifies all saved code-cell syntax before training, recomputes validation scores from the new checkpoints, and tests the generated Streamlit application using the selected current-run TextCNN.

After execution, save the notebook with its real cell outputs. Keep the current run's results, trained checkpoint, vocabulary, configuration and run_summary.json as evidence; share only authorized artifacts, not rebuilt review CSVs, private proxy configuration or credentials. Generated run folders are ignored by Git to avoid accidentally committing data or large checkpoints.

Start the website with `start_webapp()` in the manual-controls cell and open the displayed link. It uses the best current-run TextCNN candidate, selected on validation macro F1 with accuracy as a tie-breaker. Stop it with `stop_webapp()`. For Workbench, use the configured authenticated origin described in the [web application guide](webapp/README.md). Browser connectivity must be verified separately. The alternative group models and final group model selection remain pending; `RUN_FINAL_TEST = False` preserves the held-out set until the group has locked its decision. The notebook must be executed in the target environment to establish the new results.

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

Use the frozen split files below. The exact source archive and five frozen files are currently tracked in the restricted repository. Obtain verified copies from the team if they are unavailable. Redistribution permission still needs confirmation; do not publish the repository or dataset without authorization. Do not independently clean or resplit these files.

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

All seven checks must pass. The suite compares the original archive and five approved files against independently pinned SHA-256 fingerprints, checks schema, counts, rating/label agreement, split membership, duplicate text and audit consistency, and rejects unexpected files under `data/raw/` and `data/processed/`. The optional generated `reviews.csv` is permitted only if it agrees with the frozen splits. Jupyter may create .ipynb_checkpoints inside data folders; remove or relocate those generated copies only, then rerun the checks. Do not bypass a failure or regenerate splits independently; contact the data maintainer and restore the approved version. Model code should explicitly load `train.csv` and `val.csv` rather than discover data via wildcards; reserve `test.csv` for final evaluation. See [test instructions](tests/README.md).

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
| TextCNN (V1–V3 trained) | Convolutional neural network | [src/models/textcnn](src/models/textcnn/) |
| BiLSTM (pending) | Bidirectional recurrent neural network | [src/models/bilstm](src/models/bilstm/) |
| DistilBERT (provisional; pending approval) | Base transformer fine-tuning if permitted; otherwise agree on a from-scratch model | [src/models/distilbert](src/models/distilbert/) |

All model developers use the same frozen review IDs and splits. Fit learned tokenizers/vocabularies on training only; architecture-specific encoding, padding and batching are permitted. Tune and select models using validation macro F1, with accuracy and deployment cost as secondary criteria. Keep test data out of training, tuning and model selection. Record real metrics, training settings, model artifacts and limitations.

### Shared model utilities

Follow the [model development guide](docs/MODEL_DEVELOPMENT.md) for the common loader, seed/device utilities, evaluation metrics and output conventions. Before development, run the existing dataset preflight and `python -m unittest discover -s tests -p test_common_framework.py -v` in the approved environment. Individual members implement their own architectures and training loops.

### TextCNN validation performance

| Version | Accuracy | Macro F1 | ROC-AUC | Validation loss |
| --- | ---: | ---: | ---: | ---: |
| [V1](results/textcnn/v1/) | 82.44% | 0.8244 | 0.9008 | 0.4490 |
| [V2](results/textcnn/v2/) | 82.95% | 0.8295 | 0.9013 | 0.4139 |
| [V3](results/textcnn/v3/) | 83.33% | 0.8330 | 0.9044 | 0.4083 |

V3 is the current TextCNN choice, not the final winner across the three group models. Each experiment has one seed; small differences are not evidence of stable improvement. All were trained from scratch. Preserve earlier source/configuration, results and weights; create an independent version folder for new experiments. The other members should pull main and create their own feature branches, then follow the model development guide.

## Local application

After installing the shared environment, install Streamlit once:

```bash
python -m pip install -r webapp/requirements.txt
python run_web.py
```

Open the printed local URL (or the authenticated Workbench proxy URL if configured). No retraining or public hosting is required. Enter a review, analyse it, then edit or clear it for another prediction. See [web application guide](webapp/README.md) for setup and tests. The app currently uses the committed V3 weights, vocabulary and configuration. Model scores are not calibrated probabilities of correctness.

## Repository layout

```text
configs/          Shared experiment configuration
data/             Source archive and prepared splits
src/common/       Shared preparation and utilities
src/models/       Independent model workspaces
artifacts/        Versioned model weights and preprocessing artifacts
results/          Experiment reports and figures
notebooks/        Read-only exploratory analysis
webapp/           Local Streamlit UI and inference adapter
run_web.py        One-command local application launcher
tests/            Verification and integration tests
docs/             Protocols, project plan and contribution log
```

## Evaluation and responsible AI

Report accuracy, per-class precision/recall, macro F1, confusion matrices and per-domain performance using a consistent protocol. Investigate rating-derived label bias, linguistic variation, misleading predictions and privacy risks. The binary classifier is not a reliable measure of every ambiguous, neutral or sarcastic statement.

## Collaboration

Use feature branches and reviewed pull requests. Document actual work in [Contributions](docs/CONTRIBUTIONS.md). See the [Project plan](docs/PROJECT_PLAN.md) for proposed responsibilities and assessment requirements. Never commit credentials, machine-specific proxy configuration, virtual environments, arbitrary raw data or large model checkpoints. The three small TextCNN best checkpoints are already tracked in the restricted repository; future artifact sharing must follow the documented policy.

## Implementation status

Shared data preparation, integrity checks, EDA and common utilities are implemented. TextCNN V1–V3 training, validation results, checkpoints and a local V3 inference application are available. BiLSTM and the third model remain to be developed; pretrained fine-tuning is provisional pending facilitator approval. Final cross-model selection, held-out evaluation, independent challenge tests, final integration and contribution reports remain outstanding. Each member must verify the environment and application on their own machine.

## Reference

Blitzer, J., Dredze, M., & Pereira, F. (2007). Biographies, Bollywood, boom-boxes and blenders: Domain adaptation for sentiment classification. In *Proceedings of the 45th Annual Meeting of the Association of Computational Linguistics* (pp. 440–447). https://aclanthology.org/P07-1056/

Kim, Y. (2014). Convolutional neural networks for sentence classification. In *Proceedings of EMNLP 2014* (pp. 1746–1751). https://doi.org/10.3115/v1/D14-1181
