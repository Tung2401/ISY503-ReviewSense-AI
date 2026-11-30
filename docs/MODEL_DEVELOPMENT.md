# Model development guide

Each member owns one model: TextCNN, BiLSTM or DistilBERT. Work in your own model directory and feature branch. The shared modules are intentionally small; architecture, tokenization, batching, training and tuning remain individual work.

## Start training development

From the repository root in the approved Python environment:

```bash
python -m unittest discover -s tests -p test_data_pipeline.py -v
python -m unittest discover -s tests -p test_common_framework.py -v
```

Both suites must pass. No dataset regeneration is needed. Then use the shared modules in your training script or notebook:

```python
from src.common.data_loader import load_train_val
from src.common.utils import set_seed, get_device
from src.common.metrics import evaluate_predictions

set_seed(42)
device = get_device()
train, val = load_train_val()
X_train, y_train = train["review_text"].tolist(), train["label"].to_numpy()
X_val, y_val = val["review_text"].tolist(), val["label"].to_numpy()
```

Fit any learned tokenizer/vocabulary on training only. Keep prediction order aligned with validation rows (do not shuffle validation batches unless restoring order). Use review text only as the input; rating, category and IDs are metadata. Use each model's appropriate tokenization, padding and batching. The loader checks paths, schema, counts and labels, not hashes; the existing dataset tests provide full fingerprint verification.

## Evaluate and select

After training, collect validation predictions and positive-class scores in original validation order:

```python
# val_predictions and val_positive_scores come from your trained model.
metrics = evaluate_predictions(
    y_val, val_predictions, val_positive_scores,
    categories=val["category"].tolist(),
)
```

Use 0 for negative and 1 for positive. For a two-logit classifier, class-1 softmax scores are the positive scores; for a single-logit classifier use sigmoid scores. Use a 0.5 decision threshold by default (or document a threshold tuned on validation only). Model scores need not be calibrated probabilities. Select the checkpoint and compare models on validation macro F1; use accuracy and deployment cost as secondary criteria. ROC-AUC uses continuous class-1 scores; it is null when unavailable. Confusion matrix rows are true labels and columns are predictions in order [0, 1]. Macro averages include both classes, with undefined precision/recall set to zero.

Keep the test set out of training and model selection. After decisions are locked, use the explicit load_test() function for final evaluation. Record test results separately. Do not tune again on the test results.

## Output conventions

Use the following paths for the chosen model run (replace MODEL with textcnn, bilstm or distilbert). Keep other experiment runs in separate subdirectories if needed.

| Path | Contents |
| --- | --- |
| results/MODEL/metrics.json | model name, split (validation), dataset manifest SHA-256, metrics returned by evaluate_predictions |
| results/MODEL/test_metrics.json | final held-out metrics after selection |
| results/MODEL/training_history.csv | epoch, train_loss, val_loss, train_accuracy, val_accuracy (or document unavailable values) |
| results/MODEL/config.json | actual hyperparameters, seed, device, package versions |
| results/MODEL/confusion_matrix.png | labelled confusion matrix from real predictions |
| artifacts/MODEL/ | saved weights and tokenizer/vocabulary/config needed for inference |
| src/models/MODEL/README.md | architecture, training command, decisions, references and limitations |

The metrics object can be saved directly using Python json.dumps; wrap it with model name, split and manifest fingerprint. Do not commit large weights directly; document a permitted retrieval route for the final model. Record actual contributions and any AI assistance truthfully. No invented scores. The web inference adapter will be agreed once real models exist.
