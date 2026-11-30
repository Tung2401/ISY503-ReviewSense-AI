# Model development guide

Each member owns one neural-network model. TextCNN V1–V3 are trained; BiLSTM and the third model remain pending. DistilBERT is provisional and pretrained fine-tuning requires facilitator confirmation; otherwise agree on a from-scratch alternative. Work in your own model directory and feature branch. The shared modules are intentionally small; architecture, tokenization, batching, training and tuning remain individual work.

## Start training development

From the repository root in the approved Python environment:

```bash
python -m unittest discover -s tests -p test_data_pipeline.py -v
python -m unittest discover -s tests -p test_common_framework.py -v
```

Both suites must pass. No dataset regeneration is needed. Start from the latest main and create a separate feature branch for your model. Then use the shared modules in your training script or notebook:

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

Use versioned paths for every experiment (MODEL is the model name and VERSION is v1, v2, etc.). Keep earlier implementation and outputs unchanged. TextCNN V1 retains its original source/config paths; V2 and V3 have independent source/config folders.

| Path | Contents |
| --- | --- |
| results/MODEL/VERSION/metrics.json | model name, split (validation), dataset manifest SHA-256, metrics returned by evaluate_predictions |
| results/MODEL/VERSION/test_metrics.json | final held-out metrics after selection |
| results/MODEL/VERSION/training_history.csv | epoch, train_loss, val_loss, train_accuracy, val_accuracy (or document unavailable values) |
| results/MODEL/VERSION/config.json | actual hyperparameters, seed, device, package versions |
| results/MODEL/VERSION/confusion_matrix.png | labelled confusion matrix from real predictions |
| artifacts/MODEL/VERSION/ | saved weights and tokenizer/vocabulary/config needed for inference |
| src/models/MODEL/VERSION/README.md | architecture, training command, decisions, references and limitations |

The metrics object can be saved directly using Python json.dumps; wrap it with model name, split and manifest fingerprint. Do not commit large weights directly; document a permitted retrieval route. The small TextCNN best checkpoints for V1–V3 are already tracked in the restricted repository. Record actual contributions and any AI assistance truthfully. No invented scores. The current local web adapter loads TextCNN V3. Other models need their own inference adapter with consistent 0/1 labels and class-1 scores; integrate only after model selection. See [TextCNN implementation](../src/models/textcnn/README.md) and [web guide](../webapp/README.md).
