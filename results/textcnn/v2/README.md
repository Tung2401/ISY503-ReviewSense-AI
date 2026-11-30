# TextCNN V2 results

Completed regularised TextCNN experiment on the frozen validation split (786 reviews, seed 42).

| Metric | Value |
| --- | ---: |
| Accuracy | 82.95% |
| Macro F1 | 0.8295 |
| ROC-AUC | 0.9013 |
| Validation loss | 0.4139 |
| Best epoch | 16 |
| Training time | 465.81 s |

See [metrics](metrics.json), [history](training_history.csv), [configuration](config.json), [loss curve](loss_curve.png), [performance curve](performance_curve.png) and [confusion matrix](confusion_matrix.png). The matching checkpoint is in artifacts/textcnn/v2/. Preserve these outputs; use a separate reproduction run name. These are not held-out test results.
