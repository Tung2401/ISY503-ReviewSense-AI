# TextCNN V3 results

Completed multi-scale, dual-pooling TextCNN experiment on the frozen validation split (786 reviews, seed 42).

| Metric | Value |
| --- | ---: |
| Accuracy | 83.33% |
| Macro F1 | 0.8330 |
| ROC-AUC | 0.9044 |
| Validation loss | 0.4083 |
| Best epoch | 12 |
| Training time | 455.02 s |

See [metrics](metrics.json), [history](training_history.csv), [configuration](config.json), [loss curve](loss_curve.png), [performance curve](performance_curve.png) and [confusion matrix](confusion_matrix.png). The matching checkpoint in artifacts/textcnn/v3/ is used by the local website. Preserve these outputs; use a separate reproduction run name. These are not held-out test results.
