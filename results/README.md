# Experiment results

Store actual metrics, training curves, comparison tables and anonymized error analysis. Do not fabricate results. Record model version, split manifest hash and seed.

## Available experiments

| Version | Accuracy | Macro F1 | ROC-AUC | Best epoch |
| --- | ---: | ---: | ---: | ---: |
| [TextCNN V1](textcnn/v1/) | 82.44% | 0.8244 | 0.9008 | 17 |
| [TextCNN V2](textcnn/v2/) | 82.95% | 0.8295 | 0.9013 | 16 |
| [TextCNN V3](textcnn/v3/) | 83.33% | 0.8330 | 0.9044 | 12 |

These are validation results on 786 reviews, not held-out test performance. Store each new run in results/MODEL/VERSION/ with metrics.json, config.json, training_history.csv and plots. Preserve previous results. BiLSTM and third-model results, final comparison and test evaluation remain pending.
