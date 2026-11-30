# TextCNN — randomly initialized baseline

TextCNN V1 uses trainable embeddings, parallel 1D convolutions (kernels 3, 4, 5), ReLU, masked global max pooling, dropout and a one-logit binary classifier. All weights are initialized locally; no pretrained embeddings or model weights are used. The architecture is inspired by Kim (2014), not copied from an external implementation.

## Run from the repository root

Activate the approved Python 3.11 environment first. No additional libraries are needed.

```bash
python -m unittest discover -s tests -p test_data_pipeline.py -v
python -m unittest discover -s tests -p test_common_framework.py -v
python -m unittest discover -s tests -p test_textcnn.py -v
```

Optional one-epoch end-to-end check (uses the full training and validation splits; output is separate from V1):

```bash
python -m src.models.textcnn.train --run smoke --epochs 1 --device cpu --threads 4
```

Train the baseline:

```bash
python -m src.models.textcnn.train --run v1 --device cpu --threads 4
```

Choose the thread count for your VM; check `nproc`. Do not run concurrent training jobs on a small CPU instance. The default config is `configs/textcnn.yaml`. Training runs for at most 20 epochs with early stopping patience 3. The checkpoint with highest validation macro F1 is reloaded for final validation; ties retain the earlier checkpoint. Validation does not update model weights. The held-out test split is never loaded by this training program.

## Preprocessing and outputs

Lowercase and tokenize words, contractions and punctuation; build a maximum 20,000-token vocabulary on training only, reserve PAD=0 and UNK=1, truncate or right-pad to 256 tokens. Retain negation. Use review text only as input. Padding-only convolution windows are excluded from pooling, with one partially padded window retained for very short reviews.

Each run writes independent results to `results/textcnn/RUN/` and weights/vocabulary/config to `artifacts/textcnn/RUN/`. Existing run directories are not overwritten.

- `metrics.json`: actual best-checkpoint validation metrics, best epoch and split fingerprint
- `training_history.csv`: loss, accuracy, validation macro F1/ROC-AUC and epoch duration
- `config.json`: actual hyperparameters, device, environment and Git revision
- `loss_curve.png`, `performance_curve.png`, `confusion_matrix.png`: validation analysis
- `best_model.pt`, `vocab.json`, `config.json` in artifacts: required together for inference

Run names such as v2 and v3 keep experiments separate. Copy the baseline YAML to a new version-specific config, modify justified hyperparameters and pass `--config configs/textcnn_v2.yaml --run v2`. Compare validation results only. Keep the original V1 config and output. Test evaluation and website inference will be implemented after model selection. Do not commit weights, review text, or fabricated results. Review and document actual student contributions and AI assistance.

## Reference

Kim, Y. (2014). Convolutional neural networks for sentence classification. In *Proceedings of the 2014 Conference on Empirical Methods in Natural Language Processing (EMNLP)* (pp. 1746–1751). Association for Computational Linguistics. https://doi.org/10.3115/v1/D14-1181
