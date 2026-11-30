# TextCNN — from-scratch sentiment classification

TextCNN V1 uses trainable embeddings, parallel 1D convolutions (kernels 3, 4, 5), ReLU, masked global max pooling, dropout and a one-logit binary classifier. All weights are initialized locally; no pretrained embeddings or model weights are used. The architecture is inspired by Kim (2014), not copied from an external implementation.

## Trained versions

| Version | Architecture | Validation accuracy | Macro F1 |
| --- | --- | ---: | ---: |
| V1 (this directory) | Kernels 3/4/5, max pooling, Adam | 82.44% | 0.8244 |
| [V2](v2/) | Embedding dropout and AdamW | 82.95% | 0.8295 |
| [V3](v3/) | Kernels 2/3/4/5, masked max and mean pooling | 83.33% | 0.8330 |

All three runs use the same frozen dataset, train-only vocabulary, seed 42 and validation checkpoint criterion. V3 is the current local website model. Results and artifacts are stored under `results/textcnn/VERSION/` and `artifacts/textcnn/VERSION/`. Final group selection and held-out test evaluation are pending.

## Reproduce V1 from the repository root

Activate the approved Python 3.11 environment first. No additional libraries are needed.

```bash
python -m unittest discover -s tests -p test_data_pipeline.py -v
python -m unittest discover -s tests -p test_common_framework.py -v
python -m unittest discover -s tests -p test_textcnn.py -v
```

Optional one-epoch end-to-end check (uses the full training and validation splits; output is separate from V1):

```bash
python -m src.models.textcnn.train --run v1-smoke --epochs 1 --device cpu --threads 4
```

Reproduce the baseline with a fresh run name (the committed v1 output already exists):

```bash
python -m src.models.textcnn.train --run v1-repro --device cpu --threads 4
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

V2 and V3 have independent model code, config and training commands in their own directories. Do not run V1 under another version's name. Preserve all recorded experiments; use a fresh version or reproduction name. The local web application loads the committed V3 artifacts via the webapp predictor. Held-out evaluation remains pending. Review and document actual student contributions and AI assistance.

## Reference

Kim, Y. (2014). Convolutional neural networks for sentence classification. In *Proceedings of the 2014 Conference on Empirical Methods in Natural Language Processing (EMNLP)* (pp. 1746–1751). Association for Computational Linguistics. https://doi.org/10.3115/v1/D14-1181
