# TextCNN V2 — regularised model

Independent copy of the V1 implementation at commit 1b11d2658091d976633fda5f4b2f7d2e1188dcc3. V1 source, configuration, metrics and weights are preserved. This experiment tests a regularisation bundle motivated by the V1 training/validation gap and rising validation loss after epoch 10.

## Changes
- Elementwise embedding dropout: 0.2 (training only).
- AdamW instead of Adam; decoupled weight decay: 0.01.
- All other baseline hyperparameters, vocabulary rules, split, seed, threshold and checkpoint criterion remain unchanged. No pretrained weights and no warm start from V1.

## Run

Use the existing approved environment and frozen dataset. From the repository root:

```bash
python -m unittest discover -s tests -p test_data_pipeline.py -v
python -m unittest discover -s tests -p test_textcnn_v2.py -v
python -m src.models.textcnn.v2.train --run v2 --device cpu --threads 4
```

Optional one-epoch run: `python -m src.models.textcnn.v2.train --run v2-smoke --epochs 1 --device cpu --threads 4`.

Default configuration: config.yaml in this directory. The program only permits v2 or v2-prefixed run names and refuses to overwrite existing outputs (a documentation-only directory is allowed). Results are stored in results/textcnn/v2/ and weights, vocabulary and resolved config in artifacts/textcnn/v2/. Smoke runs have separate directories. Test data is not loaded. Compare V1 and V2 using validation macro F1, loss, AUC and per-domain performance. Because two regularisation changes are bundled, do not attribute any difference to one component alone.

Reference: Kim, Y. (2014). Convolutional neural networks for sentence classification. https://doi.org/10.3115/v1/D14-1181

Record actual student contributions and AI assistance. No V2 scores are claimed before training.
