# TextCNN V3 — multi-scale feature extraction

V3 is an independent experiment based on V2 (commit dcd48138c56914401b65c90939c8e0652539cc83). Earlier model implementations, configs, weights and results remain unchanged.

V2 achieved validation macro F1 0.8295 and Books accuracy 76.41%. V3 tests whether richer local and document-level features can improve validation performance:

- Add a width-2 convolution alongside widths 3, 4 and 5.
- Concatenate masked global max and mean features for every convolution. Both pooling operations exclude invalid padding windows; retain one partial window for reviews shorter than the kernel.
- Retain V2 embedding dropout 0.2, classifier dropout 0.5, AdamW, weight decay 0.01 and all other baseline settings.
- Classifier input increases from 300 to 800 features; expected trainable parameters: 2,740,401 with the full vocabulary. No pretrained weights or warm start.

## Recorded result

Validation accuracy: 83.33%; macro F1: 0.8330; ROC-AUC: 0.9044; validation loss: 0.4083; best epoch: 12. V3 is the best observed TextCNN version and powers the local demo. Books remains the weakest domain (77.44% accuracy), and the kitchen-domain accuracy decreased relative to V2. See [V3 results](../../../../results/textcnn/v3/). Small improvements from one seed do not establish stable superiority.

## Reproduce from the repository root

Use the existing approved environment and frozen dataset.

```bash
python -m unittest discover -s tests -p test_data_pipeline.py -v
python -m unittest discover -s tests -p test_textcnn_v3.py -v
python -m src.models.textcnn.v3.train --run v3-repro --device cpu --threads 4
```

Optional one-epoch check: `python -m src.models.textcnn.v3.train --run v3-smoke --epochs 1 --device cpu --threads 4`.

The committed v3 run already exists; use a fresh v3-prefixed run name. Configuration is local to this directory. Results go to results/textcnn/v3/; the best checkpoint, vocabulary and resolved config go to artifacts/textcnn/v3/. Existing runs cannot be overwritten and V3 only accepts v3 or v3-prefixed names. Only train and validation are loaded. Select checkpoints by validation macro F1. Compare validation metrics, loss, per-domain performance and training time with V2. The two feature changes are bundled; this experiment cannot isolate their individual effects without ablation.

Reference: Kim, Y. (2014). Convolutional neural networks for sentence classification. https://doi.org/10.3115/v1/D14-1181

Final group selection and held-out evaluation remain pending. Record actual student contributions and AI assistance.
