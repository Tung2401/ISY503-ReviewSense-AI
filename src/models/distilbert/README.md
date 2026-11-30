# Third model — Member 3 (provisional DistilBERT)

The proposed approach is to fine-tune a base pretrained DistilBERT for binary sentiment classification, not to use an existing sentiment classifier. Confirm facilitator permission for pretrained fine-tuning before proceeding; if it is not permitted, agree on a neural-network model trained from scratch and use its own workspace.

Pull the latest main, create your own feature branch and follow [the model development guide](../../../docs/MODEL_DEVELOPMENT.md). Use the frozen train/validation splits, select checkpoints by validation macro F1 and keep each experiment's code, results and artifacts separate. Record actual contributions, citations, preprocessing and pretraining limitations. Do not edit TextCNN implementations or artifacts. The third model and its results are pending.
