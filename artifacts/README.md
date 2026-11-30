# Trained model artifacts

The restricted repository currently contains the best checkpoints, vocabulary and resolved config for TextCNN [V1](textcnn/v1/), [V2](textcnn/v2/) and [V3](textcnn/v3/). Keep all three files together for the corresponding implementation; V3 is used by the local application.

For new models use artifacts/MODEL/VERSION/ without overwriting earlier runs. Generated artifacts are ignored by default. Only share authorized, appropriately sized checkpoints in private Git; use a permitted external artifact location for large weights and document retrieval and checksums. Do not commit credentials or reviewer text. The final group model has not yet been selected.
