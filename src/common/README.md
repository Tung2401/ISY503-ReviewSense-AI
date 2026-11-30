# Shared code

- `prepare_data.py`: reproduce the frozen dataset (maintainers only).
- `check_environment.py`: verify the reference environment.
- `data_loader.py`: load canonical train/validation splits; test access is separate.
- `utils.py`: seed and device selection.
- `metrics.py`: consistent binary sentiment evaluation.

See the [model development guide](../../docs/MODEL_DEVELOPMENT.md) for examples. No model-specific tokenizers, training loops or web adapters are implemented here.
