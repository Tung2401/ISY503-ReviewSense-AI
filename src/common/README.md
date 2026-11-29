# Shared code

Implemented: prepare_data.py — fixed archive verification, labelled review parsing, normalization, filtering, deduplication, deterministic stratified splitting and audit. Run `python -m src.common.prepare_data` from the repository root. Standard library only.

Next: shared metrics and inference contract. Do not import model-specific tokenizers here.
