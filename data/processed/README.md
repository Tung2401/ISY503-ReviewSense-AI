# Frozen dataset

Use train.csv (6,279 rows), val.csv (786 rows) and test.csv (786 rows) with split_manifest.csv and data_audit.json. These five files are currently tracked in the restricted repository; clone them with the code or obtain verified copies from the team. Redistribution permission remains to be confirmed. Verify the hashes in docs/DATA_AUDIT.md. Do not resplit or edit the frozen CSVs. Run the data integrity tests before training; Jupyter checkpoint copies inside this directory may trigger inventory failures and should be removed or relocated without touching the canonical files.

Only the five approved files may be committed if redistribution is permitted and access is restricted. The full generated reviews.csv and other raw/derived review files remain local. Maintainers can reproduce the data using `python -m src.common.prepare_data` with the exact archive in data/raw/.
