# Frozen dataset

Use train.csv (6,279 rows), validation.csv (786 rows) and test.csv (786 rows) with split_manifest.csv and data_audit.json. Obtain the approved shared bundle or clone these files if they are tracked. Verify the hashes in docs/DATA_AUDIT.md. Do not resplit or edit the frozen CSVs.

Only the five approved files may be committed if redistribution is permitted and access is restricted. The full generated reviews.csv and other raw/derived review files remain local. Maintainers can reproduce the data using `python -m src.common.prepare_data` with the exact archive in data/raw/.
