# Generated data

Run python -m src.common.prepare_data from the repository root.
It generates reviews.csv, train.csv, validation.csv, test.csv, split_manifest.csv and data_audit.json.
Expected counts: 7,851 cleaned; 6,279 train; 786 validation; 786 test.
Do not commit generated review CSVs or resplit. Use the same manifest for every model.
