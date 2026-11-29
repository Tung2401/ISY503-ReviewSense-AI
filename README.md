# ISY503-ReviewSense-AI
A collaborative NLP sentiment analysis project comparing TextCNN, BiLSTM and DistilBERT on Amazon product reviews, with a shared evaluation framework and web application.

## Phase 2: Prepare the shared dataset
Python 3.10+; no third-party packages needed for this step.

1. Place the original shared archive at data/raw/domain_sentiment_data.tar.gz. No online download is performed. The binary archive is not yet committed; confirm redistribution rights before sharing it in Git.
2. From the repository root run:

```bash
python -m src.common.prepare_data
```

3. Use data/processed/train.csv, validation.csv and test.csv. Do not resplit. Fit learned preprocessing on train only.
4. Verify data_audit.json and split_manifest.csv against docs/DATA_AUDIT.md.

The pipeline was executed twice on the supplied archive with matching outputs. Generated review CSVs remain local. Model implementations and the web app are subsequent phases.
