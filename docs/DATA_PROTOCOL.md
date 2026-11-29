# Shared data protocol

Source: https://www.cs.jhu.edu/~mdredze/datasets/sentiment/index2.html

Use the official domain_sentiment_data.tar.gz archive. Use positive.review and negative.review for books, DVDs, electronics and kitchen product categories. Exclude unlabeled.review and the separate book.unlabeled.gz from supervised training and evaluation. The fixed archive has eight labelled files, 1,000 records each. Place it under data/raw/. No automatic download. Only commit this archive if redistribution is authorized and access is restricted; otherwise keep verified local copies.

## Shared schema
- review_id: stable generated identifier, independent of potentially non-unique source IDs
- review_text: English review body
- category: product domain
- label: integer (0 negative, 1 positive)
- rating: optional audit metadata, never a prediction feature

## Preparation
Parse pseudo-XML carefully, decode entities, normalize whitespace, retain negation and meaningful punctuation. Audit missing text, short/invalid reviews and duplicate or contradictory labels; document removal rules and counts. Remove or group duplicates before splitting. Avoid reviewer identifiers and other unnecessary metadata.

## Splits
Implemented approximately 80/10/10 with seed 42 using deterministic hash ordering stratified by category and label. Save train.csv, val.csv, test.csv, split_manifest.csv and data_audit.json; include dataset hash and split IDs. The logical validation split remains named `validation` in the manifest and audit. Freeze the exact split for all three models. Fit vocabulary or any learned preprocessing only on training data. Each architecture may have its own tokenizer and padding rules. Preserve preprocessing artifacts for inference. Do not use rating/category as model inputs.

## Implemented pipeline
Run `python -m src.common.prepare_data`. Reads labelled members directly without extracting unlabelled files, normalizes Unicode and whitespace, decodes entities, drops empty and fewer-than-three-word reviews, removes normalized exact duplicates, and drops conflicting-label duplicate groups. Retains negation, spelling, casing and punctuation. Outputs CSVs, manifest and audit. See DATA_AUDIT.md. The short-review threshold is provisional; valid short reviews can be excluded.

## Ethics and evidence
Inspect rating-derived labels, review errors, domain differences and language limitations. Report per-category and per-class performance and limitations, not just overall accuracy. Reserve external challenge examples for independent evaluation. Do not claim 100% generalization.

## Dataset citation
Blitzer, J., Dredze, M., & Pereira, F. (2007). Biographies, Bollywood, boom-boxes and blenders: Domain adaptation for sentiment classification. In Proceedings of the 45th Annual Meeting of the Association of Computational Linguistics (pp. 440–447). https://aclanthology.org/P07-1056/
