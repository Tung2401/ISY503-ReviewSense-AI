# Dataset audit

Dataset version 1.0 establishes the frozen split fingerprints below. Pipeline version 1.1 changes the validation filename to `val.csv` while preserving the logical split name `validation` and the split membership. The exact committed script (Git blob `9d806b4a14b566fb50d79cc331b5eeb6e4a11628`) was tested twice in fresh output directories against the original archive. All output files matched between runs; the three split CSVs and manifest also matched the version 1.0 bundle byte-for-byte (with the validation file renamed).

| Item | Count |
| --- | ---: |
| Raw labelled reviews | 8000 |
| Empty reviews | 0 |
| Fewer than three lexical tokens | 1 |
| Duplicate normalized-text groups | 140 |
| Redundant duplicates removed | 148 |
| Conflicting-label duplicate groups | 0 |
| Cleaned reviews | 7851 |
| Train | 6279 |
| Validation | 786 |
| Test | 786 |

## Reproducibility
- Archive SHA-256: e65d4dae3f223316a5db426b2c3f7f3667e9b165f03c024cb4875e11af4cd941
- Manifest SHA-256: 2246cc58240e3a3b17b6636861bd99628a69a54ed5e700a21d4d45fb4931b60a
- Train SHA-256: ec8e4e04c88b47163449caf73f4014f02ec6237cc59bff3e14aa16c0d17dfcd1
- Validation SHA-256: cdf5563aa1b9d8f1a7a341662b4cd3ec2c45e82b2435e92807e8d0cc4306db0b
- Audit JSON v1.1 SHA-256: 44aca22a8660d00e8d01a7dc644aeabf83b57d61be0e4b0f0346e1bd26e48c8c
- Test SHA-256: a8eadeabd35b3a94e8978334e2b1f22b3bba23994ab92e3b83096e49a43abf7d

Exact normalized duplicates do not cross splits; near duplicates have not been assessed. All original ratings align with file labels, but semantic label quality still needs human review. Retain meaningful punctuation, negation, casing and spelling for model-specific preprocessing. Review the short-text exclusion rule and incidental privacy risks before final submission.
