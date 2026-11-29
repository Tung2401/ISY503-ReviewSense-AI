# ISY503 Assessment 3 — Shared project plan

## Objective
Train and compare three neural networks for English Amazon product review sentiment (positive/negative), then deploy the selected model in a simple web application. This is a proposed implementation plan, not a record of completed experiments.

## Assessment constraints
- Group of three; all members present in a 10–15 minute recorded presentation.
- Submit group code through GitHub, group presentation video, and individual contribution reports (250 words ±10% each; names, student IDs and percentages totaling 100%).
- Rubric: project correctness 40%, presentation 30%, individual contribution 30%. HD calls for correct classification of sample inputs, including unseen text, and comprehensive ethical mitigation; do not interpret this as a guaranteed 100% population test accuracy.
- Use the specified labelled Amazon dataset and train a neural network. Show actual code contributions, references and ethical decisions.

## Workstreams (proposed; assign names together)
| Member | Own model | Common responsibility | Web responsibility |
| --- | --- | --- | --- |
| 1 | TextCNN | Data extraction, quality audit, common split | Input page |
| 2 | BiLSTM | Model interface and configuration | Model loading/integration |
| 3 | DistilBERT | Evaluation protocol and metrics | Performance page |

All members write their own model code, review one another's pull requests, test the application and document individual contributions. Rebalance tasks if transformer compute becomes a bottleneck.

## Milestones
1. Agree on ownership, shared schema, split policy and Git workflow.
2. Inspect raw archive; implement and test extraction, deduplication and fixed split. Freeze dataset manifest before experiments.
3. Train models independently; fit learned preprocessing on train only. Tune on validation only. Document architecture, hyperparameters and training history.
4. Build web application in parallel with a mock adapter clearly marked as non-predictive.
5. Lock model choice on validation macro F1, with accuracy and deployment cost as secondary criteria. Evaluate frozen models on held-out test and a separate challenge set only after decisions are locked.
6. Integrate trained model and preprocessing artifacts; test fresh setup, unseen inputs and invalid input handling.
7. Prepare evidence-backed presentation, APA references, ethics discussion and individual reports.

## Git workflow
Clone main; create a feature branch for each workstream; commit genuine work with descriptive messages; open a pull request and ask a teammate to review. Do not commit arbitrary generated review CSVs, personal information, credentials or large model weights. The exact original archive and five frozen split files may be tracked only if redistribution is authorized and access is restricted; otherwise use verified local copies or an authorized shared location. Provide a permitted artifact retrieval mechanism and instructions for the assessor.
