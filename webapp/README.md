# ReviewSense AI — local inference demo

A single-page Streamlit interface for the committed TextCNN V3 checkpoint. It uses the saved vocabulary, architecture configuration and weights in artifacts/textcnn/v3, and the existing training-time normalization and encoding functions. No retraining, dataset loading, external inference API, database or public deployment is required.

## Run locally

From the repository root in the existing reviewsense Python environment:

```bash
python -m pip install -r webapp/requirements.txt
python -m unittest discover -s tests -p test_inference.py -v
python -m streamlit run webapp/app.py --server.address 127.0.0.1 --server.port 8501 --browser.gatherUsageStats false
```

Open http://localhost:8501 in the browser on the same machine. For a remote GCP VM, forward port 8501 over SSH rather than opening a firewall port. Press Ctrl+C to stop the application.

## Output

Enter an English review and select Analyse sentiment. The interface displays the binary label, both class scores, predicted-class score, threshold, logit, forward-pass latency, token counts, unknown tokens, padding and truncation. Aggregate validation metrics are shown separately and read from results/textcnn/v3/metrics.json. Single-review accuracy, precision, recall and F1 cannot be measured without ground-truth labels.

Scores are not calibrated probabilities of correctness. Input is not persisted to disk by this app; it is processed in the local Streamlit session. The model can misclassify mixed, neutral, sarcastic and out-of-domain text. Only the first 256 tokens are analysed.

The inference tests load the actual committed V3 artifacts and check repeatability, score consistency, input validation and truncation without accessing the held-out test dataset. They do not assert sentiment accuracy on new examples.
