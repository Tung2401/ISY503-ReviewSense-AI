# ReviewSense AI — local inference demo

A single-page Streamlit interface for the committed TextCNN V3 checkpoint. It uses the saved vocabulary, configuration, weights and existing training-time text encoding. No retraining, dataset loading, external inference API, database or public deployment is required.

## Start the application

From the repository root in the existing reviewsense Python environment, install dependencies once:

```bash
python -m pip install -r webapp/requirements.txt
```

Start or restart the server with one command:

```bash
python run_web.py
```

Keep the terminal open while using the website. Press Ctrl+C to stop it before starting another server on port 8501. On the same machine, open http://127.0.0.1:8501.

On Google Cloud Workbench, retain the machine-specific .streamlit/config.toml containing the exact authenticated Workbench origin in server.corsAllowedOrigins. The launcher reads allowed Workbench origins and prints the corresponding authenticated URL ending in /proxy/8501/; Ctrl+Click it after Streamlit starts. The launcher preserves allowed origins, enables CORS and XSRF protections, disables WebSocket compression and binds only to loopback. Do not publish the machine-specific configuration or open a public firewall port. SSH forwarding is an alternative if the proxy is unavailable.

Example machine-specific configuration for Workbench only (replace the example with your own exact HTTPS origin; do not commit this file):

```toml
[server]
corsAllowedOrigins = ["https://YOUR-WORKBENCH-HOST.notebooks.googleusercontent.com"]
```

The launcher provides the remaining server options. On a personal computer no Workbench configuration is needed.

## Analyse multiple reviews

Enter an English review and click Analyse sentiment. Edit the text or click Clear / New review to start another analysis without restarting the server. Every submission invokes the cached V3 model again; editing or clearing the input removes the previous result. Invalid input can be corrected and resubmitted.

The interface displays the label, both class scores, predicted-class score, threshold, logit, forward-pass latency, token counts, unknown tokens, padding and truncation. Aggregate validation metrics appear separately. Single-review accuracy, precision, recall and F1 cannot be measured without ground-truth labels.

Scores are not calibrated probabilities of correctness. Input is not persisted to disk by the app. Neutral, mixed, sarcastic and out-of-domain text can be misclassified. Only the first 256 tokens are analysed.

## Regression tests

```bash
python -m unittest discover -s tests -p test_inference.py -v
python -m unittest discover -s tests -p test_webapp.py -v
```

The inference tests load the committed V3 artifacts. The Streamlit session test checks repeated analyses, clearing, invalid input and recovery. Neither test reads the held-out test split. Browser connectivity through Workbench requires separate verification on the target VM.
