"""Single-page local Streamlit demo of TextCNN V3."""
import json
import sys
from pathlib import Path

import streamlit as st
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from webapp.predictor import Predictor, MAX_CHARS

st.set_page_config(page_title="ReviewSense AI", page_icon="💬", layout="centered")


@st.cache_resource
def load_predictor():
    # Limit CPU contention for interactive, single-review inference.
    torch.set_num_threads(2)
    return Predictor()


st.title("ReviewSense AI")
st.caption("Product review sentiment analysis · TextCNN V3 · Local inference")

try:
    predictor = load_predictor()
except (OSError, ValueError, RuntimeError, KeyError) as exc:
    st.error(f"Could not load the V3 model: {exc}")
    st.stop()

def reset_prediction():
    """Clear only the current result; keep the cached trained model."""
    st.session_state["prediction"] = None
    st.session_state["prediction_error"] = None


def clear_review():
    st.session_state["review_text"] = ""
    reset_prediction()


st.session_state.setdefault("prediction", None)
st.session_state.setdefault("prediction_error", None)
review = st.text_area(
    "Enter an English product review", height=160, key="review_text",
    max_chars=MAX_CHARS, placeholder="Type or paste a review...",
    on_change=reset_prediction,
)
left, right = st.columns([2, 1])
submitted = left.button("Analyse sentiment", type="primary", key="analyse")
right.button("Clear / New review", key="clear", on_click=clear_review)

# Each click performs a fresh forward pass. No form submission state is reused.
if submitted:
    reset_prediction()
    try:
        with st.spinner("Analysing review..."):
            st.session_state["prediction"] = predictor.predict(review)
    except ValueError as exc:
        st.session_state["prediction_error"] = str(exc)
    except RuntimeError:
        st.session_state["prediction_error"] = (
            "Inference failed. Try again; if the error persists, check the server terminal."
        )

if st.session_state["prediction_error"]:
    st.warning(st.session_state["prediction_error"])

result = st.session_state.get("prediction")
if result is not None:
    st.subheader("Analysis result")
    if result["label"] == 1:
        st.success(result["sentiment"])
    else:
        st.info(result["sentiment"])
    left, right = st.columns(2)
    left.metric("Positive score", f'{result["positive_score"]:.2%}')
    right.metric("Negative score", f'{result["negative_score"]:.2%}')
    st.progress(result["positive_score"], text="Positive-class score")
    st.caption("Scores are model outputs, not calibrated probabilities of correctness.")
    if result["truncated"]:
        st.warning("Only the first 256 tokens were analysed.")
    st.subheader("Prediction details")
    left, right = st.columns(2)
    left.metric("Predicted-class score", f'{result["predicted_class_score"]:.2%}')
    right.metric("Forward pass + sigmoid", f'{result["inference_ms"]:.2f} ms')
    st.table({
        "Field": ["Model", "Class label", "Decision threshold", "Raw logit",
                  "Input tokens", "Tokens analysed", "Unknown tokens", "Padding tokens",
                  "Truncated"],
        "Value": [result["model"], str(result["label"]), f'{result["threshold"]:.2f}',
                  f'{result["logit"]:.4f}', str(result["tokens_total"]),
                  str(result["tokens_used"]), str(result["unknown_tokens"]),
                  str(result["padding_tokens"]), "Yes" if result["truncated"] else "No"],
    })
else:
    st.info("Enter a review and select Analyse sentiment.")

with st.expander("Model performance — validation set"):
    try:
        report = json.loads((ROOT / "results/textcnn/v3/metrics.json").read_text(encoding="utf-8"))
        m = report["metrics"]
        st.table({
            "Metric": ["Accuracy", "Macro precision", "Macro recall", "Macro F1",
                       "ROC-AUC", "Validation loss", "Best epoch", "Validation samples"],
            "Value": [f'{m["accuracy"]:.2%}', f'{m["macro_precision"]:.4f}',
                      f'{m["macro_recall"]:.4f}', f'{m["macro_f1"]:.4f}',
                      f'{m["roc_auc"]:.4f}', f'{report["val_loss"]:.4f}',
                      str(report["best_epoch"]), str(m["n_samples"])],
        })
        st.caption("Aggregate metrics from saved V3 validation results, not measurements of a single review.")
    except (OSError, ValueError, KeyError):
        st.warning("Saved validation metrics are unavailable.")

st.caption("Binary English-language classification only. Neutral, mixed or sarcastic reviews may be misclassified. Review text is not written to disk by this app.")
