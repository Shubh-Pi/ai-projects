from pathlib import Path
import joblib
import math
from flask import Flask, render_template, request
from preprocessing import clean_text

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "artifacts" / "emotion_model.joblib"
MAX_TEXT_LENGTH = 1000
app = Flask(__name__)

# Keep the fitted pipeline in memory between requests. Reload if retraining
# replaces the artifact while the app is running.
_MODEL = None
_MODEL_MTIME_NS = None


def load_model():
    global _MODEL, _MODEL_MTIME_NS

    if not MODEL_PATH.exists():
        return None

    modified_at = MODEL_PATH.stat().st_mtime_ns
    if _MODEL is None or modified_at != _MODEL_MTIME_NS:
        _MODEL = joblib.load(MODEL_PATH)
        _MODEL_MTIME_NS = modified_at
    return _MODEL


def parse_threshold(raw_value):
    """Parse a UI threshold and keep it within the supported score range."""
    try:
        value = float(raw_value)
    except (TypeError, ValueError):
        return 0.5

    if not math.isfinite(value):
        return 0.5
    return min(0.9, max(0.1, value))


@app.route("/", methods=["GET", "POST"])
def index():
    result = None
    error = None
    text = ""
    selected_threshold = 0.5
    model = load_model()

    if request.method == "POST":
        text = request.form.get("text", "").strip()
        selected_threshold = parse_threshold(request.form.get("threshold", "0.5"))
        if not text:
            error = "Enter a sentence first."
        elif len(text) > MAX_TEXT_LENGTH:
            error = f"Keep the text under {MAX_TEXT_LENGTH} characters."
        elif model is None:
            error = "Model not found. Run `python train_model.py` first."
        else:
            threshold = selected_threshold
            cleaned_text = clean_text(text)
            features = model["vectorizer"].transform([cleaned_text])
            scores = model["classifier"].predict_proba(features)[0]
            ranked_scores = sorted(
                zip(model["labels"], scores.tolist()),
                key=lambda item: item[1],
                reverse=True,
            )
            result = {
                "threshold": threshold,
                "labels": [
                    (label, score)
                    for label, score in ranked_scores
                    if score >= threshold
                ],
                "scores": ranked_scores[:8],
            }

    return render_template(
        "index.html",
        result=result,
        error=error,
        text=text,
        model_ready=model is not None,
        selected_threshold=selected_threshold,
    )


if __name__ == "__main__":
    app.run(debug=False)
