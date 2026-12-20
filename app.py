import os
import warnings
import joblib
import pandas as pd
from flask import Flask, render_template, request, jsonify
from sklearn.exceptions import InconsistentVersionWarning

import train_model

app = Flask(__name__)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "model.pkl")


def load_model():
    """Load model.pkl. If it is missing, or was saved with a different scikit-learn
    version, train a fresh one automatically (takes a few seconds)."""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", InconsistentVersionWarning)
            return joblib.load(MODEL_PATH)
    except Exception as e:
        print(f"Saved model not usable ({type(e).__name__}); training a new one...")
        return train_model.train(verbose=False)


try:
    bundle = load_model()
    model = bundle["pipeline"]
    FEATURES = bundle["features"]
except Exception as e:
    print(f"Warning: model could not be loaded: {e}")
    model = None
    FEATURES = []

# Allowed range for each input: (min, max)
RANGES = {
    "age": (18, 120), "sex": (0, 1), "cp": (0, 3), "trestbps": (50, 250),
    "chol": (100, 600), "fbs": (0, 1), "restecg": (0, 2), "thalach": (50, 250),
    "exang": (0, 1), "oldpeak": (0, 10), "slope": (0, 2), "ca": (0, 4), "thal": (1, 3),
}


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    if model is None:
        return jsonify({"error": "Model not loaded. Check the terminal for details."}), 500
    try:
        values = {}
        for name in FEATURES:
            raw = request.form.get(name, "").strip()
            if raw == "":
                return jsonify({"error": f"Missing value for '{name}'"}), 400
            value = float(raw)
            lo, hi = RANGES[name]
            if not lo <= value <= hi:
                return jsonify({"error": f"'{name}' must be between {lo} and {hi}"}), 400
            values[name] = value

        row = pd.DataFrame([values], columns=FEATURES)
        prob_disease = float(model.predict_proba(row)[0][1])
        prediction = int(prob_disease >= 0.5)

        return jsonify({
            "prediction": prediction,
            "risk_level": "High Risk" if prediction == 1 else "Low Risk",
            "probability": round(prob_disease * 100, 1),                       # chance of disease, %
            "confidence": round(max(prob_disease, 1 - prob_disease) * 100, 1)  # confidence in the label, %
        })
    except ValueError:
        return jsonify({"error": "Invalid input: please enter numbers only."}), 400
    except Exception as e:
        return jsonify({"error": f"Error processing prediction: {e}"}), 500


@app.errorhandler(404)
def page_not_found(error):
    return render_template("index.html"), 404


if __name__ == "__main__":
    # use_reloader=False avoids loading the model twice
    app.run(debug=True, use_reloader=False, host="127.0.0.1", port=5000)
