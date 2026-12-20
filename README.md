# NeuroSpark - Heart Disease Risk Assessment

Flask web app that estimates heart-disease risk from 13 clinical measurements
(UCI Cleveland heart dataset, 303 patients). A Random Forest / KNN / Logistic Regression
comparison picks the best model by cross-validation (ROC-AUC about 0.90).

## Run (Windows) - easiest
Double-click `run.bat`, or in the VS Code terminal:

    .\run.bat

Then open http://localhost:5000

## Run manually (any OS)

    python -m venv .venv
    .venv\Scripts\activate          (macOS/Linux: source .venv/bin/activate)
    python -m pip install -r requirements.txt
    python app.py

## Files
- `app.py`           Flask server and /predict API
- `train_model.py`   trains the model and writes `model.pkl` (app.py runs it automatically if needed)
- `heart.csv`        training data (note: in this file target 1 = healthy; the code flips it)
- `templates/index.html`  web interface
- `requirements.txt` Python packages

Educational project only - not a substitute for professional medical diagnosis.
