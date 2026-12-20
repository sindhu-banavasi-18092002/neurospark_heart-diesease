"""
Train the heart-disease model on heart.csv (UCI Cleveland data) and save model.pkl

Run manually:  python train_model.py
(app.py also calls train() automatically if model.pkl is missing or incompatible.)
"""
import os
import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "model.pkl")

# The 13 inputs. app.py uses this SAME order, so form and model always match.
FEATURES = ["age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
            "thalach", "exang", "oldpeak", "slope", "ca", "thal"]


def train(verbose=True):
    df = pd.read_csv(os.path.join(BASE_DIR, "heart.csv")).drop_duplicates()

    # IMPORTANT: in this dataset target = 1 means NO disease (healthy), target = 0 means disease.
    # (Patients with target = 1 have higher max heart rate, lower ST depression, fewer blocked vessels.)
    # We flip it so that 1 = heart disease, which is what the web app expects.
    y = (df["target"] == 0).astype(int)
    X = df[FEATURES]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y)

    candidates = {
        "Logistic Regression": LogisticRegression(max_iter=2000),
        "KNN (k=11)": KNeighborsClassifier(n_neighbors=11),
        "Random Forest": RandomForestClassifier(n_estimators=300, min_samples_leaf=3, random_state=42),
    }

    # Pick the model by cross-validation on the TRAIN set only (test set is never used for choosing)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    best_name, best_pipe, best_auc = None, None, -1
    if verbose:
        print("5-fold CV ROC-AUC on training data:")
    for name, clf in candidates.items():
        pipe = Pipeline([("scaler", StandardScaler()), ("clf", clf)])
        auc = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="roc_auc").mean()
        if verbose:
            print(f"  {name:20s} {auc:.3f}")
        if auc > best_auc:
            best_name, best_pipe, best_auc = name, pipe, auc

    best_pipe.fit(X_train, y_train)
    if verbose:
        pred = best_pipe.predict(X_test)
        proba = best_pipe.predict_proba(X_test)[:, 1]
        print(f"\nBest model: {best_name}")
        print(f"Test ROC-AUC: {roc_auc_score(y_test, proba):.3f}")
        print("\nConfusion matrix (rows = actual, cols = predicted):\n", confusion_matrix(y_test, pred))
        print("\n", classification_report(y_test, pred, target_names=["No disease", "Disease"]))

    # Refit on ALL data for the final model used by the app
    best_pipe.fit(X, y)
    bundle = {"pipeline": best_pipe, "features": FEATURES, "model_name": best_name}
    joblib.dump(bundle, MODEL_PATH)
    if verbose:
        print("Saved model.pkl")
    return bundle


if __name__ == "__main__":
    train()
