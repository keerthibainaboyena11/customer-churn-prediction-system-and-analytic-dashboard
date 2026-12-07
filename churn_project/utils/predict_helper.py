"""
utils/predict_helper.py
------------------------
Loads the trained model pipeline once and exposes helper functions used by
the Flask routes to run single and bulk predictions.
"""

import json
import os

import joblib
import pandas as pd

from utils.preprocessing import ALL_FEATURES, recommendations_for, risk_level_from_probability

MODEL_PATH = os.path.join("saved_models", "best_model.pkl")
METRICS_PATH = os.path.join("saved_models", "metrics.json")

_model = None
_metrics = None


def get_model():
    global _model
    if _model is None:
        if not os.path.exists(MODEL_PATH):
            raise FileNotFoundError(
                "No trained model found. Run 'python train_model.py' first."
            )
        _model = joblib.load(MODEL_PATH)
    return _model


def get_metrics():
    global _metrics
    if _metrics is None and os.path.exists(METRICS_PATH):
        with open(METRICS_PATH) as f:
            _metrics = json.load(f)
    return _metrics or {}


def predict_single(form_dict):
    """Run a prediction for one customer given a dict of form values.
    Returns a dict with prediction, probability, risk_level, recommendations."""
    model = get_model()

    row = {k: form_dict.get(k) for k in ALL_FEATURES}
    # Coerce numeric fields
    row["tenure"] = float(row.get("tenure") or 0)
    row["MonthlyCharges"] = float(row.get("MonthlyCharges") or 0)
    row["TotalCharges"] = float(row.get("TotalCharges") or 0)
    row["SeniorCitizen"] = int(row.get("SeniorCitizen") or 0)

    df = pd.DataFrame([row])
    proba = float(model.predict_proba(df)[0][1])
    prediction = "Yes" if proba >= 0.5 else "No"
    risk = risk_level_from_probability(proba)
    tips = recommendations_for(row, risk)

    return {
        "prediction": prediction,
        "probability": round(proba, 4),
        "risk_level": risk,
        "recommendations": tips,
        "input": row,
    }


def predict_bulk(df: pd.DataFrame):
    """Run predictions for an entire dataframe of customers. Missing
    optional columns are filled with sensible defaults. Returns a new
    dataframe with prediction columns appended."""
    model = get_model()

    working = df.copy()
    for col in ALL_FEATURES:
        if col not in working.columns:
            working[col] = "No" if col not in ("tenure", "MonthlyCharges", "TotalCharges", "SeniorCitizen") else 0

    working["TotalCharges"] = pd.to_numeric(working["TotalCharges"], errors="coerce")
    working["MonthlyCharges"] = pd.to_numeric(working["MonthlyCharges"], errors="coerce").fillna(0)
    working["TotalCharges"] = working["TotalCharges"].fillna(working["MonthlyCharges"])
    working["tenure"] = pd.to_numeric(working["tenure"], errors="coerce").fillna(0)
    working["SeniorCitizen"] = pd.to_numeric(working["SeniorCitizen"], errors="coerce").fillna(0).astype(int)

    X = working[ALL_FEATURES]
    probabilities = model.predict_proba(X)[:, 1]
    predictions = (probabilities >= 0.5).astype(int)

    result = df.copy()
    result["Churn_Prediction"] = ["Yes" if p == 1 else "No" for p in predictions]
    result["Churn_Probability"] = [round(float(p), 4) for p in probabilities]
    result["Risk_Level"] = [risk_level_from_probability(float(p)) for p in probabilities]
    return result
