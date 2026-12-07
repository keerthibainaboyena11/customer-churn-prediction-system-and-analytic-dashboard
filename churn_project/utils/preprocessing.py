"""
utils/preprocessing.py
-----------------------
Shared preprocessing definitions used both when training models and when
making predictions, so that training and inference always stay in sync.
"""

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# Columns as they appear in the dataset / the prediction form
NUMERIC_FEATURES = ["tenure", "MonthlyCharges", "TotalCharges", "SeniorCitizen"]

CATEGORICAL_FEATURES = [
    "gender",
    "Partner",
    "Dependents",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
]

ALL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

# Allowed values for each categorical field - used both to build the HTML
# form drop-downs and to validate user / CSV input before prediction.
FIELD_OPTIONS = {
    "gender": ["Male", "Female"],
    "SeniorCitizen": [0, 1],
    "Partner": ["Yes", "No"],
    "Dependents": ["Yes", "No"],
    "PhoneService": ["Yes", "No"],
    "MultipleLines": ["Yes", "No", "No phone service"],
    "InternetService": ["DSL", "Fiber optic", "No"],
    "OnlineSecurity": ["Yes", "No", "No internet service"],
    "OnlineBackup": ["Yes", "No", "No internet service"],
    "DeviceProtection": ["Yes", "No", "No internet service"],
    "TechSupport": ["Yes", "No", "No internet service"],
    "StreamingTV": ["Yes", "No", "No internet service"],
    "StreamingMovies": ["Yes", "No", "No internet service"],
    "Contract": ["Month-to-month", "One year", "Two year"],
    "PaperlessBilling": ["Yes", "No"],
    "PaymentMethod": [
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)",
    ],
}


def build_preprocessor():
    """Return a ColumnTransformer that scales numeric columns and
    one-hot-encodes categorical columns."""
    numeric_transformer = StandardScaler()
    categorical_transformer = OneHotEncoder(handle_unknown="ignore")

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, NUMERIC_FEATURES),
            ("cat", categorical_transformer, CATEGORICAL_FEATURES),
        ]
    )
    return preprocessor


def build_pipeline(model):
    """Wrap a scikit-learn estimator together with the shared
    preprocessing step into a single Pipeline."""
    return Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            ("classifier", model),
        ]
    )


def risk_level_from_probability(prob):
    """Translate a churn probability (0-1) into a Low/Medium/High label."""
    if prob < 0.35:
        return "Low"
    elif prob < 0.65:
        return "Medium"
    else:
        return "High"


def recommendations_for(customer_row, risk_level):
    """Return a short list of retention recommendations based on the
    customer's attributes and predicted risk level."""
    tips = []

    if customer_row.get("Contract") == "Month-to-month":
        tips.append("Offer an incentive to switch to a 1-year or 2-year contract.")
    if customer_row.get("TechSupport") in ("No", "No internet service"):
        tips.append("Proactively offer a free trial of Tech Support services.")
    if customer_row.get("OnlineSecurity") in ("No", "No internet service"):
        tips.append("Bundle Online Security at a discounted rate.")
    if customer_row.get("PaymentMethod") == "Electronic check":
        tips.append("Encourage enrollment in automatic bank/card payments.")
    try:
        if float(customer_row.get("MonthlyCharges", 0)) > 80:
            tips.append("Review pricing plan and offer a loyalty discount.")
    except (TypeError, ValueError):
        pass
    try:
        if float(customer_row.get("tenure", 0)) < 6:
            tips.append("Enroll the customer in a new-customer onboarding / check-in program.")
    except (TypeError, ValueError):
        pass

    if not tips:
        if risk_level == "Low":
            tips.append("Customer looks stable - continue standard engagement.")
        else:
            tips.append("Reach out personally to understand the customer's needs.")

    if risk_level == "High" and "Consider a personal retention call from account management." not in tips:
        tips.append("Consider a personal retention call from account management.")

    return tips
