"""
train_model.py
---------------
Trains and compares five classification models (Logistic Regression,
Decision Tree, Random Forest, Support Vector Machine, K-Nearest Neighbors)
on the telecom churn dataset, evaluates each with accuracy / precision /
recall / F1 / confusion matrix / ROC curve, and saves:

  - The best-performing model (by F1 score) to saved_models/best_model.pkl
  - A metrics.json summary of every model's scores to saved_models/
  - A confusion matrix PNG and ROC curve PNG per model to static/charts/

Run directly:
    python train_model.py
"""

import json
import os

import joblib
import matplotlib

matplotlib.use("Agg")  # headless rendering, no display needed
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    RocCurveDisplay,
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from utils.preprocessing import ALL_FEATURES, build_pipeline

DATASET_PATH = os.path.join("datasets", "telecom_churn.csv")
SAVED_MODELS_DIR = "saved_models"
CHARTS_DIR = os.path.join("static", "charts")

MODELS = {
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
    "Decision Tree": DecisionTreeClassifier(max_depth=6, random_state=42),
    "Random Forest": RandomForestClassifier(
        n_estimators=200, max_depth=10, random_state=42
    ),
    "Support Vector Machine": SVC(probability=True, kernel="rbf", random_state=42),
    "K-Nearest Neighbors": KNeighborsClassifier(n_neighbors=9),
}


def load_data():
    df = pd.read_csv(DATASET_PATH)
    # Guard against blank TotalCharges values, coerce to numeric
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df["TotalCharges"] = df["TotalCharges"].fillna(df["MonthlyCharges"])
    X = df[ALL_FEATURES]
    y = (df["Churn"] == "Yes").astype(int)
    return X, y


def plot_confusion_matrix(y_test, y_pred, model_name, out_path):
    cm = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots(figsize=(4.5, 4))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["No Churn", "Churn"])
    disp.plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title(f"Confusion Matrix - {model_name}")
    plt.tight_layout()
    plt.savefig(out_path, dpi=110)
    plt.close(fig)


def plot_roc_curve(y_test, y_proba, model_name, out_path):
    fpr, tpr, _ = roc_curve(y_test, y_proba)
    auc = roc_auc_score(y_test, y_proba)
    fig, ax = plt.subplots(figsize=(4.5, 4))
    ax.plot(fpr, tpr, label=f"AUC = {auc:.3f}", color="#2563eb", linewidth=2)
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title(f"ROC Curve - {model_name}")
    ax.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(out_path, dpi=110)
    plt.close(fig)
    return auc


def slugify(name):
    return name.lower().replace(" ", "_")


def main():
    os.makedirs(SAVED_MODELS_DIR, exist_ok=True)
    os.makedirs(CHARTS_DIR, exist_ok=True)

    X, y = load_data()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    results = {}
    best_model_name = None
    best_f1 = -1
    best_pipeline = None

    for name, estimator in MODELS.items():
        pipeline = build_pipeline(estimator)
        pipeline.fit(X_train, y_train)

        y_pred = pipeline.predict(X_test)
        y_proba = pipeline.predict_proba(X_test)[:, 1]

        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, zero_division=0)
        rec = recall_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred, zero_division=0)

        slug = slugify(name)
        cm_path = os.path.join(CHARTS_DIR, f"confusion_matrix_{slug}.png")
        roc_path = os.path.join(CHARTS_DIR, f"roc_curve_{slug}.png")
        plot_confusion_matrix(y_test, y_pred, name, cm_path)
        auc = plot_roc_curve(y_test, y_proba, name, roc_path)

        results[name] = {
            "accuracy": round(float(acc), 4),
            "precision": round(float(prec), 4),
            "recall": round(float(rec), 4),
            "f1_score": round(float(f1), 4),
            "roc_auc": round(float(auc), 4),
            "confusion_matrix_chart": f"charts/confusion_matrix_{slug}.png",
            "roc_curve_chart": f"charts/roc_curve_{slug}.png",
        }

        print(f"{name:25s} | acc={acc:.3f} prec={prec:.3f} rec={rec:.3f} f1={f1:.3f} auc={auc:.3f}")

        if f1 > best_f1:
            best_f1 = f1
            best_model_name = name
            best_pipeline = pipeline

    # Save the best pipeline (preprocessing + model bundled together)
    model_out_path = os.path.join(SAVED_MODELS_DIR, "best_model.pkl")
    joblib.dump(best_pipeline, model_out_path)

    summary = {
        "best_model": best_model_name,
        "best_f1_score": round(float(best_f1), 4),
        "trained_on_records": int(len(X)),
        "test_set_size": int(len(X_test)),
        "results": results,
    }
    with open(os.path.join(SAVED_MODELS_DIR, "metrics.json"), "w") as f:
        json.dump(summary, f, indent=2)

    print("\nBest model:", best_model_name, "| F1 =", round(best_f1, 4))
    print("Saved model ->", model_out_path)
    print("Saved metrics ->", os.path.join(SAVED_MODELS_DIR, "metrics.json"))


if __name__ == "__main__":
    main()
