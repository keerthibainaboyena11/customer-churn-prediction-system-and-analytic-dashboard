# ChurnGuard Analytics — Customer Churn Prediction & Analytics Dashboard

A complete, beginner-friendly, full-stack web application that predicts customer churn using
machine learning and visualizes the results in an interactive analytics dashboard.

Built with **Python (Flask)**, **Scikit-learn**, **SQLite**, **Bootstrap 5**, and **Chart.js**.

---

## Table of Contents

1. [Features](#features)
2. [Technology Stack](#technology-stack)
3. [Folder Structure](#folder-structure)
4. [Installation](#installation)
5. [Training the Machine Learning Model](#training-the-machine-learning-model)
6. [Running the Application](#running-the-application)
7. [Using Every Feature](#using-every-feature)
8. [Dataset](#dataset)
9. [Troubleshooting](#troubleshooting)

---

## Features

- **Authentication** — Register, login, logout, hashed passwords, session-based access control.
- **Home / About / Contact** pages with a professional, responsive Bootstrap UI.
- **Single Customer Prediction** — Enter a customer's profile and get churn prediction, probability,
  risk level (Low/Medium/High), and personalized retention recommendations.
- **Bulk Prediction** — Upload a CSV of many customers, get predictions for all of them, view results
  in a table, and download the results as a CSV.
- **Analytics Dashboard** — Live Chart.js visualizations: churn vs retained pie chart, contract type
  distribution, gender distribution, monthly churn trend, internet service distribution, payment method
  analysis, tenure analysis, monthly charges analysis, and ML model accuracy comparison.
- **Machine Learning** — Trains and compares 5 models (Logistic Regression, Decision Tree, Random
  Forest, SVM, KNN), evaluates them with accuracy/precision/recall/F1/ROC-AUC, generates confusion
  matrix and ROC curve images, and automatically saves the best model.
- **Prediction History** — Every prediction is stored in SQLite with search, risk-level filtering,
  pagination, and delete.
- **Reports** — Download PDF and CSV summary reports of all predictions.
- **Responsive design** — Mobile-friendly Bootstrap 5 UI with icons and a consistent color theme.

---

## Technology Stack

| Layer            | Technology                          |
|-------------------|--------------------------------------|
| Backend           | Python 3, Flask                     |
| Frontend          | HTML5, CSS3, Bootstrap 5, JavaScript |
| Database          | SQLite                              |
| Machine Learning  | Scikit-learn, Pandas, NumPy         |
| Visualization     | Chart.js (interactive), Matplotlib (static PNGs) |
| Model Persistence | Joblib                              |
| PDF Reports       | ReportLab                           |

---

## Folder Structure

```
churn_project/
│
├── app.py                     # Main Flask application (all routes)
├── generate_dataset.py        # Generates the synthetic telecom churn dataset
├── train_model.py             # Trains & evaluates 5 ML models, saves the best one
├── requirements.txt           # Python package dependencies
├── README.md                  # This file
│
├── database/
│   ├── db.py                  # SQLite connection + table creation
│   └── churn_app.db           # SQLite database file (created automatically)
│
├── datasets/
│   └── telecom_churn.csv      # Sample/generated customer churn dataset
│
├── saved_models/
│   ├── best_model.pkl         # Best trained model pipeline (Joblib)
│   └── metrics.json           # Evaluation metrics for all 5 models
│
├── static/
│   ├── css/style.css          # Custom styling
│   ├── js/main.js             # Shared JS behaviors
│   ├── charts/                # Confusion matrix & ROC curve PNGs (generated)
│   └── uploads_results/       # Bulk prediction result CSVs (generated)
│
├── templates/
│   ├── base.html              # Shared layout (navbar, footer, alerts)
│   ├── index.html             # Home / landing page
│   ├── about.html             # About page
│   ├── contact.html           # Contact page
│   ├── login.html             # Login page
│   ├── register.html          # Registration page
│   ├── dashboard.html         # Admin dashboard (post-login landing page)
│   ├── prediction.html        # Single customer prediction form + result
│   ├── upload.html            # Bulk CSV upload + results table
│   ├── analytics.html         # Analytics dashboard with Chart.js
│   ├── history.html           # Prediction history with search/filter/pagination
│   ├── reports.html           # PDF/CSV report downloads
│   └── 404.html                # Error page
│
└── utils/
    ├── preprocessing.py       # Shared feature lists, encoding pipeline, risk logic
    ├── predict_helper.py      # Loads the model, runs single/bulk predictions
    └── report_generator.py    # Builds PDF reports with ReportLab
```

---

## Installation

### 1. Prerequisites
- Python 3.9 or newer
- `pip` package manager

### 2. Clone / extract the project
Unzip the project folder and open a terminal inside it:

```bash
cd churn_project
```

### 3. (Recommended) Create a virtual environment

```bash
python -m venv venv

# Activate it:
# Windows
venv\Scripts\activate
# macOS / Linux
source venv/bin/activate
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

---

## Training the Machine Learning Model

The project ships with a pre-generated dataset and a pre-trained model, but you can regenerate
both at any time.

### Step 1 — Generate the dataset (optional, already included)

```bash
python generate_dataset.py
```

This creates `datasets/telecom_churn.csv` with 2,000 synthetic but realistic telecom customer
records, including a `Churn` column influenced by contract type, tenure, monthly charges, and
service subscriptions.

### Step 2 — Train the models (optional, already included)

```bash
python train_model.py
```

This will:
1. Load `datasets/telecom_churn.csv`
2. Split it into train/test sets
3. Train 5 classifiers: Logistic Regression, Decision Tree, Random Forest, SVM, KNN
4. Evaluate each on accuracy, precision, recall, F1 score, and ROC-AUC
5. Save a confusion matrix and ROC curve image per model to `static/charts/`
6. Save the best model (highest F1 score) to `saved_models/best_model.pkl`
7. Save all metrics to `saved_models/metrics.json`

You should re-run this script any time you regenerate the dataset or want to retrain on new data.

---

## Running the Application

### Step 1 — Initialize the database (happens automatically on first run)

The database and its tables are created automatically the first time you start the app. If you'd
like to do it manually:

```bash
python database/db.py
```

### Step 2 — Start the Flask server

```bash
python app.py
```

You should see output similar to:

```
 * Running on http://0.0.0.0:5000
```

### Step 3 — Open the app

Visit **http://localhost:5000** in your browser.

---

## Using Every Feature

1. **Create an account** — Go to *Sign Up*, fill in a username, email, and password (min. 6
   characters), then log in.
2. **Dashboard** — After logging in you land on the Admin Dashboard, showing total predictions,
   churn counts, active customers, churn rate, the best ML model, and recent predictions.
3. **Predict** (`/predict`) — Fill in a customer's profile and click **Predict Churn** to see the
   churn outcome, probability, risk level, and retention recommendations. Download a PDF report of
   the result with one click.
4. **Bulk Upload** (`/bulk`) — Upload a CSV file of customers (columns matching the dataset, though
   missing ones are auto-filled with defaults). Get predictions for every row, view them in a table,
   and download the full results as CSV.
5. **Analytics** (`/analytics`) — Explore live charts: churn vs retained, contract type distribution,
   gender split, monthly churn trend, internet service distribution, payment method analysis, tenure
   analysis, monthly charges analysis, and a full ML model comparison table + chart with confusion
   matrix / ROC curve images.
6. **History** (`/history`) — Search by customer name, filter by risk level, paginate through
   records, and delete any prediction.
7. **Reports** (`/reports`) — Download a PDF or CSV summary report of all predictions made so far.
8. **About** — Learn about churn, the project's objectives, and the ML workflow.
9. **Contact** — Send a message through a validated contact form (stored in the database).
10. **Logout** — Ends your session and returns you to the home page.

---

## Dataset

`datasets/telecom_churn.csv` is a **synthetically generated** dataset modeled after the well-known
telecom customer churn schema. It contains realistic correlations (e.g., month-to-month contracts,
short tenure, high monthly charges, and missing add-on services all increase churn likelihood) so
that the trained models produce meaningful, learnable patterns. You can replace it with your own
real-world dataset as long as it keeps the same column names, then re-run `train_model.py`.

---

## Troubleshooting

- **"No trained model found" error** — Run `python train_model.py` before using the prediction
  features.
- **Charts not loading on the Analytics page** — Make sure you are logged in; the chart data APIs
  require an authenticated session, and at least one prediction must exist for the trend charts to
  show data.
- **Port already in use** — Change the port in the last line of `app.py`
  (`app.run(debug=True, host="0.0.0.0", port=5000)`) to another value, e.g. `5001`.
- **CSV upload errors** — Ensure the uploaded file is a valid `.csv` under 8 MB. Missing optional
  columns are filled with defaults automatically, but the file must still be parseable as CSV.

---

Built as an educational, full-stack machine learning project. Feel free to extend it with real
customer data, additional models, authentication providers, or deployment to a cloud platform.
