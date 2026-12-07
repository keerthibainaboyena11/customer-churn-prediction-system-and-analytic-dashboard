"""
app.py
------
Main Flask application for the Customer Churn Prediction & Analytics
Dashboard. See README.md for setup and usage instructions.
"""

import io
import json
import os
from datetime import datetime
from functools import wraps

import pandas as pd
from flask import (
    Flask,
    flash,
    jsonify,
    redirect,
    render_template,
    request,
    send_file,
    session,
    url_for,
)
from werkzeug.security import check_password_hash, generate_password_hash

from database.db import get_connection, init_db
from utils.predict_helper import get_metrics, predict_bulk, predict_single
from utils.preprocessing import ALL_FEATURES, FIELD_OPTIONS
from utils.report_generator import generate_history_summary_pdf, generate_single_prediction_pdf

app = Flask(__name__)
app.secret_key = os.environ.get("SECRET_KEY", "dev-secret-key-change-in-production")
app.config["MAX_CONTENT_LENGTH"] = 8 * 1024 * 1024  # 8 MB upload limit

UPLOAD_RESULTS_DIR = os.path.join("static", "uploads_results")
os.makedirs(UPLOAD_RESULTS_DIR, exist_ok=True)


# --------------------------------------------------------------------------
# Startup: make sure the database exists
# --------------------------------------------------------------------------
with app.app_context():
    init_db()


# --------------------------------------------------------------------------
# Auth helpers
# --------------------------------------------------------------------------
def login_required(view_func):
    @wraps(view_func)
    def wrapped(*args, **kwargs):
        if "user_id" not in session:
            flash("Please log in to access that page.", "warning")
            return redirect(url_for("login", next=request.path))
        return view_func(*args, **kwargs)

    return wrapped


@app.context_processor
def inject_globals():
    return {
        "current_user": session.get("username"),
        "current_year": datetime.now().year,
    }


# --------------------------------------------------------------------------
# Public pages
# --------------------------------------------------------------------------
@app.route("/")
def index():
    return render_template("index.html")


@app.route("/about")
def about():
    return render_template("about.html")


@app.route("/contact", methods=["GET", "POST"])
def contact():
    if request.method == "POST":
        name = request.form.get("name", "").strip()
        email = request.form.get("email", "").strip()
        subject = request.form.get("subject", "").strip()
        message = request.form.get("message", "").strip()

        errors = []
        if not name:
            errors.append("Name is required.")
        if not email or "@" not in email:
            errors.append("A valid email is required.")
        if not message:
            errors.append("Message cannot be empty.")

        if errors:
            for e in errors:
                flash(e, "danger")
            return render_template("contact.html", form=request.form)

        conn = get_connection()
        conn.execute(
            "INSERT INTO contact_messages (name, email, subject, message) VALUES (?, ?, ?, ?)",
            (name, email, subject, message),
        )
        conn.commit()
        conn.close()
        flash("Thank you! Your message has been sent successfully.", "success")
        return redirect(url_for("contact"))

    return render_template("contact.html", form={})


# --------------------------------------------------------------------------
# Authentication
# --------------------------------------------------------------------------
@app.route("/register", methods=["GET", "POST"])
def register():
    if request.method == "POST":
        username = request.form.get("username", "").strip()
        email = request.form.get("email", "").strip()
        password = request.form.get("password", "")
        confirm_password = request.form.get("confirm_password", "")

        errors = []
        if len(username) < 3:
            errors.append("Username must be at least 3 characters.")
        if "@" not in email:
            errors.append("Please enter a valid email address.")
        if len(password) < 6:
            errors.append("Password must be at least 6 characters.")
        if password != confirm_password:
            errors.append("Passwords do not match.")

        if not errors:
            conn = get_connection()
            existing = conn.execute(
                "SELECT id FROM users WHERE username = ? OR email = ?", (username, email)
            ).fetchone()
            if existing:
                errors.append("Username or email is already registered.")
            else:
                conn.execute(
                    "INSERT INTO users (username, email, password_hash) VALUES (?, ?, ?)",
                    (username, email, generate_password_hash(password)),
                )
                conn.commit()
                conn.close()
                flash("Registration successful! Please log in.", "success")
                return redirect(url_for("login"))
            conn.close()

        for e in errors:
            flash(e, "danger")
        return render_template("register.html", form=request.form)

    return render_template("register.html", form={})


@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        username = request.form.get("username", "").strip()
        password = request.form.get("password", "")

        conn = get_connection()
        user = conn.execute(
            "SELECT * FROM users WHERE username = ? OR email = ?", (username, username)
        ).fetchone()
        conn.close()

        if user and check_password_hash(user["password_hash"], password):
            session["user_id"] = user["id"]
            session["username"] = user["username"]
            flash(f"Welcome back, {user['username']}!", "success")
            next_page = request.args.get("next") or url_for("dashboard")
            return redirect(next_page)

        flash("Invalid username or password.", "danger")

    return render_template("login.html")


@app.route("/logout")
def logout():
    session.clear()
    flash("You have been logged out.", "info")
    return redirect(url_for("index"))


# --------------------------------------------------------------------------
# Dashboard (admin landing page after login)
# --------------------------------------------------------------------------
@app.route("/dashboard")
@login_required
def dashboard():
    conn = get_connection()
    total_predictions = conn.execute("SELECT COUNT(*) c FROM predictions").fetchone()["c"]
    churn_predicted = conn.execute(
        "SELECT COUNT(*) c FROM predictions WHERE churn_prediction = 'Yes'"
    ).fetchone()["c"]
    active_customers = total_predictions - churn_predicted
    churn_pct = round((churn_predicted / total_predictions) * 100, 1) if total_predictions else 0

    recent = conn.execute(
        "SELECT * FROM predictions ORDER BY created_at DESC LIMIT 8"
    ).fetchall()
    total_uploads = conn.execute("SELECT COUNT(*) c FROM uploads").fetchone()["c"]
    total_users = conn.execute("SELECT COUNT(*) c FROM users").fetchone()["c"]
    conn.close()

    metrics = get_metrics()

    return render_template(
        "dashboard.html",
        total_predictions=total_predictions,
        churn_predicted=churn_predicted,
        active_customers=active_customers,
        churn_pct=churn_pct,
        recent=recent,
        total_uploads=total_uploads,
        total_users=total_users,
        best_model=metrics.get("best_model", "N/A"),
        best_f1=metrics.get("best_f1_score", "N/A"),
    )


# --------------------------------------------------------------------------
# Single customer prediction
# --------------------------------------------------------------------------
@app.route("/predict", methods=["GET", "POST"])
@login_required
def predict():
    result = None
    customer_info = {}

    if request.method == "POST":
        customer_info = {k: request.form.get(k) for k in ALL_FEATURES}
        customer_name = request.form.get("customer_name", "").strip() or "Unnamed Customer"

        try:
            result = predict_single(request.form)
        except FileNotFoundError as e:
            flash(str(e), "danger")
            return render_template(
                "prediction.html", options=FIELD_OPTIONS, result=None, form=request.form
            )

        conn = get_connection()
        conn.execute(
            """INSERT INTO predictions
               (user_id, customer_name, input_json, churn_prediction, probability, risk_level, source)
               VALUES (?, ?, ?, ?, ?, ?, 'single')""",
            (
                session["user_id"],
                customer_name,
                json.dumps(customer_info),
                result["prediction"],
                result["probability"],
                result["risk_level"],
            ),
        )
        conn.commit()
        # store last inserted id for optional PDF download
        last_id = conn.execute("SELECT last_insert_rowid() AS id").fetchone()["id"]
        conn.close()
        session["last_prediction_id"] = last_id

    return render_template(
        "prediction.html", options=FIELD_OPTIONS, result=result, form=request.form if request.method == "POST" else {}
    )


@app.route("/predict/download-pdf")
@login_required
def download_prediction_pdf():
    pred_id = session.get("last_prediction_id")
    if not pred_id:
        flash("No recent prediction available to download.", "warning")
        return redirect(url_for("predict"))

    conn = get_connection()
    row = conn.execute("SELECT * FROM predictions WHERE id = ?", (pred_id,)).fetchone()
    conn.close()
    if not row:
        flash("Prediction not found.", "danger")
        return redirect(url_for("predict"))

    customer_info = json.loads(row["input_json"])
    result = {
        "prediction": row["churn_prediction"],
        "probability": row["probability"],
        "risk_level": row["risk_level"],
        "recommendations": [],
    }
    from utils.preprocessing import recommendations_for

    result["recommendations"] = recommendations_for(customer_info, row["risk_level"])

    buffer = generate_single_prediction_pdf(customer_info, result)
    return send_file(
        buffer,
        mimetype="application/pdf",
        as_attachment=True,
        download_name=f"churn_prediction_{pred_id}.pdf",
    )


# --------------------------------------------------------------------------
# Bulk prediction (CSV upload)
# --------------------------------------------------------------------------
@app.route("/bulk", methods=["GET", "POST"])
@login_required
def bulk():
    table_data = None
    columns = None
    result_filename = None
    summary = None

    if request.method == "POST":
        file = request.files.get("csv_file")
        if not file or file.filename == "":
            flash("Please choose a CSV file to upload.", "danger")
            return render_template("upload.html")

        if not file.filename.lower().endswith(".csv"):
            flash("Only .csv files are supported.", "danger")
            return render_template("upload.html")

        try:
            df = pd.read_csv(file)
        except Exception as e:
            flash(f"Could not read CSV file: {e}", "danger")
            return render_template("upload.html")

        try:
            result_df = predict_bulk(df)
        except FileNotFoundError as e:
            flash(str(e), "danger")
            return render_template("upload.html")
        except Exception as e:
            flash(f"Prediction failed: {e}", "danger")
            return render_template("upload.html")

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        result_filename = f"bulk_predictions_{timestamp}.csv"
        result_path = os.path.join(UPLOAD_RESULTS_DIR, result_filename)
        result_df.to_csv(result_path, index=False)

        churn_count = int((result_df["Churn_Prediction"] == "Yes").sum())
        conn = get_connection()
        conn.execute(
            "INSERT INTO uploads (user_id, filename, num_records, num_churn_predicted) VALUES (?, ?, ?, ?)",
            (session["user_id"], file.filename, len(result_df), churn_count),
        )
        # Also log each row into predictions history (source='bulk')
        name_col = None
        for candidate in ("customerID", "CustomerID", "customer_id", "Name"):
            if candidate in result_df.columns:
                name_col = candidate
                break
        for _, r in result_df.iterrows():
            conn.execute(
                """INSERT INTO predictions
                   (user_id, customer_name, input_json, churn_prediction, probability, risk_level, source)
                   VALUES (?, ?, ?, ?, ?, ?, 'bulk')""",
                (
                    session["user_id"],
                    str(r[name_col]) if name_col else "Bulk Customer",
                    r.to_json(),
                    r["Churn_Prediction"],
                    float(r["Churn_Probability"]),
                    r["Risk_Level"],
                ),
            )
        conn.commit()
        conn.close()

        table_data = result_df.head(50).to_dict(orient="records")
        columns = list(result_df.columns)
        summary = {
            "total": len(result_df),
            "churn": churn_count,
            "retained": len(result_df) - churn_count,
        }
        flash(f"Successfully predicted churn for {len(result_df)} customers.", "success")

    return render_template(
        "upload.html",
        table_data=table_data,
        columns=columns,
        result_filename=result_filename,
        summary=summary,
    )


@app.route("/bulk/download/<filename>")
@login_required
def download_bulk_result(filename):
    safe_name = os.path.basename(filename)
    path = os.path.join(UPLOAD_RESULTS_DIR, safe_name)
    if not os.path.exists(path):
        flash("File not found.", "danger")
        return redirect(url_for("bulk"))
    return send_file(path, as_attachment=True, download_name=safe_name)


# --------------------------------------------------------------------------
# Analytics dashboard
# --------------------------------------------------------------------------
@app.route("/analytics")
@login_required
def analytics():
    metrics = get_metrics()
    return render_template("analytics.html", metrics=metrics)


@app.route("/api/analytics/summary")
@login_required
def api_analytics_summary():
    conn = get_connection()
    total = conn.execute("SELECT COUNT(*) c FROM predictions").fetchone()["c"]
    churn = conn.execute("SELECT COUNT(*) c FROM predictions WHERE churn_prediction='Yes'").fetchone()["c"]
    conn.close()
    active = total - churn
    pct = round((churn / total) * 100, 1) if total else 0
    return jsonify(
        {"total_customers": total, "churn_predicted": churn, "active_customers": active, "churn_percentage": pct}
    )


@app.route("/api/analytics/charts")
@login_required
def api_analytics_charts():
    """Aggregate stored prediction inputs to feed the Chart.js dashboards."""
    conn = get_connection()
    rows = conn.execute("SELECT input_json, churn_prediction, probability, created_at FROM predictions").fetchall()
    conn.close()

    contract_counts = {"Month-to-month": 0, "One year": 0, "Two year": 0}
    internet_counts = {}
    gender_counts = {"Male": 0, "Female": 0}
    payment_counts = {}
    tenure_buckets = {"0-12": 0, "13-24": 0, "25-48": 0, "49-72": 0}
    monthly_charge_buckets = {"<30": 0, "30-60": 0, "60-90": 0, "90+": 0}
    monthly_trend = {}

    for row in rows:
        try:
            data = json.loads(row["input_json"])
        except (json.JSONDecodeError, TypeError):
            data = {}

        contract = data.get("Contract")
        if contract in contract_counts:
            contract_counts[contract] += 1

        internet = data.get("InternetService")
        if internet:
            internet_counts[internet] = internet_counts.get(internet, 0) + 1

        gender = data.get("gender") or data.get("Gender")
        if gender in gender_counts:
            gender_counts[gender] += 1

        payment = data.get("PaymentMethod")
        if payment:
            payment_counts[payment] = payment_counts.get(payment, 0) + 1

        try:
            tenure = float(data.get("tenure", 0))
            if tenure <= 12:
                tenure_buckets["0-12"] += 1
            elif tenure <= 24:
                tenure_buckets["13-24"] += 1
            elif tenure <= 48:
                tenure_buckets["25-48"] += 1
            else:
                tenure_buckets["49-72"] += 1
        except (TypeError, ValueError):
            pass

        try:
            charge = float(data.get("MonthlyCharges", 0))
            if charge < 30:
                monthly_charge_buckets["<30"] += 1
            elif charge < 60:
                monthly_charge_buckets["30-60"] += 1
            elif charge < 90:
                monthly_charge_buckets["60-90"] += 1
            else:
                monthly_charge_buckets["90+"] += 1
        except (TypeError, ValueError):
            pass

        month_key = str(row["created_at"])[:7] if row["created_at"] else "unknown"
        bucket = monthly_trend.setdefault(month_key, {"total": 0, "churn": 0})
        bucket["total"] += 1
        if row["churn_prediction"] == "Yes":
            bucket["churn"] += 1

    sorted_months = sorted(monthly_trend.keys())
    trend_labels = sorted_months
    trend_values = [monthly_trend[m]["churn"] for m in sorted_months]

    return jsonify(
        {
            "contract": contract_counts,
            "internet_service": internet_counts,
            "gender": gender_counts,
            "payment_method": payment_counts,
            "tenure_buckets": tenure_buckets,
            "monthly_charge_buckets": monthly_charge_buckets,
            "monthly_trend": {"labels": trend_labels, "churn_counts": trend_values},
        }
    )


# --------------------------------------------------------------------------
# Prediction history
# --------------------------------------------------------------------------
@app.route("/history")
@login_required
def history():
    search = request.args.get("search", "").strip()
    risk_filter = request.args.get("risk", "")
    page = max(int(request.args.get("page", 1)), 1)
    per_page = 10

    query = "SELECT * FROM predictions WHERE 1=1"
    params = []
    if search:
        query += " AND customer_name LIKE ?"
        params.append(f"%{search}%")
    if risk_filter:
        query += " AND risk_level = ?"
        params.append(risk_filter)

    count_query = query.replace("SELECT *", "SELECT COUNT(*) c")
    conn = get_connection()
    total = conn.execute(count_query, params).fetchone()["c"]

    query += " ORDER BY created_at DESC LIMIT ? OFFSET ?"
    params_page = params + [per_page, (page - 1) * per_page]
    rows = conn.execute(query, params_page).fetchall()
    conn.close()

    total_pages = max((total + per_page - 1) // per_page, 1)

    return render_template(
        "history.html",
        rows=rows,
        search=search,
        risk_filter=risk_filter,
        page=page,
        total_pages=total_pages,
        total=total,
    )


@app.route("/history/delete/<int:pred_id>", methods=["POST"])
@login_required
def delete_history(pred_id):
    conn = get_connection()
    conn.execute("DELETE FROM predictions WHERE id = ? AND user_id = ?", (pred_id, session["user_id"]))
    conn.commit()
    conn.close()
    flash("Prediction record deleted.", "info")
    return redirect(request.referrer or url_for("history"))


# --------------------------------------------------------------------------
# Reports
# --------------------------------------------------------------------------
@app.route("/reports")
@login_required
def reports():
    conn = get_connection()
    total = conn.execute("SELECT COUNT(*) c FROM predictions").fetchone()["c"]
    churn = conn.execute("SELECT COUNT(*) c FROM predictions WHERE churn_prediction='Yes'").fetchone()["c"]
    conn.close()
    stats = {
        "Total Predictions": total,
        "Predicted to Churn": churn,
        "Predicted to Stay": total - churn,
        "Churn Rate": f"{round((churn / total) * 100, 1) if total else 0}%",
    }
    return render_template("reports.html", stats=stats)


@app.route("/reports/csv")
@login_required
def report_csv():
    conn = get_connection()
    rows = conn.execute("SELECT * FROM predictions ORDER BY created_at DESC").fetchall()
    conn.close()

    df = pd.DataFrame([dict(r) for r in rows])
    buffer = io.StringIO()
    df.to_csv(buffer, index=False)
    mem = io.BytesIO(buffer.getvalue().encode("utf-8"))
    return send_file(
        mem,
        mimetype="text/csv",
        as_attachment=True,
        download_name=f"prediction_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
    )


@app.route("/reports/pdf")
@login_required
def report_pdf():
    conn = get_connection()
    rows = conn.execute("SELECT * FROM predictions ORDER BY created_at DESC LIMIT 100").fetchall()
    total = conn.execute("SELECT COUNT(*) c FROM predictions").fetchone()["c"]
    churn = conn.execute("SELECT COUNT(*) c FROM predictions WHERE churn_prediction='Yes'").fetchone()["c"]
    conn.close()

    stats = {
        "Total Predictions": total,
        "Predicted to Churn": churn,
        "Predicted to Stay": total - churn,
        "Churn Rate": f"{round((churn / total) * 100, 1) if total else 0}%",
    }
    buffer = generate_history_summary_pdf([dict(r) for r in rows], stats)
    return send_file(
        buffer,
        mimetype="application/pdf",
        as_attachment=True,
        download_name=f"prediction_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf",
    )


# --------------------------------------------------------------------------
# Error handlers
# --------------------------------------------------------------------------
@app.errorhandler(404)
def not_found(e):
    return render_template("404.html"), 404


@app.errorhandler(413)
def too_large(e):
    flash("Uploaded file is too large (max 8 MB).", "danger")
    return redirect(url_for("bulk"))


if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5000)
