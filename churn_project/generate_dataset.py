"""
generate_dataset.py
--------------------
Generates a realistic, synthetic telecom customer churn dataset and saves it
to datasets/telecom_churn.csv. The generation logic deliberately builds in
correlations between certain features (contract type, tenure, monthly
charges, support services, etc.) and the churn outcome so that machine
learning models trained on this data behave in a realistic, learnable way.

Run directly:
    python generate_dataset.py
"""

import numpy as np
import pandas as pd
import os

RANDOM_SEED = 42
NUM_CUSTOMERS = 2000


def generate_dataset(n=NUM_CUSTOMERS, seed=RANDOM_SEED):
    rng = np.random.default_rng(seed)

    gender = rng.choice(["Male", "Female"], size=n)
    senior_citizen = rng.choice([0, 1], size=n, p=[0.84, 0.16])
    partner = rng.choice(["Yes", "No"], size=n, p=[0.48, 0.52])
    dependents = rng.choice(["Yes", "No"], size=n, p=[0.30, 0.70])

    tenure = rng.integers(0, 73, size=n)  # months, 0-72

    phone_service = rng.choice(["Yes", "No"], size=n, p=[0.90, 0.10])
    multiple_lines = np.where(
        phone_service == "No",
        "No phone service",
        rng.choice(["Yes", "No"], size=n, p=[0.42, 0.58]),
    )

    internet_service = rng.choice(
        ["DSL", "Fiber optic", "No"], size=n, p=[0.34, 0.44, 0.22]
    )

    def dependent_service(base_p_yes):
        out = np.empty(n, dtype=object)
        for i in range(n):
            if internet_service[i] == "No":
                out[i] = "No internet service"
            else:
                out[i] = rng.choice(["Yes", "No"], p=[base_p_yes, 1 - base_p_yes])
        return out

    online_security = dependent_service(0.35)
    online_backup = dependent_service(0.40)
    device_protection = dependent_service(0.40)
    tech_support = dependent_service(0.35)
    streaming_tv = dependent_service(0.45)
    streaming_movies = dependent_service(0.45)

    contract = rng.choice(
        ["Month-to-month", "One year", "Two year"], size=n, p=[0.55, 0.24, 0.21]
    )
    paperless_billing = rng.choice(["Yes", "No"], size=n, p=[0.59, 0.41])
    payment_method = rng.choice(
        [
            "Electronic check",
            "Mailed check",
            "Bank transfer (automatic)",
            "Credit card (automatic)",
        ],
        size=n,
        p=[0.34, 0.23, 0.22, 0.21],
    )

    # Base monthly charge depends on services subscribed
    base_charge = np.full(n, 18.0)
    base_charge += np.where(phone_service == "Yes", 5.0, 0.0)
    base_charge += np.where(multiple_lines == "Yes", 5.0, 0.0)
    base_charge += np.where(internet_service == "DSL", 20.0, 0.0)
    base_charge += np.where(internet_service == "Fiber optic", 45.0, 0.0)
    for col in [
        online_security,
        online_backup,
        device_protection,
        tech_support,
        streaming_tv,
        streaming_movies,
    ]:
        base_charge += np.where(col == "Yes", 6.0, 0.0)

    noise = rng.normal(0, 4, size=n)
    monthly_charges = np.clip(base_charge + noise, 18.0, 120.0).round(2)

    total_charges = np.clip(monthly_charges * tenure + rng.normal(0, 15, size=n), 0, None).round(2)
    # New customers (tenure 0) commonly have TotalCharges == MonthlyCharges or 0
    total_charges = np.where(tenure == 0, monthly_charges, total_charges)

    # ---- Build churn probability from a logistic combination of features ----
    score = np.zeros(n)
    score += np.where(contract == "Month-to-month", 1.3, 0.0)
    score += np.where(contract == "One year", 0.3, 0.0)
    score += np.where(contract == "Two year", -1.2, 0.0)

    score += (24 - np.clip(tenure, 0, 24)) * 0.045  # low tenure -> higher churn
    score += (monthly_charges - 60) * 0.012  # higher charges -> higher churn
    score += np.where(internet_service == "Fiber optic", 0.35, 0.0)
    score += np.where(tech_support == "No", 0.25, 0.0)
    score += np.where(online_security == "No", 0.20, 0.0)
    score += np.where(paperless_billing == "Yes", 0.15, 0.0)
    score += np.where(payment_method == "Electronic check", 0.30, 0.0)
    score += np.where(senior_citizen == 1, 0.20, 0.0)
    score += np.where(partner == "No", 0.10, 0.0)
    score += np.where(dependents == "No", 0.10, 0.0)
    score += rng.normal(0, 0.6, size=n)  # random noise

    prob_churn = 1 / (1 + np.exp(-(score - 2.1)))
    churn = np.where(rng.random(n) < prob_churn, "Yes", "No")

    customer_id = [f"CUST-{str(i+1).zfill(5)}" for i in range(n)]

    df = pd.DataFrame(
        {
            "customerID": customer_id,
            "gender": gender,
            "SeniorCitizen": senior_citizen,
            "Partner": partner,
            "Dependents": dependents,
            "tenure": tenure,
            "PhoneService": phone_service,
            "MultipleLines": multiple_lines,
            "InternetService": internet_service,
            "OnlineSecurity": online_security,
            "OnlineBackup": online_backup,
            "DeviceProtection": device_protection,
            "TechSupport": tech_support,
            "StreamingTV": streaming_tv,
            "StreamingMovies": streaming_movies,
            "Contract": contract,
            "PaperlessBilling": paperless_billing,
            "PaymentMethod": payment_method,
            "MonthlyCharges": monthly_charges,
            "TotalCharges": total_charges,
            "Churn": churn,
        }
    )
    return df


if __name__ == "__main__":
    os.makedirs("datasets", exist_ok=True)
    df = generate_dataset()
    out_path = os.path.join("datasets", "telecom_churn.csv")
    df.to_csv(out_path, index=False)
    print(f"Generated {len(df)} customer records -> {out_path}")
    print(df["Churn"].value_counts(normalize=True))
