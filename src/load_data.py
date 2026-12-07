"""
STEP 1: Import the CSV file into PostgreSQL.
The CSV is used only once, here. The model will later read the data with SQL.
Usage: python3 src/load_data.py
"""
import pandas as pd
from sqlalchemy import text

from db import get_engine

CSV_PATH = "data/WA_Fn-UseC_-Telco-Customer-Churn.csv"


def yes_no(column):
    """Convert 'Yes'/'No' strings to True/False."""
    return column.map({"Yes": True, "No": False})


def main():
    # ---------- 1. Read the CSV ----------
    df = pd.read_csv(CSV_PATH)
    print(f"Read {len(df)} rows from the CSV")

    # ---------- 2. Cleaning ----------
    # TotalCharges contains a blank (" ") for new customers -> convert to number, blanks become NULL
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    print(f"Missing TotalCharges values: {df['TotalCharges'].isna().sum()}")

    engine = get_engine()

    # ---------- 3. Empty the tables (so the script can be run again) ----------
    with engine.begin() as conn:
        conn.execute(text(
            "TRUNCATE predictions, model_runs, churn_labels, services, accounts, "
            "customers, contract_types, payment_methods RESTART IDENTITY CASCADE"
        ))

        # ---------- 4. Fill the lookup tables ----------
        for name in sorted(df["Contract"].unique()):
            conn.execute(text("INSERT INTO contract_types (name) VALUES (:n)"), {"n": name})
        for name in sorted(df["PaymentMethod"].unique()):
            conn.execute(text("INSERT INTO payment_methods (name) VALUES (:n)"), {"n": name})

        # Name -> id dictionaries, e.g. {"Month-to-month": 1, "One year": 2, ...}
        contract_ids = dict(conn.execute(text("SELECT name, contract_type_id FROM contract_types")).all())
        payment_ids = dict(conn.execute(text("SELECT name, payment_method_id FROM payment_methods")).all())

    # ---------- 5. Split the CSV into tables ----------
    customers = pd.DataFrame({
        "customer_id": df["customerID"],
        "gender": df["gender"],
        "senior_citizen": df["SeniorCitizen"].astype(bool),
        "partner": yes_no(df["Partner"]),
        "dependents": yes_no(df["Dependents"]),
    })

    accounts = pd.DataFrame({
        "customer_id": df["customerID"],
        "tenure_months": df["tenure"],
        "contract_type_id": df["Contract"].map(contract_ids),
        "payment_method_id": df["PaymentMethod"].map(payment_ids),
        "paperless_billing": yes_no(df["PaperlessBilling"]),
        "monthly_charges": df["MonthlyCharges"],
        "total_charges": df["TotalCharges"],
    })

    services = pd.DataFrame({
        "customer_id": df["customerID"],
        "phone_service": yes_no(df["PhoneService"]),
        "multiple_lines": df["MultipleLines"],
        "internet_service": df["InternetService"],
        "online_security": df["OnlineSecurity"],
        "online_backup": df["OnlineBackup"],
        "device_protection": df["DeviceProtection"],
        "tech_support": df["TechSupport"],
        "streaming_tv": df["StreamingTV"],
        "streaming_movies": df["StreamingMovies"],
    })

    labels = pd.DataFrame({
        "customer_id": df["customerID"],
        "churned": yes_no(df["Churn"]),
    })

    # ---------- 6. Write to the database ----------
    # Order matters: customers first, because the other tables reference it (foreign key)
    for table_name, table in [("customers", customers), ("accounts", accounts),
                              ("services", services), ("churn_labels", labels)]:
        table.to_sql(table_name, engine, if_exists="append", index=False)
        print(f"  Inserted {len(table)} rows into {table_name}")

    # ---------- 7. Check ----------
    with engine.connect() as conn:
        n = conn.execute(text("SELECT COUNT(*) FROM v_customer_features")).scalar()
    print(f"Done! v_customer_features now returns {n} rows.")


if __name__ == "__main__":
    main()