"""Feature definitions and data cleaning, shared by training and the web app."""
import pandas as pd

# Column groups the model uses
NUMERIC_COLS = ["tenure_months", "monthly_charges", "total_charges"]
BOOL_COLS = ["senior_citizen", "partner", "dependents", "paperless_billing", "phone_service"]
CATEGORICAL_COLS = [
    "gender", "contract_type", "payment_method", "multiple_lines", "internet_service",
    "online_security", "online_backup", "device_protection", "tech_support",
    "streaming_tv", "streaming_movies",
]
FEATURE_COLS = NUMERIC_COLS + BOOL_COLS + CATEGORICAL_COLS

# The SQL query that reads the model's input directly from the database
FEATURE_QUERY = "SELECT * FROM v_customer_features"


def clean(df):
    """Cleaning steps applied before the model."""
    df = df.copy()
    # PostgreSQL NUMERIC values arrive as Decimal objects -> convert to float
    for col in NUMERIC_COLS:
        df[col] = pd.to_numeric(df[col], errors="coerce").astype(float)
    # total_charges is NULL for customers with 0 months of tenure -> they have paid nothing yet
    df["total_charges"] = df["total_charges"].fillna(0.0)
    # True/False -> 1/0
    for col in BOOL_COLS:
        df[col] = df[col].astype(int)
    return df


def risk_level(probability):
    """Turn a churn probability into a risk level."""
    if probability >= 0.70:
        return "HIGH"
    if probability >= 0.40:
        return "MEDIUM"
    return "LOW"