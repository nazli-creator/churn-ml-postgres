"""
STEP 4: Streamlit web app.
Shows the model results stored in PostgreSQL, and lets the user add a new customer,
score it with the model and save the prediction back to the database.

Usage: streamlit run src/app.py
"""
import uuid
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st
from sqlalchemy import text

from db import get_engine
from features import FEATURE_COLS, FEATURE_QUERY, clean, risk_level

st.set_page_config(page_title="Customer Churn Prediction", layout="wide")
engine = get_engine()
MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "best_model.joblib"


def run_query(sql, **params):
    """Run a SELECT query and return the result as a DataFrame."""
    with engine.connect() as conn:
        return pd.read_sql(text(sql), conn, params=params)


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


st.title("Customer Churn Prediction")
st.caption("Data is read from PostgreSQL, scored by a scikit-learn model, "
           "and the predictions are stored back in PostgreSQL.")

runs = run_query("""
    SELECT run_id, model_name, trained_at, accuracy, precision_ AS precision,
           recall, f1_score, roc_auc, is_best
    FROM model_runs ORDER BY run_id DESC
""")
if runs.empty:
    st.warning("No trained model yet. Run `python3 src/train.py` first.")
    st.stop()

best = runs[runs["is_best"]].iloc[0]
best_run = int(best["run_id"])

tab1, tab2, tab3, tab4 = st.tabs(
    ["Model performance", "Predictions", "Customer lookup", "Score a new customer"])

# ---------- Tab 1: model metrics (table model_runs) ----------
with tab1:
    st.subheader(f"Best model: {best['model_name']} (run #{best_run})")
    cols = st.columns(5)
    for col, key in zip(cols, ["accuracy", "precision", "recall", "f1_score", "roc_auc"]):
        col.metric(key.replace("_", " ").title(), f"{float(best[key]):.3f}")
    st.markdown("**All training runs** (table `model_runs`)")
    st.dataframe(runs, hide_index=True)

# ---------- Tab 2: predictions (table predictions) ----------
with tab2:
    counts = run_query("""
        SELECT risk_level, COUNT(*) AS customers
        FROM predictions WHERE run_id = :r GROUP BY risk_level
    """, r=best_run)
    counts["risk_level"] = pd.Categorical(counts["risk_level"], ["LOW", "MEDIUM", "HIGH"], ordered=True)
    counts = counts.sort_values("risk_level")

    left, right = st.columns([1, 2])
    left.markdown("**Customers per risk level**")
    left.bar_chart(counts.set_index("risk_level"))

    level = right.selectbox("Show customers with risk level", ["HIGH", "MEDIUM", "LOW"])
    customers = run_query("""
        SELECT p.customer_id, p.churn_probability, p.predicted_churn,
               f.churned AS actual_churn, f.contract_type, f.tenure_months, f.monthly_charges
        FROM predictions p
        JOIN v_customer_features f ON f.customer_id = p.customer_id
        WHERE p.run_id = :r AND p.risk_level = :lvl
        ORDER BY p.churn_probability DESC
        LIMIT 200
    """, r=best_run, lvl=level)
    right.dataframe(customers, hide_index=True)

# ---------- Tab 3: look up one customer ----------
with tab3:
    customer_id = st.text_input("Customer ID", "7590-VHVEG")
    if customer_id:
        info = run_query(FEATURE_QUERY + " WHERE customer_id = :c", c=customer_id)
        if info.empty:
            st.error("Customer not found.")
        else:
            st.dataframe(info.T.rename(columns={0: "value"}).astype(str))
            history = run_query("""
                SELECT p.run_id, r.model_name, p.churn_probability, p.risk_level, p.predicted_at
                FROM predictions p JOIN model_runs r ON r.run_id = p.run_id
                WHERE p.customer_id = :c ORDER BY p.predicted_at DESC
            """, c=customer_id)
            st.markdown("**Prediction history** (table `predictions`)")
            st.dataframe(history, hide_index=True)

# ---------- Tab 4: new customer -> DB -> model -> DB ----------
with tab4:
    st.write("The new customer is saved to the database, read back through the feature view, "
             "scored by the model, and the prediction is saved to the `predictions` table.")
    yes_no = ["No", "Yes"]
    service = ["No", "Yes", "No internet service"]

    with st.form("new_customer"):
        a, b, c = st.columns(3)
        gender = a.selectbox("Gender", ["Female", "Male"])
        senior = a.selectbox("Senior citizen", yes_no)
        partner = a.selectbox("Partner", yes_no)
        dependents = a.selectbox("Dependents", yes_no)
        tenure = a.number_input("Tenure (months)", 0, 100, 2)

        contract = b.selectbox("Contract", run_query("SELECT name FROM contract_types ORDER BY name")["name"])
        payment = b.selectbox("Payment method", run_query("SELECT name FROM payment_methods ORDER BY name")["name"])
        paperless = b.selectbox("Paperless billing", yes_no, index=1)
        monthly = b.number_input("Monthly charges", 0.0, 200.0, 85.0)
        phone = b.selectbox("Phone service", yes_no, index=1)

        lines = c.selectbox("Multiple lines", ["No", "Yes", "No phone service"])
        internet = c.selectbox("Internet service", ["Fiber optic", "DSL", "No"])
        security = c.selectbox("Online security", service)
        backup = c.selectbox("Online backup", service)
        protection = c.selectbox("Device protection", service)
        support = c.selectbox("Tech support", service)
        tv = c.selectbox("Streaming TV", service)
        movies = c.selectbox("Streaming movies", service)

        submitted = st.form_submit_button("Save customer and predict")

    if submitted:
        new_id = "NEW-" + uuid.uuid4().hex[:8].upper()
        bundle = load_model()
        with engine.begin() as conn:
            # 1. Save the new customer into the three tables
            conn.execute(text("""
                INSERT INTO customers (customer_id, gender, senior_citizen, partner, dependents)
                VALUES (:id, :g, :s, :p, :d)
            """), {"id": new_id, "g": gender, "s": senior == "Yes",
                   "p": partner == "Yes", "d": dependents == "Yes"})
            conn.execute(text("""
                INSERT INTO accounts (customer_id, tenure_months, contract_type_id, payment_method_id,
                                      paperless_billing, monthly_charges, total_charges)
                VALUES (:id, :t,
                        (SELECT contract_type_id FROM contract_types WHERE name = :ct),
                        (SELECT payment_method_id FROM payment_methods WHERE name = :pm),
                        :pl, :mc, :tc)
            """), {"id": new_id, "t": tenure, "ct": contract, "pm": payment,
                   "pl": paperless == "Yes", "mc": monthly,
                   "tc": round(monthly * tenure, 2) if tenure > 0 else None})
            conn.execute(text("""
                INSERT INTO services (customer_id, phone_service, multiple_lines, internet_service,
                                      online_security, online_backup, device_protection,
                                      tech_support, streaming_tv, streaming_movies)
                VALUES (:id, :ps, :ml, :isv, :os, :ob, :dp, :ts, :tv, :mv)
            """), {"id": new_id, "ps": phone == "Yes", "ml": lines, "isv": internet,
                   "os": security, "ob": backup, "dp": protection, "ts": support,
                   "tv": tv, "mv": movies})

            # 2. Read the customer back from the database through the same view used in training
            row = pd.read_sql(text(FEATURE_QUERY + " WHERE customer_id = :c"), conn, params={"c": new_id})

            # 3. Score it with the trained model
            probability = float(bundle["pipeline"].predict_proba(clean(row)[FEATURE_COLS])[0, 1])

            # 4. Save the prediction back to the database
            conn.execute(text("""
                INSERT INTO predictions (run_id, customer_id, churn_probability, predicted_churn, risk_level)
                VALUES (:r, :c, :p, :pc, :rl)
            """), {"r": bundle["run_id"], "c": new_id, "p": round(probability, 4),
                   "pc": probability >= 0.5, "rl": risk_level(probability)})

        st.success(f"Saved customer **{new_id}**: churn probability **{probability:.1%}**, "
                   f"risk level **{risk_level(probability)}** (stored in `predictions`).")