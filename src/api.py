"""
STEP 4: REST API (FastAPI) + HTML frontend.

The API reads model results from PostgreSQL and returns them as JSON.
It can also save a new customer, score it with the trained model and save
the prediction back to the database. The HTML page in frontend/ calls this API.

Usage: python3 src/api.py   then open http://localhost:8000
"""
import uuid
from pathlib import Path

import joblib
import pandas as pd
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from sqlalchemy import text

from db import get_engine
from features import FEATURE_COLS, FEATURE_QUERY, clean, risk_level

BASE_DIR = Path(__file__).resolve().parent.parent
FRONTEND_DIR = BASE_DIR / "frontend"
MODEL_PATH = BASE_DIR / "models" / "best_model.joblib"

app = FastAPI(title="Customer Churn Prediction API")
engine = get_engine()
model_bundle = joblib.load(MODEL_PATH)  # trained pipeline saved by train.py


def query(sql, **params):
    """Run a SELECT query and return the rows as a list of dictionaries."""
    with engine.connect() as conn:
        rows = conn.execute(text(sql), params).mappings().all()
    return [dict(row) for row in rows]  # FastAPI turns these into JSON


def best_run_id():
    rows = query("SELECT run_id FROM model_runs WHERE is_best")
    if not rows:
        raise HTTPException(404, "No trained model yet. Run python3 src/train.py first.")
    return rows[0]["run_id"]


# ---------- Pages ----------
@app.get("/")
def home():
    return FileResponse(FRONTEND_DIR / "index.html")


app.mount("/static", StaticFiles(directory=FRONTEND_DIR), name="static")


# ---------- API: read results from the database ----------
@app.get("/api/model-runs")
def model_runs():
    """All training runs from the model_runs table, newest first."""
    return query("""
        SELECT run_id, model_name, trained_at, accuracy, precision_ AS precision,
               recall, f1_score, roc_auc, is_best
        FROM model_runs ORDER BY run_id DESC
    """)


@app.get("/api/risk-summary")
def risk_summary():
    """Number of customers per risk level for the best model."""
    return query("""
        SELECT risk_level, COUNT(*) AS customers
        FROM predictions WHERE run_id = :r GROUP BY risk_level
    """, r=best_run_id())


@app.get("/api/predictions")
def predictions(risk: str = "HIGH", limit: int = 100):
    """Customers with a given risk level, highest churn probability first."""
    if risk not in ("LOW", "MEDIUM", "HIGH"):
        raise HTTPException(400, "risk must be LOW, MEDIUM or HIGH")
    return query("""
        SELECT p.customer_id, p.churn_probability, p.predicted_churn,
               f.churned AS actual_churn, f.contract_type, f.tenure_months, f.monthly_charges
        FROM predictions p
        JOIN v_customer_features f ON f.customer_id = p.customer_id
        WHERE p.run_id = :r AND p.risk_level = :risk
        ORDER BY p.churn_probability DESC
        LIMIT :limit
    """, r=best_run_id(), risk=risk, limit=limit)


@app.get("/api/customers/{customer_id}")
def customer(customer_id: str):
    """One customer's features and prediction history."""
    info = query(FEATURE_QUERY + " WHERE customer_id = :c", c=customer_id)
    if not info:
        raise HTTPException(404, "Customer not found")
    history = query("""
        SELECT p.run_id, r.model_name, p.churn_probability, p.risk_level, p.predicted_at
        FROM predictions p JOIN model_runs r ON r.run_id = p.run_id
        WHERE p.customer_id = :c ORDER BY p.predicted_at DESC
    """, c=customer_id)
    return {"customer": info[0], "history": history}


@app.get("/api/options")
def options():
    """Values for the dropdown lists in the new-customer form."""
    return {
        "contract_types": [r["name"] for r in query("SELECT name FROM contract_types ORDER BY name")],
        "payment_methods": [r["name"] for r in query("SELECT name FROM payment_methods ORDER BY name")],
    }


# ---------- API: new customer -> database -> model -> database ----------
class NewCustomer(BaseModel):
    gender: str
    senior_citizen: bool
    partner: bool
    dependents: bool
    tenure_months: int
    contract_type: str
    payment_method: str
    paperless_billing: bool
    monthly_charges: float
    phone_service: bool
    multiple_lines: str
    internet_service: str
    online_security: str
    online_backup: str
    device_protection: str
    tech_support: str
    streaming_tv: str
    streaming_movies: str


@app.post("/api/customers")
def add_customer(c: NewCustomer):
    new_id = "NEW-" + uuid.uuid4().hex[:8].upper()
    total = round(c.monthly_charges * c.tenure_months, 2) if c.tenure_months > 0 else None

    with engine.begin() as conn:
        # 1. Save the new customer into the three tables
        conn.execute(text("""
            INSERT INTO customers (customer_id, gender, senior_citizen, partner, dependents)
            VALUES (:id, :gender, :senior, :partner, :dependents)
        """), {"id": new_id, "gender": c.gender, "senior": c.senior_citizen,
               "partner": c.partner, "dependents": c.dependents})
        conn.execute(text("""
            INSERT INTO accounts (customer_id, tenure_months, contract_type_id, payment_method_id,
                                  paperless_billing, monthly_charges, total_charges)
            VALUES (:id, :tenure,
                    (SELECT contract_type_id FROM contract_types WHERE name = :contract),
                    (SELECT payment_method_id FROM payment_methods WHERE name = :payment),
                    :paperless, :monthly, :total)
        """), {"id": new_id, "tenure": c.tenure_months, "contract": c.contract_type,
               "payment": c.payment_method, "paperless": c.paperless_billing,
               "monthly": c.monthly_charges, "total": total})
        conn.execute(text("""
            INSERT INTO services (customer_id, phone_service, multiple_lines, internet_service,
                                  online_security, online_backup, device_protection,
                                  tech_support, streaming_tv, streaming_movies)
            VALUES (:id, :phone, :lines, :internet, :security, :backup, :protection,
                    :support, :tv, :movies)
        """), {"id": new_id, "phone": c.phone_service, "lines": c.multiple_lines,
               "internet": c.internet_service, "security": c.online_security,
               "backup": c.online_backup, "protection": c.device_protection,
               "support": c.tech_support, "tv": c.streaming_tv, "movies": c.streaming_movies})

        # 2. Read the customer back through the same view used in training
        row = pd.read_sql(text(FEATURE_QUERY + " WHERE customer_id = :c"), conn, params={"c": new_id})

        # 3. Score it with the trained model
        probability = float(model_bundle["pipeline"].predict_proba(clean(row)[FEATURE_COLS])[0, 1])
        level = risk_level(probability)

        # 4. Save the prediction back to the database
        conn.execute(text("""
            INSERT INTO predictions (run_id, customer_id, churn_probability, predicted_churn, risk_level)
            VALUES (:r, :c, :p, :pc, :rl)
        """), {"r": model_bundle["run_id"], "c": new_id, "p": round(probability, 4),
               "pc": probability >= 0.5, "rl": level})

    return {"customer_id": new_id, "churn_probability": round(probability, 4), "risk_level": level}


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)