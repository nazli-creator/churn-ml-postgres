"""
STEP 2: Train churn models on data read directly from PostgreSQL,
then write the results (metrics + predictions) back to PostgreSQL.

    PostgreSQL --(SQL)--> preprocessing --> model --> model_runs + predictions --> PostgreSQL

Usage: python3 src/train.py
"""
import json
import time
from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sqlalchemy import text

from db import get_engine
from features import (BOOL_COLS, CATEGORICAL_COLS, FEATURE_COLS, FEATURE_QUERY,
                      NUMERIC_COLS, clean, risk_level)


def build_pipeline(model):
    """Preprocessing + model in one pipeline."""
    preprocess = ColumnTransformer([
        ("num", StandardScaler(), NUMERIC_COLS),                            # normalization
        ("bool", "passthrough", BOOL_COLS),                                 # already 0/1
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_COLS),  # text -> 0/1 columns
    ])
    return Pipeline([("preprocess", preprocess), ("model", model)])


MODELS = {
    "LogisticRegression": LogisticRegression(max_iter=1000, class_weight="balanced"),
    "RandomForest": RandomForestClassifier(
        n_estimators=300, max_depth=10, min_samples_leaf=5,
        class_weight="balanced", random_state=42, n_jobs=-1),
}


def main():
    engine = get_engine()

    # ---------- 1. Read the data from PostgreSQL (no CSV!) ----------
    start = time.perf_counter()
    with engine.connect() as conn:
        raw = pd.read_sql(text(FEATURE_QUERY + " WHERE churned IS NOT NULL"), conn)
    query_ms = (time.perf_counter() - start) * 1000
    print(f"Read {len(raw)} rows from PostgreSQL in {query_ms:.1f} ms")

    # ---------- 2. Preprocessing ----------
    df = clean(raw)
    X = df[FEATURE_COLS]
    y = df["churned"].astype(int)
    print(f"Churn rate: {y.mean():.2%}")

    # ---------- 3. Train/test split (80% / 20%) ----------
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42)
    print(f"Training set: {len(X_train)} rows, test set: {len(X_test)} rows")

    # ---------- 4. Train and evaluate each model ----------
    results = []
    for name, model in MODELS.items():
        pipeline = build_pipeline(model)
        start = time.perf_counter()
        pipeline.fit(X_train, y_train)
        train_ms = (time.perf_counter() - start) * 1000

        probabilities = pipeline.predict_proba(X_test)[:, 1]
        predictions = (probabilities >= 0.5).astype(int)
        metrics = {
            "accuracy": accuracy_score(y_test, predictions),
            "precision": precision_score(y_test, predictions),
            "recall": recall_score(y_test, predictions),
            "f1": f1_score(y_test, predictions),
            "roc_auc": roc_auc_score(y_test, probabilities),
        }
        cm = confusion_matrix(y_test, predictions).tolist()

        print(f"\n{name} (training took {train_ms:.0f} ms)")
        for key, value in metrics.items():
            print(f"  {key:<10} {value:.4f}")
        print(f"  confusion matrix [[TN, FP], [FN, TP]] = {cm}")

        results.append({"name": name, "pipeline": pipeline, "metrics": metrics,
                        "cm": cm, "train_ms": train_ms})

    best = max(results, key=lambda r: r["metrics"]["f1"])
    print(f"\nBest model by F1: {best['name']}")

    # ---------- 5. Write the results back to PostgreSQL ----------
    with engine.begin() as conn:
        conn.execute(text("UPDATE model_runs SET is_best = false"))
        best_run_id = None
        for r in results:
            m = r["metrics"]
            params = {
                "train_size": len(X_train), "test_size": len(X_test),
                "query_ms": round(query_ms, 1), "train_ms": round(r["train_ms"], 1),
                "confusion_matrix": r["cm"],
            }
            run_id = conn.execute(text("""
                INSERT INTO model_runs (model_name, accuracy, precision_, recall,
                                        f1_score, roc_auc, is_best, params)
                VALUES (:name, :acc, :prec, :rec, :f1, :auc, :best, CAST(:params AS JSONB))
                RETURNING run_id
            """), {
                "name": r["name"], "acc": m["accuracy"], "prec": m["precision"],
                "rec": m["recall"], "f1": m["f1"], "auc": m["roc_auc"],
                "best": r is best, "params": json.dumps(params),
            }).scalar()
            if r is best:
                best_run_id = run_id

        # Score every customer with the best model and save the predictions
        all_probabilities = best["pipeline"].predict_proba(X)[:, 1]
        rows = [{
            "run": best_run_id,
            "cid": cid,
            "prob": round(float(p), 4),
            "pred": bool(p >= 0.5),
            "risk": risk_level(p),
        } for cid, p in zip(df["customer_id"], all_probabilities)]
        conn.execute(text("""
            INSERT INTO predictions (run_id, customer_id, churn_probability, predicted_churn, risk_level)
            VALUES (:run, :cid, :prob, :pred, :risk)
        """), rows)
    print(f"Saved {len(rows)} predictions to the predictions table (run_id={best_run_id})")

    # ---------- 6. Save the trained model to a file (used by the web app) ----------
    Path("models").mkdir(exist_ok=True)
    joblib.dump({"pipeline": best["pipeline"], "run_id": best_run_id, "model_name": best["name"]},
                "models/best_model.joblib")
    print("Saved the model to models/best_model.joblib")


if __name__ == "__main__":
    main()