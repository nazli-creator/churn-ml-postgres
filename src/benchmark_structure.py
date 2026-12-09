"""
STEP 3: Does the data structure affect processing time or model performance?

Stores the SAME customer data in three ways inside PostgreSQL and compares them:
  A) Normalized tables   (6-table JOIN through v_customer_features)
  B) One flat table      (everything in a single table, no JOIN)
  C) JSONB documents     (one JSON document per customer, like MongoDB)

Usage: python3 src/benchmark_structure.py
"""
import statistics
import time
from pathlib import Path

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split
from sqlalchemy import text

from db import get_engine
from features import FEATURE_COLS, clean
from train import build_pipeline

REPEATS = 10  # each read is timed 10 times, the median is reported

QUERIES = {
    "A) Normalized tables (JOIN)": "SELECT * FROM v_customer_features",
    "B) Flat table": "SELECT * FROM customers_flat",
    "C) JSONB documents": """
        SELECT doc->>'customer_id'                            AS customer_id,
               doc->>'gender'                                 AS gender,
               (doc->>'senior_citizen')::boolean              AS senior_citizen,
               (doc->>'partner')::boolean                     AS partner,
               (doc->>'dependents')::boolean                  AS dependents,
               (doc->'account'->>'tenure_months')::int        AS tenure_months,
               doc->'account'->>'contract_type'               AS contract_type,
               doc->'account'->>'payment_method'              AS payment_method,
               (doc->'account'->>'paperless_billing')::boolean AS paperless_billing,
               (doc->'account'->>'monthly_charges')::numeric  AS monthly_charges,
               (doc->'account'->>'total_charges')::numeric    AS total_charges,
               (doc->'services'->>'phone_service')::boolean   AS phone_service,
               doc->'services'->>'multiple_lines'             AS multiple_lines,
               doc->'services'->>'internet_service'           AS internet_service,
               doc->'services'->>'online_security'            AS online_security,
               doc->'services'->>'online_backup'              AS online_backup,
               doc->'services'->>'device_protection'          AS device_protection,
               doc->'services'->>'tech_support'               AS tech_support,
               doc->'services'->>'streaming_tv'               AS streaming_tv,
               doc->'services'->>'streaming_movies'           AS streaming_movies,
               (doc->>'churned')::boolean                     AS churned
        FROM customers_doc
    """,
}

SIZE_QUERIES = {
    "A) Normalized tables (JOIN)": """
        SELECT pg_size_pretty(
            pg_total_relation_size('customers') + pg_total_relation_size('accounts') +
            pg_total_relation_size('services') + pg_total_relation_size('churn_labels') +
            pg_total_relation_size('contract_types') + pg_total_relation_size('payment_methods'))
    """,
    "B) Flat table": "SELECT pg_size_pretty(pg_total_relation_size('customers_flat'))",
    "C) JSONB documents": "SELECT pg_size_pretty(pg_total_relation_size('customers_doc'))",
}


def create_other_structures(conn):
    """Build the flat table and the JSONB table from the normalized data."""
    conn.execute(text("DROP TABLE IF EXISTS customers_flat, customers_doc"))

    # B) Flat table: copy the view's result into one real table
    conn.execute(text("CREATE TABLE customers_flat AS SELECT * FROM v_customer_features"))

    # C) JSONB: one nested JSON document per customer
    conn.execute(text("""
        CREATE TABLE customers_doc AS
        SELECT jsonb_build_object(
            'customer_id', customer_id, 'gender', gender, 'senior_citizen', senior_citizen,
            'partner', partner, 'dependents', dependents, 'churned', churned,
            'account', jsonb_build_object(
                'tenure_months', tenure_months, 'contract_type', contract_type,
                'payment_method', payment_method, 'paperless_billing', paperless_billing,
                'monthly_charges', monthly_charges, 'total_charges', total_charges),
            'services', jsonb_build_object(
                'phone_service', phone_service, 'multiple_lines', multiple_lines,
                'internet_service', internet_service, 'online_security', online_security,
                'online_backup', online_backup, 'device_protection', device_protection,
                'tech_support', tech_support, 'streaming_tv', streaming_tv,
                'streaming_movies', streaming_movies)
        ) AS doc
        FROM v_customer_features
    """))


def main():
    engine = get_engine()
    with engine.begin() as conn:
        create_other_structures(conn)
    print("Created customers_flat and customers_doc tables\n")

    results = []
    with engine.connect() as conn:
        for label, query in QUERIES.items():
            pd.read_sql(text(query), conn)  # warm-up read (fills the cache)

            # Time the read 10 times
            times = []
            for _ in range(REPEATS):
                start = time.perf_counter()
                df = pd.read_sql(text(query), conn)
                times.append((time.perf_counter() - start) * 1000)

            # Train the same Random Forest on this data
            data = clean(df)
            X, y = data[FEATURE_COLS], data["churned"].astype(int)
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=0.2, stratify=y, random_state=42)
            model = build_pipeline(RandomForestClassifier(
                n_estimators=300, max_depth=10, min_samples_leaf=5,
                class_weight="balanced", random_state=42, n_jobs=-1))
            model.fit(X_train, y_train)

            results.append({
                "structure": label,
                "storage": conn.execute(text(SIZE_QUERIES[label])).scalar(),
                "median_read_ms": round(statistics.median(times), 1),
                "f1_score": round(f1_score(y_test, model.predict(X_test)), 4),
            })

    table = pd.DataFrame(results)
    print(table.to_string(index=False))

    Path("docs").mkdir(exist_ok=True)
    table.to_csv("docs/structure_benchmark.csv", index=False)
    print("\nSaved the results to docs/structure_benchmark.csv")


if __name__ == "__main__":
    main()