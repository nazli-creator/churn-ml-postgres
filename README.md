# Customer Churn Prediction: PostgreSQL + Machine Learning

This project predicts which telecom customers are likely to leave (churn). It integrates a
**PostgreSQL** database with a **scikit-learn** model, and data flows in both directions:

1. The Kaggle *Telco Customer Churn* dataset (7,043 customers) is imported **once** into normalized PostgreSQL tables.
2. The training script reads the data **directly from PostgreSQL with SQL**. The CSV is never used during training.
3. The data is preprocessed (cleaning, normalization, one-hot encoding), and Logistic Regression and Random Forest are trained and tested.
4. Metrics are written to the `model_runs` table, and one prediction per customer is written to the `predictions` table.
5. A Streamlit web app reads the results from the database and can score **new** customers, saving their predictions back to the database.

**Course:** Database Management Systems · **Student:** Nazlı Mutlu (230408018)

## Architecture

```mermaid
flowchart LR
    CSV[(Kaggle CSV<br/>one-time import)] -->|load_data.py| DB
    subgraph Docker
        DB[(PostgreSQL 16<br/>customers, accounts, services,<br/>churn_labels, model_runs, predictions)]
    end
    DB -->|SELECT FROM v_customer_features| TR[train.py<br/>preprocessing + LR / RF]
    TR -->|INSERT model_runs, predictions| DB
    TR -->|best_model.joblib| M[(Model file)]
    UI[Streamlit app<br/>app.py] -->|SQL queries| DB
    UI -->|INSERT new customer + prediction| DB
    M --> UI
    User((Browser)) -->|HTTP :8501| UI
```

All components run on a **single machine**. PostgreSQL runs in Docker, and Python connects to it
over TCP on port 5432 with SQLAlchemy and psycopg2. The browser connects to Streamlit over HTTP on port 8501.

## Project structure

```
churn-ml-postgres/
├── docker-compose.yml          # PostgreSQL 16 container
├── requirements.txt            # Python packages
├── data/
│   └── WA_Fn-UseC_-Telco-Customer-Churn.csv
├── sql/
│   └── schema.sql              # tables, indexes and feature view
├── src/
│   ├── db.py                   # database connection
│   ├── load_data.py            # STEP 1: CSV -> PostgreSQL (one time)
│   ├── features.py             # feature list, SQL query, cleaning
│   ├── train.py                # STEP 2: PostgreSQL -> model -> PostgreSQL
│   ├── benchmark_structure.py  # STEP 3: relational vs flat vs JSONB
│   └── app.py                  # STEP 4: Streamlit web app
└── docs/
    └── structure_benchmark.csv # benchmark results
```

## Setup and running

Requirements: **Docker Desktop** and **Python 3.10+**.

```bash
# 1. Clone the repository
git clone https://github.com/nazli-creator/churn-ml-postgres.git
cd churn-ml-postgres

# 2. Start PostgreSQL in Docker
docker compose up -d
docker ps                      # churn_db should be listed

# 3. Create the tables, indexes and view
docker exec -i churn_db psql -U churn -d churndb < sql/schema.sql

# 4. Create a virtual environment and install the packages
python3 -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 5. Import the dataset into PostgreSQL (one time)
python3 src/load_data.py

# 6. Train the models and write the results back to the database
python3 src/train.py

# 7. Compare the three data structures
python3 src/benchmark_structure.py

# 8. Start the web app, then open http://localhost:8501
streamlit run src/app.py
```

Useful commands:

```bash
docker exec -it churn_db psql -U churn -d churndb -c "\dt"                      # list tables
docker exec -it churn_db psql -U churn -d churndb -c "SELECT * FROM model_runs;" # model results
docker compose down -v                                                           # stop and delete all data
```

## Database design

| Table | Content | Relationship |
|---|---|---|
| `customers` | Demographics; `customer_id` primary key | Parent table |
| `accounts` | Tenure, contract, payment method, charges | 1:1 with `customers` |
| `services` | Phone, internet and support services | 1:1 with `customers` |
| `churn_labels` | Did the customer leave? | 1:1 with `customers` |
| `contract_types`, `payment_methods` | Lookup values | 1:N to `accounts` |
| `model_runs` | Metrics and settings (JSONB) of each trained model | 1:N to `predictions` |
| `predictions` | Churn probability and risk level per customer | FK to `model_runs` and `customers` |
| `v_customer_features` | View that joins six tables into one row per customer | Read by the model |

The schema is in third normal form. Foreign keys, CHECK constraints and `UNIQUE(run_id, customer_id)`
protect the data, and indexes on `predictions` speed up the web app's queries.

## Results

80/20 stratified train/test split (5,634 training and 1,409 test customers), `random_state=42`.

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | Training time |
|---|---|---|---|---|---|---|
| Logistic Regression | 0.742 | 0.509 | 0.800 | 0.622 | 0.839 | 51 ms |
| **Random Forest (best)** | **0.754** | **0.525** | 0.770 | **0.624** | 0.838 | 409 ms |

The Random Forest found 288 of the 374 customers who churned in the test set. Its predictions put
3,774 customers at LOW, 1,672 at MEDIUM and 1,597 at HIGH risk.

### Impact of the data structure

The same 7,043 customers were stored in three ways (median of 10 reads):

| Structure | Storage | Read time | F1 |
|---|---|---|---|
| Normalized tables (6-table JOIN) | 3,280 kB | 34.0 ms | 0.624 |
| Flat table | 1,536 kB | 29.3 ms | 0.624 |
| JSONB documents | 5,128 kB | 44.5 ms | 0.624 |

The storage structure does **not** change model quality, because the model receives the same features.
It changes storage size and read time. The normalized design was kept because it avoids duplicated
data and keeps the data consistent.

## Dataset

BlastChar. (2018). *Telco Customer Churn* [Data set]. Kaggle.
https://www.kaggle.com/datasets/blastchar/telco-customer-churn