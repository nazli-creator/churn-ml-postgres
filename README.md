# Customer Churn Prediction: PostgreSQL + Machine Learning

This project predicts which telecom customers are likely to leave (churn). It integrates a
**PostgreSQL** database with a **scikit-learn** model, and data flows in both directions:

1. The Kaggle *Telco Customer Churn* dataset (7,043 customers) is imported **once** into normalized PostgreSQL tables.
2. The training script reads the data **directly from PostgreSQL with SQL**. The CSV is never used during training.
3. The data is preprocessed (cleaning, normalization, one-hot encoding), and Logistic Regression and Random Forest are trained and tested.
4. Metrics are written to the `model_runs` table, and one prediction per customer is written to the `predictions` table.
5. A **FastAPI** REST API serves the results to an **HTML/CSS/JavaScript** web page, which can also score **new** customers and save their predictions back to the database.

**Course:** Database Management Systems · **Student:** Nazlı Mutlu (230408018)

## Architecture

![System architecture](docs/architecture.png)

| Component | Technology | Role |
|---|---|---|
| Database | PostgreSQL 16 in Docker | Stores customers, model runs and predictions |
| Data import | `load_data.py` (pandas, SQLAlchemy) | Loads the CSV into the normalized tables once |
| Training | `train.py` (scikit-learn) | Reads features with SQL, trains and tests models, writes results back |
| API | `api.py` (FastAPI, Uvicorn) | REST endpoints that read results and score new customers |
| Frontend | `frontend/` (HTML, CSS, JavaScript) | Web page that calls the API with `fetch()` |

All components run on a **single machine**. Python connects to PostgreSQL over TCP on port 5432 with
SQLAlchemy and psycopg2. The browser talks to the API over HTTP on port 8000 and exchanges JSON.

## Project structure

```
churn-ml-postgres/
├── docker-compose.yml          # PostgreSQL 16 container
├── requirements.txt            # Python packages (pinned versions)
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
│   └── api.py                  # STEP 4: FastAPI REST API
├── frontend/
│   ├── index.html              # page structure
│   ├── style.css               # page design
│   └── app.js                  # calls the API and fills the page
└── docs/
    ├── architecture.png        # architecture diagram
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

# 8. Start the API and the web page, then open http://localhost:8000
python3 src/api.py
```

The interactive API documentation is available at http://localhost:8000/docs.

## API endpoints

| Method | Endpoint | Returns |
|---|---|---|
| GET | `/` | The HTML web page |
| GET | `/api/model-runs` | All training runs from `model_runs` |
| GET | `/api/risk-summary` | Number of customers per risk level |
| GET | `/api/predictions?risk=HIGH` | Customers with the given risk level |
| GET | `/api/customers/{id}` | One customer's data and prediction history |
| GET | `/api/options` | Contract types and payment methods for the form |
| POST | `/api/customers` | Saves a new customer, scores it and saves the prediction |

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
protect the data, and indexes on `predictions` speed up the API's queries.

## Results

80/20 stratified train/test split (5,634 training and 1,409 test customers), `random_state=42`.

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Logistic Regression | 0.742 | 0.509 | 0.800 | 0.622 | 0.839 |
| **Random Forest (best)** | **0.754** | **0.525** | 0.770 | **0.624** | 0.838 |

The Random Forest found 288 of the 374 customers who churned in the test set.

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