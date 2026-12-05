-- =============================================
-- Customer Churn Project - Database Schema
-- =============================================

-- 1) Lookup tables
CREATE TABLE contract_types (
    contract_type_id SERIAL PRIMARY KEY,
    name             VARCHAR(30) UNIQUE NOT NULL
);

CREATE TABLE payment_methods (
    payment_method_id SERIAL PRIMARY KEY,
    name              VARCHAR(40) UNIQUE NOT NULL
);

-- 2) Customers (demographics)
CREATE TABLE customers (
    customer_id    VARCHAR(20) PRIMARY KEY,
    gender         VARCHAR(10) NOT NULL,
    senior_citizen BOOLEAN     NOT NULL,
    partner        BOOLEAN     NOT NULL,
    dependents     BOOLEAN     NOT NULL
);

-- 3) Accounts (contract and billing)
CREATE TABLE accounts (
    customer_id       VARCHAR(20) PRIMARY KEY REFERENCES customers(customer_id) ON DELETE CASCADE,
    tenure_months     INTEGER      NOT NULL CHECK (tenure_months >= 0),
    contract_type_id  INTEGER      NOT NULL REFERENCES contract_types(contract_type_id),
    payment_method_id INTEGER      NOT NULL REFERENCES payment_methods(payment_method_id),
    paperless_billing BOOLEAN      NOT NULL,
    monthly_charges   NUMERIC(8,2) NOT NULL,
    total_charges     NUMERIC(10,2)
);

-- 4) Services (subscribed services)
CREATE TABLE services (
    customer_id       VARCHAR(20) PRIMARY KEY REFERENCES customers(customer_id) ON DELETE CASCADE,
    phone_service     BOOLEAN     NOT NULL,
    multiple_lines    VARCHAR(20) NOT NULL,
    internet_service  VARCHAR(20) NOT NULL,
    online_security   VARCHAR(20) NOT NULL,
    online_backup     VARCHAR(20) NOT NULL,
    device_protection VARCHAR(20) NOT NULL,
    tech_support      VARCHAR(20) NOT NULL,
    streaming_tv      VARCHAR(20) NOT NULL,
    streaming_movies  VARCHAR(20) NOT NULL
);

-- 5) Churn labels (did the customer leave?)
CREATE TABLE churn_labels (
    customer_id VARCHAR(20) PRIMARY KEY REFERENCES customers(customer_id) ON DELETE CASCADE,
    churned     BOOLEAN NOT NULL
);

-- 6) Model runs (results of each training run)
CREATE TABLE model_runs (
    run_id      SERIAL PRIMARY KEY,
    model_name  VARCHAR(50)  NOT NULL,
    trained_at  TIMESTAMPTZ  NOT NULL DEFAULT now(),
    accuracy    NUMERIC(6,4),
    precision_  NUMERIC(6,4),
    recall      NUMERIC(6,4),
    f1_score    NUMERIC(6,4),
    roc_auc     NUMERIC(6,4),
    is_best     BOOLEAN      NOT NULL DEFAULT false,
    params      JSONB
);

-- 7) Predictions (model prediction for each customer)
CREATE TABLE predictions (
    prediction_id     SERIAL PRIMARY KEY,
    run_id            INTEGER      NOT NULL REFERENCES model_runs(run_id) ON DELETE CASCADE,
    customer_id       VARCHAR(20)  NOT NULL REFERENCES customers(customer_id) ON DELETE CASCADE,
    churn_probability NUMERIC(5,4) NOT NULL,
    predicted_churn   BOOLEAN      NOT NULL,
    risk_level        VARCHAR(10)  NOT NULL CHECK (risk_level IN ('LOW', 'MEDIUM', 'HIGH')),
    predicted_at      TIMESTAMPTZ  NOT NULL DEFAULT now(),
    UNIQUE (run_id, customer_id)
);

-- 8) Indexes (speed up queries)
CREATE INDEX idx_predictions_run      ON predictions(run_id);
CREATE INDEX idx_predictions_risk     ON predictions(run_id, risk_level);
CREATE INDEX idx_predictions_customer ON predictions(customer_id);

-- 9) View: joined table read by the model
CREATE VIEW v_customer_features AS
SELECT c.customer_id,
       c.gender, c.senior_citizen, c.partner, c.dependents,
       a.tenure_months, ct.name AS contract_type, pm.name AS payment_method,
       a.paperless_billing, a.monthly_charges, a.total_charges,
       s.phone_service, s.multiple_lines, s.internet_service, s.online_security,
       s.online_backup, s.device_protection, s.tech_support,
       s.streaming_tv, s.streaming_movies,
       l.churned
FROM customers c
JOIN accounts        a  ON a.customer_id = c.customer_id
JOIN contract_types  ct ON ct.contract_type_id = a.contract_type_id
JOIN payment_methods pm ON pm.payment_method_id = a.payment_method_id
JOIN services        s  ON s.customer_id = c.customer_id
LEFT JOIN churn_labels l ON l.customer_id = c.customer_id;