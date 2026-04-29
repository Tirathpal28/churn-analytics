-- ============================================================
--  Customer Churn & Revenue Analytics System
--  Database Schema
-- ============================================================

CREATE TABLE customers (
    customer_id     SERIAL PRIMARY KEY,
    name            VARCHAR(120) NOT NULL,
    email           VARCHAR(180) UNIQUE NOT NULL,
    country         VARCHAR(60),
    acquisition_channel VARCHAR(50),
    signup_date     DATE NOT NULL,
    churned         BOOLEAN DEFAULT FALSE,
    churn_date      DATE
);

CREATE TABLE plans (
    plan_id         SERIAL PRIMARY KEY,
    plan_name       VARCHAR(60) NOT NULL,
    monthly_price   NUMERIC(10,2) NOT NULL,
    billing_cycle   VARCHAR(10) NOT NULL
);

CREATE TABLE subscriptions (
    subscription_id SERIAL PRIMARY KEY,
    customer_id     INT REFERENCES customers(customer_id),
    plan_id         INT REFERENCES plans(plan_id),
    start_date      DATE NOT NULL,
    end_date        DATE,
    status          VARCHAR(20) DEFAULT 'active'
);

CREATE TABLE revenue (
    revenue_id      SERIAL PRIMARY KEY,
    customer_id     INT REFERENCES customers(customer_id),
    subscription_id INT REFERENCES subscriptions(subscription_id),
    amount          NUMERIC(10,2) NOT NULL,
    payment_date    DATE NOT NULL,
    payment_status  VARCHAR(20) DEFAULT 'paid'
);

CREATE TABLE customer_events (
    event_id        SERIAL PRIMARY KEY,
    customer_id     INT REFERENCES customers(customer_id),
    event_type      VARCHAR(50),
    event_date      DATE NOT NULL
);

CREATE INDEX idx_sub_customer   ON subscriptions(customer_id);
CREATE INDEX idx_rev_customer   ON revenue(customer_id);
CREATE INDEX idx_rev_date       ON revenue(payment_date);
CREATE INDEX idx_evt_customer   ON customer_events(customer_id);
