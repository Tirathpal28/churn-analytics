-- ============================================================
--  Customer Churn & Revenue Analytics – SQL Queries
-- ============================================================

-- 1. MONTHLY CHURN RATE
WITH monthly_cohort AS (
    SELECT DATE_TRUNC('month', signup_date) AS cohort_month, COUNT(*) AS customers_at_start
    FROM customers GROUP BY 1
),
monthly_churned AS (
    SELECT DATE_TRUNC('month', churn_date) AS churn_month, COUNT(*) AS churned_count
    FROM customers WHERE churned = TRUE GROUP BY 1
)
SELECT mc.cohort_month, mc.customers_at_start,
    COALESCE(ch.churned_count, 0) AS churned,
    ROUND(COALESCE(ch.churned_count, 0)::NUMERIC / mc.customers_at_start * 100, 2) AS churn_rate_pct
FROM monthly_cohort mc
LEFT JOIN monthly_churned ch ON mc.cohort_month = ch.churn_month
ORDER BY mc.cohort_month;

-- 2. MONTHLY RETENTION RATE
WITH base AS (
    SELECT DATE_TRUNC('month', signup_date) AS month,
        COUNT(*) AS total_customers,
        SUM(CASE WHEN churned THEN 1 ELSE 0 END) AS churned_customers
    FROM customers GROUP BY 1
)
SELECT month, total_customers, churned_customers,
    total_customers - churned_customers AS retained_customers,
    ROUND((1 - churned_customers::NUMERIC / total_customers) * 100, 2) AS retention_rate_pct
FROM base ORDER BY month;

-- 3. AVERAGE REVENUE PER USER (ARPU)
WITH mrr AS (
    SELECT DATE_TRUNC('month', r.payment_date) AS month,
        SUM(r.amount) AS total_revenue,
        COUNT(DISTINCT r.customer_id) AS paying_customers
    FROM revenue r WHERE r.payment_status = 'paid' GROUP BY 1
)
SELECT month, total_revenue, paying_customers,
    ROUND(total_revenue / paying_customers, 2) AS arpu
FROM mrr ORDER BY month;

-- 4a. HISTORICAL CLV PER CUSTOMER
SELECT c.customer_id, c.name, c.acquisition_channel, p.plan_name,
    MIN(r.payment_date) AS first_payment, MAX(r.payment_date) AS last_payment,
    COUNT(r.revenue_id) AS total_payments, SUM(r.amount) AS lifetime_revenue, c.churned
FROM customers c
JOIN subscriptions s ON c.customer_id = s.customer_id
JOIN plans p ON s.plan_id = p.plan_id
JOIN revenue r ON c.customer_id = r.customer_id AND r.payment_status = 'paid'
GROUP BY c.customer_id, c.name, c.acquisition_channel, p.plan_name, c.churned
ORDER BY lifetime_revenue DESC;

-- 4b. AGGREGATE CLV BY PLAN
WITH plan_metrics AS (
    SELECT p.plan_name,
        COUNT(DISTINCT c.customer_id) AS customers,
        ROUND(AVG(r.amount), 2) AS avg_monthly_payment,
        ROUND(SUM(CASE WHEN c.churned THEN 1 ELSE 0 END)::NUMERIC / COUNT(DISTINCT c.customer_id), 4) AS churn_rate,
        ROUND(AVG(total_rev.ltv), 2) AS avg_ltv
    FROM customers c
    JOIN subscriptions s ON c.customer_id = s.customer_id
    JOIN plans p ON s.plan_id = p.plan_id
    JOIN revenue r ON c.customer_id = r.customer_id AND r.payment_status = 'paid'
    JOIN (SELECT customer_id, SUM(amount) AS ltv FROM revenue WHERE payment_status = 'paid' GROUP BY customer_id) total_rev ON c.customer_id = total_rev.customer_id
    GROUP BY p.plan_name
)
SELECT plan_name, customers, avg_monthly_payment,
    ROUND(churn_rate * 100, 2) AS churn_rate_pct,
    ROUND(avg_monthly_payment / NULLIF(churn_rate, 0), 2) AS predicted_clv,
    avg_ltv AS historical_ltv
FROM plan_metrics ORDER BY predicted_clv DESC;

-- 5. COHORT RETENTION ANALYSIS
WITH cohort_start AS (
    SELECT customer_id, DATE_TRUNC('month', signup_date) AS cohort_month FROM customers
),
monthly_activity AS (
    SELECT DISTINCT customer_id, DATE_TRUNC('month', payment_date) AS active_month
    FROM revenue WHERE payment_status = 'paid'
),
cohort_activity AS (
    SELECT cs.cohort_month, ma.active_month,
        COUNT(DISTINCT cs.customer_id) AS active_customers,
        EXTRACT(YEAR FROM AGE(ma.active_month, cs.cohort_month)) * 12
          + EXTRACT(MONTH FROM AGE(ma.active_month, cs.cohort_month)) AS month_number
    FROM cohort_start cs JOIN monthly_activity ma ON cs.customer_id = ma.customer_id
    GROUP BY cs.cohort_month, ma.active_month
),
cohort_size AS (SELECT cohort_month, COUNT(*) AS total_customers FROM cohort_start GROUP BY cohort_month)
SELECT ca.cohort_month, ca.month_number, ca.active_customers, cs.total_customers,
    ROUND(ca.active_customers::NUMERIC / cs.total_customers * 100, 1) AS retention_pct
FROM cohort_activity ca JOIN cohort_size cs ON ca.cohort_month = cs.cohort_month
WHERE ca.month_number BETWEEN 0 AND 12
ORDER BY ca.cohort_month, ca.month_number;

-- 6. CHURN BY ACQUISITION CHANNEL
SELECT acquisition_channel, COUNT(*) AS total_customers,
    SUM(CASE WHEN churned THEN 1 ELSE 0 END) AS churned_customers,
    ROUND(SUM(CASE WHEN churned THEN 1 ELSE 0 END)::NUMERIC / COUNT(*) * 100, 2) AS churn_rate_pct,
    ROUND(AVG(rev.customer_ltv), 2) AS avg_ltv
FROM customers c
LEFT JOIN (SELECT customer_id, SUM(amount) AS customer_ltv FROM revenue WHERE payment_status = 'paid' GROUP BY customer_id) rev ON c.customer_id = rev.customer_id
GROUP BY acquisition_channel ORDER BY churn_rate_pct DESC;

-- 7. MRR MOVEMENT
WITH sub_revenue AS (
    SELECT s.customer_id, DATE_TRUNC('month', r.payment_date) AS rev_month,
        SUM(r.amount) AS monthly_rev, p.plan_name
    FROM subscriptions s
    JOIN revenue r ON s.subscription_id = r.subscription_id AND r.payment_status = 'paid'
    JOIN plans p ON s.plan_id = p.plan_id
    GROUP BY s.customer_id, DATE_TRUNC('month', r.payment_date), p.plan_name
),
lagged AS (
    SELECT customer_id, rev_month, monthly_rev,
        LAG(monthly_rev) OVER (PARTITION BY customer_id ORDER BY rev_month) AS prev_rev
    FROM sub_revenue
)
SELECT rev_month,
    SUM(CASE WHEN prev_rev IS NULL THEN monthly_rev ELSE 0 END) AS new_mrr,
    SUM(CASE WHEN prev_rev IS NOT NULL AND monthly_rev > prev_rev THEN monthly_rev - prev_rev ELSE 0 END) AS expansion_mrr,
    SUM(CASE WHEN prev_rev IS NOT NULL AND monthly_rev < prev_rev THEN prev_rev - monthly_rev ELSE 0 END) AS contraction_mrr,
    SUM(monthly_rev) AS total_mrr
FROM lagged GROUP BY rev_month ORDER BY rev_month;

-- 8. FEATURE ENGINEERING FOR ML MODEL
SELECT c.customer_id, c.acquisition_channel, c.country, p.plan_name, p.monthly_price, p.billing_cycle,
    EXTRACT(YEAR FROM AGE(COALESCE(c.churn_date, CURRENT_DATE), c.signup_date)) * 12
      + EXTRACT(MONTH FROM AGE(COALESCE(c.churn_date, CURRENT_DATE), c.signup_date)) AS tenure_months,
    COUNT(DISTINCT r.revenue_id) AS total_payments,
    COALESCE(SUM(r.amount), 0) AS total_revenue,
    COALESCE(AVG(r.amount), 0) AS avg_monthly_revenue,
    COUNT(CASE WHEN r.payment_status = 'failed' THEN 1 END) AS failed_payments,
    COUNT(CASE WHEN e.event_type = 'support_ticket' THEN 1 END) AS support_tickets,
    COUNT(CASE WHEN e.event_type = 'login' THEN 1 END) AS login_count,
    COUNT(CASE WHEN e.event_type = 'downgrade_attempt' THEN 1 END) AS downgrade_attempts,
    c.churned::INT AS churned
FROM customers c
JOIN subscriptions s ON c.customer_id = s.customer_id AND s.status IN ('active','cancelled')
JOIN plans p ON s.plan_id = p.plan_id
LEFT JOIN revenue r ON c.customer_id = r.customer_id
LEFT JOIN customer_events e ON c.customer_id = e.customer_id
GROUP BY c.customer_id, c.acquisition_channel, c.country, p.plan_name, p.monthly_price, p.billing_cycle, c.signup_date, c.churn_date;
