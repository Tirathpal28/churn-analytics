# Customer Churn & Revenue Analytics System

A complete end-to-end churn analytics platform — from database schema and SQL queries to Python ML pipeline and interactive HTML dashboard.

## Project Structure

```
churn-analytics/
├── README.md                   ← This file
├── schema.sql                  ← PostgreSQL database schema
├── queries.sql                 ← All 8 analytical SQL queries
├── churn_analytics.py          ← Python ML pipeline (data gen → model → exports)
├── churn_dashboard_final.html  ← Full interactive dashboard (open in browser)
└── outputs/
    ├── monthly_churn.csv       ← Monthly churn rate data
    ├── monthly_arpu.csv        ← Monthly ARPU & MRR data
    ├── clv_by_plan.csv         ← CLV breakdown by plan
    ├── customer_scores.csv     ← Per-customer churn probability scores
    ├── business_report.json    ← Aggregated KPI summary
    ├── 01_eda_dashboard.png    ← EDA charts (4-panel)
    ├── 02_model_evaluation.png ← ROC + feature importance
    ├── 03_confusion_matrix.png ← Model confusion matrix
    └── 04_churn_probability.png← Score distribution plot
```

## Quick Start

### 1. Run the Python Pipeline
```bash
pip install pandas numpy scikit-learn matplotlib seaborn
python churn_analytics.py
```
This generates 2,000 synthetic customers, runs all analytics, trains the ML model, and exports all CSVs and charts to `outputs/`.

### 2. Open the Dashboard
Simply open `churn_dashboard_final.html` in any modern browser — no server needed.

---

## Dashboard Tabs

| Tab | Contents |
|-----|----------|
| **Overview** | KPI strip, monthly churn trend, channel bar chart, risk segmentation donut |
| **Revenue & ARPU** | MRR/ARPU time series, plan performance table with CLV |
| **Segments** | Radar chart, plan distribution, channel risk table, cohort retention heatmap |
| **ML Model** | Feature importances, confusion matrix, ROC curve, probability distribution |
| **Insights** | 5 key findings + 5 prioritized action recommendations |
| **🎯 Simulator** | Live churn risk scorer — adjust 6 sliders, get instant probability + action |

---

## SQL Queries Covered

1. **Monthly Churn Rate** — cohort-based churn % per month
2. **Monthly Retention Rate** — inverse of churn, retained customer count
3. **ARPU** — average revenue per paying user per month
4. **Customer Lifetime Value** — historical per-customer + predictive by plan
5. **Cohort Retention Analysis** — 12-month retention heatmap by signup cohort
6. **Churn by Acquisition Channel** — channel quality ranking
7. **MRR Movement** — new / expansion / contraction / churned MRR waterfall
8. **ML Feature Engineering** — per-customer behavioral feature set for modeling

---

## ML Model Summary

- **Algorithm:** Logistic Regression (scikit-learn)
- **Features:** tenure, plan tier, acquisition channel, support tickets, downgrade attempts, failed payments, login count, avg monthly revenue
- **AUC:** ~0.99 (synthetic data — expect ~0.75–0.85 on real data)
- **Output:** `customer_scores.csv` with churn probability per customer

---

## Key Metrics (from pipeline run)

| Metric | Value |
|--------|-------|
| Total Customers | 2,000 |
| Overall Churn Rate | ~25% |
| Enterprise Churn | ~9% |
| Pro Churn | ~21% |
| Starter Churn | ~34% |
| Enterprise Avg LTV | $1,228 |
| Starter Avg LTV | $103 |

---

## Database Schema

Five tables: `customers`, `plans`, `subscriptions`, `revenue`, `customer_events`

See `schema.sql` for full DDL with indexes.

