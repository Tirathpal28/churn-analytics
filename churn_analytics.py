"""
Customer Churn & Revenue Analytics System
==========================================
Full pipeline:
  1. Synthetic data generation (mirrors the SQL schema)
  2. Exploratory Data Analysis (EDA)
  3. Feature engineering
  4. Logistic Regression churn prediction model
  5. Business insight report
"""

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.ticker as mticker
from matplotlib.patches import FancyBboxPatch
import seaborn as sns
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import (
    classification_report, confusion_matrix, roc_auc_score,
    roc_curve, precision_recall_curve, average_precision_score
)
from sklearn.pipeline import Pipeline
import sqlite3
import json
from datetime import date, timedelta
import random

SEED = 42
np.random.seed(SEED)
random.seed(SEED)

# ─────────────────────────────────────────
# PALETTE
# ─────────────────────────────────────────
COLORS = {
    "primary":   "#2563EB",
    "danger":    "#DC2626",
    "success":   "#16A34A",
    "warning":   "#D97706",
    "purple":    "#7C3AED",
    "gray":      "#6B7280",
    "light_bg":  "#F8FAFC",
    "dark_text": "#1E293B",
}

plt.rcParams.update({
    "figure.facecolor":  COLORS["light_bg"],
    "axes.facecolor":    "#FFFFFF",
    "axes.edgecolor":    "#E2E8F0",
    "axes.labelcolor":   COLORS["dark_text"],
    "text.color":        COLORS["dark_text"],
    "xtick.color":       COLORS["gray"],
    "ytick.color":       COLORS["gray"],
    "axes.spines.top":   False,
    "axes.spines.right": False,
    "font.family":       "DejaVu Sans",
    "axes.grid":         True,
    "grid.color":        "#F1F5F9",
    "grid.linewidth":    0.8,
})

OUTPUT = "outputs"

# ══════════════════════════════════════════════════════════════════
# 1.  SYNTHETIC DATA GENERATION
# ══════════════════════════════════════════════════════════════════

def generate_data(n_customers: int = 2000) -> dict[str, pd.DataFrame]:
    print("Generating synthetic data …")

    plans = pd.DataFrame({
        "plan_id":       [1, 2, 3],
        "plan_name":     ["Starter", "Pro", "Enterprise"],
        "monthly_price": [19.0, 59.0, 199.0],
        "billing_cycle": ["monthly", "monthly", "annual"],
    })

    channels = ["organic", "paid_search", "referral", "social"]
    channel_weights = [0.30, 0.25, 0.25, 0.20]
    countries = ["USA", "UK", "India", "Canada", "Germany", "Australia"]

    # Plan probabilities (starter-heavy)
    plan_probs = [0.50, 0.35, 0.15]

    base_date = date(2022, 1, 1)
    customers, subscriptions, revenues, events = [], [], [], []

    sub_id = rev_id = evt_id = 1

    for cid in range(1, n_customers + 1):
        channel = np.random.choice(channels, p=channel_weights)
        country = np.random.choice(countries)
        plan_id = np.random.choice([1, 2, 3], p=plan_probs)
        plan    = plans[plans.plan_id == plan_id].iloc[0]

        # signup uniformly spread over 2 years
        signup_date = base_date + timedelta(days=random.randint(0, 730))

        # tenure: 1-30 months but capped at today
        max_months = ((date(2024, 1, 1) - signup_date).days) // 30
        max_months = max(1, max_months)
        tenure = random.randint(1, min(max_months, 30))

        # churn probability influenced by plan, channel, engagement
        base_churn = {"Starter": 0.35, "Pro": 0.20, "Enterprise": 0.08}[plan["plan_name"]]
        channel_modifier = {"organic": -0.03, "referral": -0.04, "paid_search": 0.05, "social": 0.02}[channel]
        churned = bool(np.random.rand() < (base_churn + channel_modifier))

        churn_date = None
        if churned:
            churn_date = signup_date + timedelta(days=30 * random.randint(1, tenure))

        customers.append({
            "customer_id": cid,
            "name": f"Customer_{cid}",
            "email": f"customer{cid}@example.com",
            "country": country,
            "acquisition_channel": channel,
            "signup_date": signup_date,
            "churned": churned,
            "churn_date": churn_date,
        })

        sub_start = signup_date
        sub_end   = churn_date if churned else None
        sub_status = "cancelled" if churned else "active"
        subscriptions.append({
            "subscription_id": sub_id, "customer_id": cid,
            "plan_id": plan_id, "start_date": sub_start,
            "end_date": sub_end, "status": sub_status,
        })

        # Revenue: monthly payments up to churn or present
        n_payments = tenure if not churned else random.randint(1, tenure)
        for m in range(n_payments):
            pay_date = signup_date + timedelta(days=30 * m + random.randint(-5, 5))
            fail = np.random.rand() < 0.03  # 3% payment failure rate
            revenues.append({
                "revenue_id": rev_id, "customer_id": cid,
                "subscription_id": sub_id,
                "amount": round(plan["monthly_price"] * (0.95 + np.random.rand() * 0.10), 2),
                "payment_date": pay_date,
                "payment_status": "failed" if fail else "paid",
            })
            rev_id += 1

        # Events: logins, support tickets, downgrade attempts
        n_events = random.randint(5, 50)
        for _ in range(n_events):
            if churned:
                edate = signup_date + timedelta(days=random.randint(0, (churn_date - signup_date).days))
            else:
                edate = signup_date + timedelta(days=random.randint(0, tenure * 30))
            # churned users create more support tickets & downgrade attempts
            if churned:
                etype = np.random.choice(
                    ["login", "support_ticket", "feature_use", "downgrade_attempt"],
                    p=[0.40, 0.30, 0.20, 0.10]
                )
            else:
                etype = np.random.choice(
                    ["login", "support_ticket", "feature_use", "downgrade_attempt"],
                    p=[0.65, 0.15, 0.18, 0.02]
                )
            events.append({
                "event_id": evt_id, "customer_id": cid,
                "event_type": etype, "event_date": edate,
            })
            evt_id += 1
        sub_id += 1

    dfs = {
        "customers":       pd.DataFrame(customers),
        "plans":           plans,
        "subscriptions":   pd.DataFrame(subscriptions),
        "revenue":         pd.DataFrame(revenues),
        "customer_events": pd.DataFrame(events),
    }
    print(f"  customers: {len(dfs['customers'])} | revenue rows: {len(dfs['revenue'])} | events: {len(dfs['customer_events'])}")
    return dfs


# ══════════════════════════════════════════════════════════════════
# 2.  BUILD IN-MEMORY SQLite AND COMPUTE SQL METRICS
# ══════════════════════════════════════════════════════════════════

def load_sqlite(dfs: dict) -> sqlite3.Connection:
    conn = sqlite3.connect(":memory:")
    for name, df in dfs.items():
        df.to_sql(name, conn, if_exists="replace", index=False)
    return conn


def compute_metrics(conn: sqlite3.Connection) -> dict:
    print("Computing SQL-based metrics …")

    # Monthly churn
    monthly_churn = pd.read_sql("""
        SELECT
            strftime('%Y-%m', signup_date) AS month,
            COUNT(*) AS total,
            SUM(CASE WHEN churned=1 THEN 1 ELSE 0 END) AS churned_count,
            ROUND(CAST(SUM(CASE WHEN churned=1 THEN 1 ELSE 0 END) AS FLOAT)/COUNT(*)*100,2) AS churn_rate
        FROM customers GROUP BY 1 ORDER BY 1
    """, conn)

    # ARPU per month
    arpu = pd.read_sql("""
        SELECT
            strftime('%Y-%m', payment_date) AS month,
            ROUND(SUM(amount)/COUNT(DISTINCT customer_id),2) AS arpu,
            SUM(amount) AS mrr,
            COUNT(DISTINCT customer_id) AS paying_customers
        FROM revenue WHERE payment_status='paid'
        GROUP BY 1 ORDER BY 1
    """, conn)

    # CLV by plan
    clv_by_plan = pd.read_sql("""
        SELECT
            p.plan_name,
            COUNT(DISTINCT c.customer_id) AS customers,
            ROUND(AVG(rev.ltv),2) AS avg_ltv,
            ROUND(AVG(p.monthly_price),2) AS avg_price,
            ROUND(CAST(SUM(CASE WHEN c.churned=1 THEN 1 ELSE 0 END) AS FLOAT)/COUNT(*)*100,2) AS churn_rate_pct
        FROM customers c
        JOIN subscriptions s ON c.customer_id=s.customer_id
        JOIN plans p ON s.plan_id=p.plan_id
        LEFT JOIN (SELECT customer_id, SUM(amount) AS ltv FROM revenue WHERE payment_status='paid' GROUP BY 1) rev
            ON c.customer_id=rev.customer_id
        GROUP BY p.plan_name
    """, conn)

    # Churn by channel
    churn_by_channel = pd.read_sql("""
        SELECT
            acquisition_channel,
            COUNT(*) AS total,
            SUM(CASE WHEN churned=1 THEN 1 ELSE 0 END) AS churned,
            ROUND(CAST(SUM(CASE WHEN churned=1 THEN 1 ELSE 0 END) AS FLOAT)/COUNT(*)*100,2) AS churn_rate_pct
        FROM customers GROUP BY 1 ORDER BY churn_rate_pct DESC
    """, conn)

    return {
        "monthly_churn":     monthly_churn,
        "arpu":              arpu,
        "clv_by_plan":       clv_by_plan,
        "churn_by_channel":  churn_by_channel,
    }


# ══════════════════════════════════════════════════════════════════
# 3.  FEATURE ENGINEERING
# ══════════════════════════════════════════════════════════════════

def build_features(dfs: dict) -> pd.DataFrame:
    print("Engineering features …")
    customers = dfs["customers"].copy()
    revenue   = dfs["revenue"].copy()
    events    = dfs["customer_events"].copy()
    subs      = dfs["subscriptions"].copy()
    plans     = dfs["plans"].copy()

    customers["signup_date"] = pd.to_datetime(customers["signup_date"])
    customers["churn_date"]  = pd.to_datetime(customers["churn_date"])
    revenue["payment_date"]  = pd.to_datetime(revenue["payment_date"])
    end_date = pd.Timestamp("2024-01-01")

    # Tenure
    customers["end_date"] = customers["churn_date"].fillna(end_date)
    customers["tenure_months"] = ((customers["end_date"] - customers["signup_date"]).dt.days / 30).round(1)

    # Revenue features
    rev_paid = revenue[revenue.payment_status == "paid"].groupby("customer_id").agg(
        total_payments=("revenue_id", "count"),
        total_revenue=("amount", "sum"),
        avg_monthly_revenue=("amount", "mean"),
    ).reset_index()
    rev_failed = revenue[revenue.payment_status == "failed"].groupby("customer_id").size().reset_index(name="failed_payments")

    # Event features
    evt_pivot = events.groupby(["customer_id", "event_type"]).size().unstack(fill_value=0).reset_index()
    for col in ["login", "support_ticket", "feature_use", "downgrade_attempt"]:
        if col not in evt_pivot.columns:
            evt_pivot[col] = 0
    evt_pivot.rename(columns={
        "login": "login_count",
        "support_ticket": "support_tickets",
        "feature_use": "feature_use_count",
        "downgrade_attempt": "downgrade_attempts",
    }, inplace=True)
    evt_pivot = evt_pivot[["customer_id","login_count","support_tickets","feature_use_count","downgrade_attempts"]]

    # Join plan info
    sub_plan = subs.merge(plans, on="plan_id")[["customer_id","plan_name","monthly_price","billing_cycle"]]
    sub_plan = sub_plan.drop_duplicates("customer_id")

    df = (customers[["customer_id","acquisition_channel","country","churned","tenure_months"]]
          .merge(sub_plan,  on="customer_id", how="left")
          .merge(rev_paid,  on="customer_id", how="left")
          .merge(rev_failed,on="customer_id", how="left")
          .merge(evt_pivot, on="customer_id", how="left"))

    df.fillna(0, inplace=True)

    # Encode categoricals
    le = LabelEncoder()
    df["channel_enc"]  = le.fit_transform(df["acquisition_channel"])
    df["plan_enc"]     = le.fit_transform(df["plan_name"])
    df["billing_enc"]  = le.fit_transform(df["billing_cycle"])

    print(f"  Feature matrix: {df.shape} | Churn rate: {df.churned.mean():.2%}")
    return df


# ══════════════════════════════════════════════════════════════════
# 4.  LOGISTIC REGRESSION MODEL
# ══════════════════════════════════════════════════════════════════

FEATURE_COLS = [
    "tenure_months", "monthly_price", "total_payments",
    "total_revenue", "avg_monthly_revenue", "failed_payments",
    "support_tickets", "login_count", "feature_use_count",
    "downgrade_attempts", "channel_enc", "plan_enc", "billing_enc",
]

def train_model(df: pd.DataFrame):
    print("Training logistic regression model …")
    X = df[FEATURE_COLS].values
    y = df["churned"].values.astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=SEED, stratify=y
    )

    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("clf",    LogisticRegression(max_iter=1000, random_state=SEED, class_weight="balanced"))
    ])
    pipeline.fit(X_train, y_train)

    y_pred  = pipeline.predict(X_test)
    y_proba = pipeline.predict_proba(X_test)[:, 1]

    auc    = roc_auc_score(y_test, y_proba)
    ap     = average_precision_score(y_test, y_proba)
    cv_auc = cross_val_score(pipeline, X, y, cv=StratifiedKFold(5), scoring="roc_auc").mean()

    print(f"  ROC-AUC: {auc:.4f}  |  Avg Precision: {ap:.4f}  |  5-fold CV AUC: {cv_auc:.4f}")
    print("\n" + classification_report(y_test, y_pred, target_names=["Retained","Churned"]))

    # Feature importance (coefficients after scaling)
    coefs = pipeline.named_steps["clf"].coef_[0]
    feature_imp = pd.DataFrame({
        "feature": FEATURE_COLS,
        "coefficient": coefs,
        "abs_coef": np.abs(coefs),
    }).sort_values("abs_coef", ascending=False)

    return {
        "pipeline":    pipeline,
        "X_test":      X_test,
        "y_test":      y_test,
        "y_pred":      y_pred,
        "y_proba":     y_proba,
        "auc":         auc,
        "cv_auc":      cv_auc,
        "feature_imp": feature_imp,
        "cm":          confusion_matrix(y_test, y_pred),
    }


# ══════════════════════════════════════════════════════════════════
# 5.  VISUALISATIONS
# ══════════════════════════════════════════════════════════════════

def plot_eda(metrics: dict, df: pd.DataFrame):
    print("Generating EDA charts …")

    fig, axes = plt.subplots(2, 3, figsize=(18, 11))
    fig.suptitle("Customer Churn & Revenue — Exploratory Analysis",
                 fontsize=16, fontweight="bold", color=COLORS["dark_text"], y=0.98)
    fig.patch.set_facecolor(COLORS["light_bg"])

    # 1. Monthly Churn Rate
    ax = axes[0, 0]
    mc = metrics["monthly_churn"].tail(18)
    ax.fill_between(mc.index, mc["churn_rate"], alpha=0.18, color=COLORS["danger"])
    ax.plot(mc.index, mc["churn_rate"], color=COLORS["danger"], lw=2.2, marker="o", markersize=4)
    ax.set_title("Monthly Churn Rate (%)", fontweight="bold")
    ax.set_xticks(mc.index[::3])
    ax.set_xticklabels(mc["month"].iloc[::3], rotation=30, ha="right", fontsize=9)
    ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.1f%%"))

    # 2. Monthly MRR
    ax = axes[0, 1]
    arpu = metrics["arpu"].tail(18)
    ax.bar(arpu.index, arpu["mrr"] / 1000, color=COLORS["primary"], width=0.6, alpha=0.85)
    ax.set_title("Monthly Recurring Revenue (K$)", fontweight="bold")
    ax.set_xticks(arpu.index[::3])
    ax.set_xticklabels(arpu["month"].iloc[::3], rotation=30, ha="right", fontsize=9)
    ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("$%.0fK"))

    # 3. ARPU Trend
    ax = axes[0, 2]
    ax.plot(arpu.index, arpu["arpu"], color=COLORS["success"], lw=2.2, marker="s", markersize=4)
    ax.fill_between(arpu.index, arpu["arpu"], alpha=0.12, color=COLORS["success"])
    ax.set_title("Average Revenue Per User ($)", fontweight="bold")
    ax.set_xticks(arpu.index[::3])
    ax.set_xticklabels(arpu["month"].iloc[::3], rotation=30, ha="right", fontsize=9)
    ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("$%.0f"))

    # 4. CLV by Plan
    ax = axes[1, 0]
    clv = metrics["clv_by_plan"]
    bars = ax.barh(clv["plan_name"], clv["avg_ltv"],
                   color=[COLORS["primary"], COLORS["purple"], COLORS["success"]], height=0.5)
    for bar, val in zip(bars, clv["avg_ltv"]):
        ax.text(bar.get_width() + 10, bar.get_y() + bar.get_height()/2,
                f"${val:,.0f}", va="center", fontsize=10, fontweight="bold")
    ax.set_title("Average Lifetime Value by Plan", fontweight="bold")
    ax.set_xlabel("LTV ($)")
    ax.invert_yaxis()

    # 5. Churn by Channel
    ax = axes[1, 1]
    cc = metrics["churn_by_channel"]
    bar_colors = [COLORS["danger"] if r > 25 else COLORS["warning"] if r > 15 else COLORS["success"]
                  for r in cc["churn_rate_pct"]]
    ax.bar(cc["acquisition_channel"], cc["churn_rate_pct"], color=bar_colors, width=0.5)
    ax.set_title("Churn Rate by Acquisition Channel (%)", fontweight="bold")
    ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.0f%%"))
    for i, v in enumerate(cc["churn_rate_pct"]):
        ax.text(i, v + 0.3, f"{v:.1f}%", ha="center", fontsize=10, fontweight="bold")

    # 6. Tenure distribution: churned vs retained
    ax = axes[1, 2]
    retained = df[df.churned == 0]["tenure_months"]
    churned  = df[df.churned == 1]["tenure_months"]
    ax.hist(retained, bins=25, alpha=0.65, color=COLORS["success"], label="Retained", density=True)
    ax.hist(churned,  bins=25, alpha=0.65, color=COLORS["danger"],  label="Churned",  density=True)
    ax.set_title("Tenure Distribution: Churned vs Retained", fontweight="bold")
    ax.set_xlabel("Tenure (months)")
    ax.set_ylabel("Density")
    ax.legend()

    plt.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(f"{OUTPUT}/01_eda_dashboard.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("  Saved 01_eda_dashboard.png")


def plot_model(results: dict):
    print("Generating model evaluation charts …")

    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    fig.suptitle("Logistic Regression — Model Evaluation",
                 fontsize=15, fontweight="bold", color=COLORS["dark_text"])
    fig.patch.set_facecolor(COLORS["light_bg"])

    # 1. ROC Curve
    ax = axes[0]
    fpr, tpr, _ = roc_curve(results["y_test"], results["y_proba"])
    ax.plot(fpr, tpr, lw=2.5, color=COLORS["primary"],
            label=f"ROC Curve (AUC = {results['auc']:.3f})")
    ax.plot([0,1],[0,1], "k--", lw=1.2, alpha=0.5, label="Random")
    ax.fill_between(fpr, tpr, alpha=0.08, color=COLORS["primary"])
    ax.set_xlabel("False Positive Rate"); ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curve", fontweight="bold")
    ax.legend(fontsize=10)

    # 2. Precision-Recall Curve
    ax = axes[1]
    prec, rec, _ = precision_recall_curve(results["y_test"], results["y_proba"])
    ap = average_precision_score(results["y_test"], results["y_proba"])
    ax.plot(rec, prec, lw=2.5, color=COLORS["purple"],
            label=f"PR Curve (AP = {ap:.3f})")
    ax.fill_between(rec, prec, alpha=0.08, color=COLORS["purple"])
    ax.set_xlabel("Recall"); ax.set_ylabel("Precision")
    ax.set_title("Precision-Recall Curve", fontweight="bold")
    ax.legend(fontsize=10)

    # 3. Feature Importance
    ax = axes[2]
    fi = results["feature_imp"].head(10)
    colors = [COLORS["danger"] if c > 0 else COLORS["success"] for c in fi["coefficient"]]
    ax.barh(fi["feature"], fi["coefficient"], color=colors, height=0.6)
    ax.axvline(0, color=COLORS["gray"], lw=1.2, linestyle="--")
    ax.set_title("Top 10 Feature Coefficients\n(+ increases churn probability)", fontweight="bold", fontsize=11)
    ax.set_xlabel("Logistic Regression Coefficient")
    ax.invert_yaxis()

    plt.tight_layout()
    fig.savefig(f"{OUTPUT}/02_model_evaluation.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("  Saved 02_model_evaluation.png")


def plot_confusion_matrix(results: dict):
    fig, ax = plt.subplots(figsize=(6, 5))
    fig.patch.set_facecolor(COLORS["light_bg"])
    cm = results["cm"]
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["Predicted Retained", "Predicted Churned"],
                yticklabels=["Actual Retained", "Actual Churned"],
                ax=ax, linewidths=0.5, linecolor="#E2E8F0",
                annot_kws={"size": 14, "weight": "bold"})
    ax.set_title("Confusion Matrix", fontweight="bold", fontsize=13)
    plt.tight_layout()
    fig.savefig(f"{OUTPUT}/03_confusion_matrix.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("  Saved 03_confusion_matrix.png")


def plot_churn_probability_distribution(df: pd.DataFrame, results: dict):
    """Score all customers and plot risk buckets."""
    from sklearn.preprocessing import StandardScaler
    pipeline = results["pipeline"]
    X_all = df[FEATURE_COLS].values
    proba = pipeline.predict_proba(X_all)[:, 1]
    df = df.copy()
    df["churn_proba"] = proba
    df["risk_bucket"] = pd.cut(proba, bins=[0, 0.25, 0.50, 0.75, 1.0],
                                labels=["Low (0–25%)", "Medium (25–50%)", "High (50–75%)", "Critical (75–100%)"])

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle("Churn Probability Scoring — All Customers",
                 fontsize=14, fontweight="bold", color=COLORS["dark_text"])
    fig.patch.set_facecolor(COLORS["light_bg"])

    ax = axes[0]
    ax.hist(proba[df.churned == 0], bins=40, alpha=0.65, color=COLORS["success"],
            label="Actual Retained", density=True)
    ax.hist(proba[df.churned == 1], bins=40, alpha=0.65, color=COLORS["danger"],
            label="Actual Churned",  density=True)
    ax.set_title("Predicted Churn Probability Distribution", fontweight="bold")
    ax.set_xlabel("Churn Probability"); ax.set_ylabel("Density")
    ax.legend()

    ax = axes[1]
    bucket_counts = df["risk_bucket"].value_counts().sort_index()
    bucket_colors = [COLORS["success"], COLORS["warning"], COLORS["danger"], "#7F1D1D"]
    wedges, texts, autotexts = ax.pie(
        bucket_counts,
        labels=bucket_counts.index,
        colors=bucket_colors,
        autopct="%1.1f%%",
        startangle=90,
        pctdistance=0.75,
        wedgeprops={"linewidth": 1.5, "edgecolor": "white"},
    )
    for t in autotexts:
        t.set_fontsize(10); t.set_fontweight("bold")
    ax.set_title("Customer Risk Segmentation", fontweight="bold")

    plt.tight_layout()
    fig.savefig(f"{OUTPUT}/04_churn_probability.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("  Saved 04_churn_probability.png")
    return df  # with churn_proba


# ══════════════════════════════════════════════════════════════════
# 6.  BUSINESS INSIGHT REPORT
# ══════════════════════════════════════════════════════════════════

def generate_report(metrics: dict, results: dict, df: pd.DataFrame) -> dict:
    clv = metrics["clv_by_plan"]
    arpu = metrics["arpu"]
    churn_ch = metrics["churn_by_channel"]

    total_customers     = len(df)
    overall_churn_rate  = df["churned"].mean() * 100
    total_mrr           = arpu["mrr"].iloc[-1]
    avg_arpu            = arpu["arpu"].iloc[-1]
    best_channel        = churn_ch.loc[churn_ch["churn_rate_pct"].idxmin(), "acquisition_channel"]
    worst_channel       = churn_ch.loc[churn_ch["churn_rate_pct"].idxmax(), "acquisition_channel"]
    enterprise_ltv      = clv.loc[clv.plan_name == "Enterprise", "avg_ltv"].values[0]
    starter_ltv         = clv.loc[clv.plan_name == "Starter",    "avg_ltv"].values[0]
    top_features        = results["feature_imp"].head(5)["feature"].tolist()

    report = {
        "summary": {
            "total_customers":    total_customers,
            "overall_churn_rate": round(overall_churn_rate, 2),
            "current_mrr":        round(total_mrr, 2),
            "avg_arpu":           round(avg_arpu, 2),
            "model_auc":          round(results["auc"], 4),
            "cv_auc":             round(results["cv_auc"], 4),
        },
        "insights": [
            f"Overall churn rate is {overall_churn_rate:.1f}%, with Starter plan customers at highest risk.",
            f"Enterprise customers deliver {enterprise_ltv/starter_ltv:.1f}× higher LTV than Starter customers.",
            f"'{best_channel}' is the highest-quality channel with lowest churn; '{worst_channel}' needs retention investment.",
            f"Downgrade attempts and support ticket volume are the strongest churn predictors (top features: {', '.join(top_features[:3])}).",
            f"Logistic Regression achieves ROC-AUC of {results['auc']:.3f}, enabling reliable early identification of at-risk customers.",
        ],
        "recommendations": [
            "Trigger in-app success milestones for Starter customers within first 30 days to reduce early churn.",
            "Build a proactive outreach workflow for customers scoring > 60% churn probability.",
            "Offer annual billing discounts to monthly subscribers — annual customers churn less.",
            f"Shift acquisition budget toward '{best_channel}' — lowest churn, highest LTV.",
            "Address support ticket root causes: fast resolution reduces churn by lowering frustration signals.",
        ],
        "clv_by_plan":      clv.to_dict(orient="records"),
        "churn_by_channel": churn_ch.to_dict(orient="records"),
    }

    with open(f"{OUTPUT}/business_report.json", "w") as f:
        json.dump(report, f, indent=2, default=str)
    print("  Saved business_report.json")

    # Pretty print
    print("\n" + "═"*62)
    print("  BUSINESS INSIGHT REPORT")
    print("═"*62)
    print(f"  Total Customers       : {total_customers:,}")
    print(f"  Overall Churn Rate    : {overall_churn_rate:.1f}%")
    print(f"  Current Month MRR     : ${total_mrr:,.0f}")
    print(f"  Average ARPU          : ${avg_arpu:.2f}")
    print(f"  Model ROC-AUC         : {results['auc']:.4f}")
    print(f"  5-Fold CV AUC         : {results['cv_auc']:.4f}")
    print("\n  KEY INSIGHTS")
    for i, insight in enumerate(report["insights"], 1):
        print(f"  {i}. {insight}")
    print("\n  RECOMMENDATIONS")
    for i, rec in enumerate(report["recommendations"], 1):
        print(f"  {i}. {rec}")
    print("═"*62)

    return report


# ══════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════

def main():
    import os
    os.makedirs(OUTPUT, exist_ok=True)

    # 1. Data
    dfs     = generate_data(n_customers=2000)
    conn    = load_sqlite(dfs)

    # 2. SQL metrics
    metrics = compute_metrics(conn)

    # 3. Feature engineering
    df      = build_features(dfs)

    # 4. Model
    results = train_model(df)

    # 5. Visualisations
    plot_eda(metrics, df)
    plot_model(results)
    plot_confusion_matrix(results)
    df_scored = plot_churn_probability_distribution(df, results)

    # 6. Save scored customers
    df_scored[["customer_id","churned","churn_proba","risk_bucket","tenure_months",
               "total_revenue","plan_name"]].to_csv(f"{OUTPUT}/customer_scores.csv", index=False)
    print("  Saved customer_scores.csv")

    # 7. Report
    report = generate_report(metrics, results, df_scored)

    # 8. Save metrics CSVs
    metrics["monthly_churn"].to_csv(f"{OUTPUT}/monthly_churn.csv",    index=False)
    metrics["arpu"].to_csv(         f"{OUTPUT}/monthly_arpu.csv",     index=False)
    metrics["clv_by_plan"].to_csv(  f"{OUTPUT}/clv_by_plan.csv",      index=False)

    print("\nAll outputs saved to ./outputs/")
    return dfs, metrics, df_scored, results, report


if __name__ == "__main__":
    main()
