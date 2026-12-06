import os
import joblib
import numpy as np
import pandas as pd
import shap
from sklearn.compose import ColumnTransformer
from sklearn.metrics import (
    classification_report,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

NUMERIC_FEATURES = [
    "tenure_months",
    "monthly_charges",
    "total_charges",
    "support_tickets_last_3m",
    "avg_weekly_usage_hours",
    "payment_delay_days",
]

CATEGORICAL_FEATURES = [
    "contract_type",
    "internet_service",
    "tech_support",
    "payment_method",
]


def generate_synthetic_churn_data(n_samples: int = 5000, seed: int = 42) -> pd.DataFrame:
    """Generates a realistic 5,000-customer telecom/SaaS churn dataset."""
    rng = np.random.default_rng(seed)

    tenure_months = rng.integers(1, 73, size=n_samples)
    contract_type = rng.choice(
        ["Month-to-month", "One year", "Two year"],
        size=n_samples,
        p=[0.55, 0.25, 0.20],
    )
    internet_service = rng.choice(
        ["Fiber optic", "DSL", "No"],
        size=n_samples,
        p=[0.48, 0.36, 0.16],
    )
    tech_support = rng.choice(
        ["No", "Yes"],
        size=n_samples,
        p=[0.62, 0.38],
    )
    payment_method = rng.choice(
        ["Electronic check", "Bank transfer", "Credit card", "UPI AutoPay"],
        size=n_samples,
        p=[0.35, 0.22, 0.23, 0.20],
    )

    base_charge = np.where(
        internet_service == "Fiber optic",
        rng.normal(86.0, 12.0, n_samples),
        np.where(
            internet_service == "DSL",
            rng.normal(56.0, 10.0, n_samples),
            rng.normal(24.0, 5.0, n_samples),
        ),
    )
    monthly_charges = np.round(np.clip(base_charge, 18.0, 125.0), 2)
    total_charges = np.round(
        monthly_charges * tenure_months + rng.normal(0, 25.0, n_samples), 2
    )
    total_charges = np.maximum(monthly_charges, total_charges)

    support_tickets_last_3m = rng.poisson(lam=1.6, size=n_samples)
    avg_weekly_usage_hours = np.round(
        np.clip(rng.normal(14.5, 6.0, n_samples), 0.5, 40.0), 1
    )
    payment_delay_days = np.clip(rng.poisson(lam=2.4, size=n_samples), 0, 30)

    # Domain-driven log-odds for realistic churn behavior (~26% positive class)
    logits = (
        -1.35
        - 0.032 * tenure_months
        + 0.016 * (monthly_charges - 55.0)
        + 0.44 * support_tickets_last_3m
        - 0.065 * avg_weekly_usage_hours
        + 0.11 * payment_delay_days
        + np.where(contract_type == "Month-to-month", 1.15, 0.0)
        + np.where(contract_type == "Two year", -1.10, 0.0)
        + np.where(internet_service == "Fiber optic", 0.42, 0.0)
        + np.where(tech_support == "No", 0.52, -0.35)
        + np.where(payment_method == "Electronic check", 0.45, 0.0)
        + rng.normal(0, 0.35, n_samples)
    )

    churn_prob = 1.0 / (1.0 + np.exp(-logits))
    churn = (rng.uniform(0, 1, size=n_samples) < churn_prob).astype(int)

    df = pd.DataFrame(
        {
            "customer_id": [f"CUST-{10000 + i}" for i in range(n_samples)],
            "tenure_months": tenure_months,
            "monthly_charges": monthly_charges,
            "total_charges": total_charges,
            "support_tickets_last_3m": support_tickets_last_3m,
            "avg_weekly_usage_hours": avg_weekly_usage_hours,
            "payment_delay_days": payment_delay_days,
            "contract_type": contract_type,
            "internet_service": internet_service,
            "tech_support": tech_support,
            "payment_method": payment_method,
            "churn": churn,
        }
    )
    return df


def train_and_evaluate():
    os.makedirs("data", exist_ok=True)
    os.makedirs("artifacts", exist_ok=True)

    print("1. Generating 5,000-customer dataset...")
    df = generate_synthetic_churn_data(n_samples=5000, seed=42)
    csv_path = os.path.join("data", "customer_churn.csv")
    df.to_csv(csv_path, index=False)
    churn_rate = round(float(df["churn"].mean() * 100), 2)
    print(f"   Saved {len(df)} records to '{csv_path}' (Churn rate: {churn_rate}%)")

    X = df[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    y = df["churn"]

    # Stratified split BEFORE fitting scalers/encoders to prevent data leakage
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=42
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_FEATURES),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                CATEGORICAL_FEATURES,
            ),
        ]
    )

    X_train_processed = preprocessor.fit_transform(X_train)
    X_test_processed = preprocessor.transform(X_test)
    feature_names = list(preprocessor.get_feature_names_out())

    # Handle class imbalance via scale_pos_weight
    neg_count = int((y_train == 0).sum())
    pos_count = int((y_train == 1).sum())
    scale_pos_weight = round(neg_count / pos_count, 3)

    print(f"2. Training XGBoost Classifier (scale_pos_weight={scale_pos_weight})...")
    model = XGBClassifier(
        n_estimators=220,
        max_depth=4,
        learning_rate=0.06,
        subsample=0.85,
        colsample_bytree=0.85,
        scale_pos_weight=scale_pos_weight,
        eval_metric="logloss",
        random_state=42,
    )
    model.fit(X_train_processed, y_train)

    # Evaluate on held-out test set
    y_prob = model.predict_proba(X_test_processed)[:, 1]
    y_pred = (y_prob >= 0.50).astype(int)

    metrics = {
        "roc_auc": round(float(roc_auc_score(y_test, y_prob)), 4),
        "precision": round(float(precision_score(y_test, y_pred)), 4),
        "recall": round(float(recall_score(y_test, y_pred)), 4),
        "f1_score": round(float(f1_score(y_test, y_pred)), 4),
        "churn_rate_pct": churn_rate,
        "dataset_rows": len(df),
    }

    print("\n--- Test Set Evaluation Metrics ---")
    print(f"ROC-AUC   : {metrics['roc_auc']}")
    print(f"Recall    : {metrics['recall']}")
    print(f"Precision : {metrics['precision']}")
    print(f"F1-Score  : {metrics['f1_score']}\n")
    print(classification_report(y_test, y_pred, target_names=["Retained (0)", "Churned (1)"]))

    # Verify SHAP TreeExplainer compatibility
    print("3. Verifying SHAP TreeExplainer...")
    explainer = shap.TreeExplainer(model)
    sample_shap = explainer.shap_values(X_test_processed[:3])
    print(f"   SHAP output verified (shape: {np.array(sample_shap).shape})")

    artifact_payload = {
        "model": model,
        "preprocessor": preprocessor,
        "numeric_features": NUMERIC_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "feature_names": feature_names,
        "metrics": metrics,
    }
    artifact_path = os.path.join("artifacts", "churn_pipeline.joblib")
    joblib.dump(artifact_payload, artifact_path)
    print(f"4. Saved trained pipeline and metadata to '{artifact_path}'")


if __name__ == "__main__":
    train_and_evaluate()