import os
import time
import joblib
import numpy as np
import pandas as pd
import shap
from flask import Flask, jsonify, render_template, request

app = Flask(__name__)

ARTIFACT_PATH = os.path.join("artifacts", "churn_pipeline.joblib")
if not os.path.exists(ARTIFACT_PATH):
    raise FileNotFoundError(
        f"Model artifact not found at '{ARTIFACT_PATH}'. Run 'python train_model.py' first."
    )

artifact = joblib.load(ARTIFACT_PATH)
model = artifact["model"]
preprocessor = artifact["preprocessor"]
NUMERIC_FEATURES = artifact["numeric_features"]
CATEGORICAL_FEATURES = artifact["categorical_features"]
FEATURE_NAMES = artifact["feature_names"]
MODEL_METRICS = artifact["metrics"]

# Initialize SHAP TreeExplainer once at startup for millisecond inference
explainer = shap.TreeExplainer(model)


def format_feature_label(raw_name: str, encoded_val: float, customer: dict) -> tuple[str, str]:
    """Converts encoded pipeline feature names into readable labels with customer values."""
    if raw_name.startswith("num__"):
        col = raw_name[len("num__") :]
        labels = {
            "tenure_months": f"Tenure ({customer['tenure_months']} mos)",
            "monthly_charges": f"Monthly Charges (${customer['monthly_charges']:.2f})",
            "total_charges": f"Total Charges (${customer['total_charges']:.2f})",
            "support_tickets_last_3m": f"Support Tickets ({customer['support_tickets_last_3m']} in 3m)",
            "avg_weekly_usage_hours": f"Weekly Usage ({customer['avg_weekly_usage_hours']} hrs)",
            "payment_delay_days": f"Payment Delay ({customer['payment_delay_days']} days)",
        }
        return labels.get(col, col), col

    if raw_name.startswith("cat__"):
        rest = raw_name[len("cat__") :]
        pretty_col = {
            "contract_type": "Contract",
            "internet_service": "Internet",
            "tech_support": "Tech Support",
            "payment_method": "Payment",
        }
        for col in CATEGORICAL_FEATURES:
            prefix = f"{col}_"
            if rest.startswith(prefix):
                category_val = rest[len(prefix) :]
                title = pretty_col.get(col, col)
                if encoded_val >= 0.5:
                    return f"{title}: {category_val}", col
                return f"{title}: Not {category_val}", col

    return raw_name, raw_name


def generate_retention_actions(risk_tier: str, customer: dict, top_risk_cols: set[str]) -> list[str]:
    """Builds targeted retention recommendations driven by top SHAP risk drivers."""
    if risk_tier == "Low Risk":
        return [
            "Maintain standard engagement cadence; enroll customer in loyalty rewards program.",
            "Offer optional referral bonus or annual plan perk to reinforce long-term retention.",
        ]

    actions = []
    if "contract_type" in top_risk_cols or customer["contract_type"] == "Month-to-month":
        actions.append(
            "Offer a 15% loyalty discount for upgrading from Month-to-month to a 1-Year contract."
        )
    if "support_tickets_last_3m" in top_risk_cols or customer["support_tickets_last_3m"] >= 3:
        actions.append(
            "Escalate open issues to a Senior Technical Account Manager within 24 hours."
        )
    if "tech_support" in top_risk_cols and customer["tech_support"] == "No":
        actions.append(
            "Provide 3 months of complimentary Priority Tech Support onboarding."
        )
    if "payment_delay_days" in top_risk_cols or "payment_method" in top_risk_cols:
        actions.append(
            "Send flexible billing reminder and $10 statement credit for enabling AutoPay."
        )
    if "avg_weekly_usage_hours" in top_risk_cols or customer["avg_weekly_usage_hours"] < 8.0:
        actions.append(
            "Trigger personalized product walkthrough to boost weekly feature adoption."
        )
    if "monthly_charges" in top_risk_cols and customer["monthly_charges"] > 80.0:
        actions.append(
            "Review plan tier usage and propose a right-sized bundle to reduce monthly bill shock."
        )

    if not actions:
        actions.append("Schedule proactive Customer Success check-in call with targeted retention offer.")

    return actions[:4]


@app.route("/", methods=["GET"])
def index():
    return render_template("index.html", metrics=MODEL_METRICS)


@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json(force=True)
        customer = {
            "tenure_months": int(data["tenure_months"]),
            "monthly_charges": float(data["monthly_charges"]),
            "total_charges": float(data["total_charges"]),
            "support_tickets_last_3m": int(data["support_tickets_last_3m"]),
            "avg_weekly_usage_hours": float(data["avg_weekly_usage_hours"]),
            "payment_delay_days": int(data["payment_delay_days"]),
            "contract_type": str(data["contract_type"]),
            "internet_service": str(data["internet_service"]),
            "tech_support": str(data["tech_support"]),
            "payment_method": str(data["payment_method"]),
        }

        start_time = time.perf_counter()

        input_df = pd.DataFrame([customer])[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
        X_processed = preprocessor.transform(input_df)

        churn_prob = float(model.predict_proba(X_processed)[0][1])

        raw_shap = explainer.shap_values(X_processed)
        shap_arr = np.asarray(raw_shap)
        if shap_arr.ndim == 3:
            shap_values = shap_arr[0, :, 1]
        elif shap_arr.ndim == 2:
            shap_values = shap_arr[0]
        else:
            shap_values = shap_arr.flatten()

        inference_ms = round((time.perf_counter() - start_time) * 1000, 2)

        if churn_prob >= 0.65:
            risk_tier = "High Risk"
        elif churn_prob >= 0.35:
            risk_tier = "Medium Risk"
        else:
            risk_tier = "Low Risk"

        # Pair each encoded feature with its SHAP attribution and sort by absolute impact
        drivers = []
        for raw_name, enc_val, s_val in zip(FEATURE_NAMES, X_processed[0], shap_values):
            readable_label, base_col = format_feature_label(raw_name, float(enc_val), customer)
            drivers.append(
                {
                    "label": readable_label,
                    "base_col": base_col,
                    "shap_value": round(float(s_val), 4),
                    "abs_impact": abs(float(s_val)),
                }
            )

        drivers.sort(key=lambda d: d["abs_impact"], reverse=True)
        top_drivers = drivers[:6]

        top_risk_cols = {
            d["base_col"] for d in top_drivers if d["shap_value"] > 0.05
        }
        recommendations = generate_retention_actions(risk_tier, customer, top_risk_cols)

        return jsonify(
            {
                "churn_probability_pct": round(churn_prob * 100, 1),
                "risk_tier": risk_tier,
                "inference_ms": inference_ms,
                "shap_drivers": top_drivers,
                "recommendations": recommendations,
            }
        )

    except Exception as exc:
        return jsonify({"error": str(exc)}), 400


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)