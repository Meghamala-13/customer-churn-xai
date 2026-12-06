# Customer Churn Prediction Engine with Explainable AI (XAI)

An end-to-end **Machine Learning & Explainable AI (XAI)** web application built with **Python, XGBoost, SHAP, Scikit-Learn, and Flask**. Beyond predicting whether a telecom/SaaS customer is likely to churn, the system computes real-time **SHAP (SHapley Additive exPlanations)** feature attributions to explain *why* each customer is at risk and recommends targeted retention actions.

## Key Engineering Highlights
- **Leakage-Free Preprocessing Pipeline:** Uses `ColumnTransformer` (`StandardScaler` for numerical features and `OneHotEncoder` for categorical variables) fitted strictly on stratified training splits.
- **Class Imbalance Handling:** Trains an `XGBClassifier` configured with `scale_pos_weight` to improve recall on minority churn cases (~26% positive class across 5,000 customer records, achieving ~0.88 ROC-AUC on held-out test data).
- **Real-Time SHAP Explainability:** Initializes `shap.TreeExplainer` at server startup to compute per-customer log-odds feature impacts in milliseconds, separating positive risk drivers (`+SHAP`) from protective retention factors (`-SHAP`).
- **Actionable Retention Playbook:** Maps top positive SHAP drivers (such as month-to-month contracts, high support ticket volume, or payment delays) to concrete business interventions via a REST API and interactive dashboard.

## Tech Stack
- **Machine Learning & XAI:** XGBoost, SHAP (`TreeExplainer`), Scikit-Learn, Pandas, NumPy, Joblib
- **Backend API:** Python, Flask
- **Frontend UI:** HTML5, CSS3, Vanilla JavaScript

## Project Structure
```text
customer-churn-xai/
├── artifacts/
│   └── churn_pipeline.joblib    # Serialized XGBoost model, preprocessor & metrics
├── data/
│   └── customer_churn.csv       # 5,000-customer telecom/SaaS dataset
├── templates/
│   └── index.html               # Interactive XAI dashboard
├── app.py                       # Flask REST API & SHAP inference server
├── train_model.py               # Data generator, training & evaluation pipeline
└── requirements.txt             # Project dependencies