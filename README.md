# RouteCast – E-Commerce Delivery Risk Prediction & Intelligence Platform

RouteCast is a machine learning-powered e-commerce delivery risk prediction platform.

It estimates whether an order is likely to arrive late before shipment, explains the factors influencing its prediction, and helps operations teams prioritize orders that may need attention.

The platform combines machine learning, explainable AI, historical delivery analysis and customer segmentation in one interactive web application.

**Dataset:** DataCo SMART Supply Chain for Big Data Analysis — Kaggle.

**Dataset Size:** 180,519 order-line records | 65,752 unique orders | **Selected Model:** XGBoost

---

## Live Demo

Access the deployed RouteCast application here:

[**https://routecast-sd5p.onrender.com/**](https://routecast-sd5p.onrender.com/)

---

## 1. Project Overview

Late deliveries affect customer satisfaction and e-commerce operations.

Operations teams handling hundreds of orders may not have enough time to investigate every shipment individually.

RouteCast uses historical order information to identify orders that may be at risk of late delivery before shipment.

### Key Features

- **Delivery Analytics:** Interactive dashboard showing historical delivery patterns and key statistics.
- **Risk Prediction:** Estimates the probability of late delivery for an individual order.
- **Batch Risk Analysis:** Upload CSV files and generate predictions for multiple orders.
- **SHAP Explainability:** Explains which features influenced individual and overall model predictions.
- **Model Performance:** Compares Logistic Regression, XGBoost and a shipping-mode baseline.
- **Threshold Analysis:** Examines how the decision threshold affects prediction outcomes.
- **Data Explorer:** Explores delivery patterns, data quality, correlations and customer segments.
- **Customer Segmentation:** Uses K-Means clustering to group customers based on order-related behaviour.
- **MLflow Tracking:** Records model training experiments.
- **Project Guide:** Provides an introduction to the project, dataset, workflow and application pages.

### Technology Stack

| Category | Technologies |
|---|---|
| Language | Python |
| Data Processing | Pandas, NumPy |
| Machine Learning | Scikit-learn, XGBoost |
| Explainable AI | SHAP |
| Experiment Tracking | MLflow |
| Visualization | Plotly |
| Application | Streamlit |
| Data Storage | CSV, JSON |
| Model Persistence | Joblib |
| Testing | Pytest, Hypothesis, Streamlit AppTest |
| Deployment | Docker, Docker Compose |

---

## 2. Machine Learning & Results

### Dataset and Preprocessing

The project uses the DataCo SMART Supply Chain dataset.

The original dataset contains multiple order-line records, and multiple line items may belong to the same order.

| Dataset Information | Value |
|---|---:|
| Full Dataset Order-Line Records | 180,519 |
| Full Dataset Unique Orders | 65,752 |
| Committed Sample Order-Line Records | 1,000 |
| Sample Unique Orders | 994 |
| Pre-Shipment Input Features | 12 |

Order-line records are grouped into order-level records before model evaluation.

Preprocessing includes missing-value handling, numerical scaling, categorical encoding and leakage prevention.

Post-shipment information that would reveal the delivery outcome is excluded from model inputs.

### Model Training

Three approaches are compared:

- Logistic Regression
- XGBoost
- Shipping-mode historical baseline

The project uses chronological training, validation and testing splits to evaluate performance on future orders.

Threshold selection is performed using validation data only, keeping the held-out temporal test data separate.

### Model Performance

**Full-dataset precomputed temporal test results** (`data/metrics/full_run_metrics.json`, 52,601 train / 13,151 test orders):

| Model | F1-Score | Precision | Recall | ROC-AUC |
|---|---:|---:|---:|---:|
| Logistic Regression | 0.6531 | 0.8515 | 0.5297 | 0.7241 |
| XGBoost | 0.6648 | 0.7743 | 0.5825 | 0.7233 |

These are precomputed full-dataset results. The committed sample dataset (1,000 order-line records / 994 unique orders) has separate locally reproduced evaluation results in `artifacts/evaluation_summary.json` and is kept distinct from full-dataset metrics.

### Advanced Analysis

**SHAP Explainability:** Shows how individual features influence model predictions, including global feature importance and individual order explanations.

**Threshold Analysis:** Examines how different probability thresholds affect the number of orders flagged for review, precision and recall.

**Shipping-Mode Baseline:** Compares the ML models against historical late-delivery rates for each shipping mode.

**K-Means Segmentation:** Groups customers based on selected order-related features. This is a separate analysis from delivery-risk classification.

**MLflow Tracking:** Records model experiments and evaluation information.

**Temporal Validation:** Uses chronological data splitting to reduce the risk of future information leaking into model training.

---

## 3. Application Screenshots

### Project Guide

![RouteCast Project Guide](docs/screenshots/01_project_guide.png)

### Overview Dashboard

![RouteCast Overview Dashboard](docs/screenshots/02_overview_dashboard.png)

### Risk Predictor

![RouteCast Risk Predictor](docs/screenshots/03_risk_predictor.png)

### Model Performance and Threshold Analysis

![RouteCast Model Performance](docs/screenshots/04_model_performance.png)

---

## 4. Installation and Execution

### Prerequisites

- Python 3.12 or higher (`pyproject.toml` specifies `>=3.12`).
- Git.
- Docker Desktop (optional).
- Windows PowerShell or a compatible terminal.

### Clone the Repository

```powershell
git clone <YOUR_GITHUB_REPOSITORY_URL>
cd RouteCast
```

### Create a Virtual Environment

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

### Install Dependencies

```powershell
pip install -r requirements.txt
```

### Run the Application

```powershell
streamlit run app/streamlit_app.py
```

Open:

[**http://localhost:8501**](http://localhost:8501)

### Run with Docker

```powershell
docker compose up --build
```

Open:

[**http://localhost:8502**](http://localhost:8502)

### Run Tests

```powershell
pytest tests/ --tb=short -q
mypy domain/ adapters/ application/ --strict
```

The latest verified results:

- **273 passing tests**
- **Mypy: No issues found in 25 source files**

---

## Limitations

- The project uses historical supply-chain data, not live shipment information.
- The application does not track delivery vehicles or GPS locations.
- It does not provide exact delivery dates or real-time ETAs.
- It does not integrate with live courier APIs.
- Predictions are estimates, not guaranteed delivery outcomes.
- Full-dataset metrics are precomputed; the locally committed sample dataset is used for reproducible sample predictions and evaluation.
- Customer segmentation is a separate analytical component and does not directly predict late delivery.

---

**RouteCast – Turning Historical E-Commerce Data into Delivery Risk Insights.**
