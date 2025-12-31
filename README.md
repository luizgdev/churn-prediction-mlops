```markdown
# 📉 End-to-End Telco Churn Prediction (MLOps)

![Python](https://img.shields.io/badge/Python-3.11-blue) ![Docker](https://img.shields.io/badge/Docker-Ready-2496ED) ![FastAPI](https://img.shields.io/badge/FastAPI-Serving-009688) ![Status](https://img.shields.io/badge/Status-Completed-success)

A complete MLOps project to predict customer churn for a Telecom company. This solution goes from raw data engineering to a production-ready API containerized with Docker, featuring advanced EDA, Feature Engineering, and Model Threshold Tuning.

## 🧠 Business Problem
Customer retention is critical. This project identifies customers at high risk of canceling their service (Churn).
**Key Strategy:** We optimized the model for **Recall**, prioritizing the identification of churners even at the cost of some false positives, ensuring the business can intervene before the customer leaves.

## 🏗️ Project Architecture

```text
├── api/                  # FastAPI Application (Production Serving)
│   └── main.py
├── data/                 # Data storage (Raw & Processed)
├── models/               # Serialized Models (.joblib)
├── notebooks/            # Jupyter Notebooks for EDA and Experiments
├── reports/              # Generated Metrics, Plots & Logs
│   └── figures/
├── src/                  # Source Code
│   ├── data/             # Scripts for Ingestion & Splitting
│   ├── features/         # Feature Engineering Pipelines
│   └── models/           # Training & Evaluation Scripts
├── tests/                # Automated Integration Tests (pytest)
├── Dockerfile            # Container definition
├── pyproject.toml        # Poetry Dependencies
└── README.md

```

## 🚀 Key Features

1. **Robust EDA:** Deep dive into demographics, services, and payment patterns to identify risk profiles.
2. **Custom Feature Engineering:** Creation of business-logic features like `Is_New_Customer`, `High_Risk_Profile`, and `Service_Intensity`.
3. **Voting Ensemble Model:** A combination of **Random Forest**, **XGBoost**, and **Logistic Regression** to balance variance and bias.
4. **Threshold Tuning:** Instead of the default 0.5 threshold, we mathematically found the optimal decision threshold (**~0.28**) to maximize the F1-Score/Recall.
5. **Production API:** A robust FastAPI service with Pydantic validation and Docker support.

## 📊 Model Performance (Test Set)

The model was evaluated on a held-out test set (20% of data).

| Metric | Value | Interpretation |
| --- | --- | --- |
| **ROC AUC** | **0.84** | Excellent discrimination capability. |
| **Recall (Churn)** | **0.76** | Captures 76% of all churners (High business value). |
| **Precision** | 0.53 | Acceptable trade-off for high recall. |

*Diagnostic Plots (Learning Curves & Confusion Matrix) are available in `reports/figures/`.*

## 🛠️ Installation & Setup

This project uses **Poetry** for dependency management.

### Prerequisites

* Python 3.11+
* Docker (Optional, for containerization)

### 1. Local Setup

```bash
# Install dependencies
poetry install

# 1. Process Data
poetry run python src/data/split_data.py

# 2. Train Model
poetry run python src/models/train_model.py

# 3. Evaluate Model (Generates plots & metrics)
poetry run python src/models/evaluate_model.py

```

### 2. Running the API

```bash
poetry run uvicorn api.main:app --reload
# Access Swagger Docs at: http://localhost:8000/docs

```

## 🐳 Running with Docker (Recommended)

To run the application in a completely isolated environment:

```bash
# 1. Build the Image
docker build -t churn-api:v1 .

# 2. Run the Container
docker run -p 8000:8000 churn-api:v1

```

The API will be available at `http://localhost:8000/docs`.

## 🧪 Testing

We use `pytest` for integration testing, ensuring the API and Model Pipeline work as expected.

```bash
poetry run pytest

```

## 📡 API Usage Example

**Endpoint:** `POST /predict`

**Payload:**

```json
{
  "gender": "Female",
  "SeniorCitizen": 0,
  "Partner": "No",
  "Dependents": "No",
  "tenure": 1,
  "PhoneService": "Yes",
  "MultipleLines": "No",
  "InternetService": "Fiber optic",
  "OnlineSecurity": "No",
  "OnlineBackup": "No",
  "DeviceProtection": "No",
  "TechSupport": "No",
  "StreamingTV": "No",
  "StreamingMovies": "No",
  "Contract": "Month-to-month",
  "PaperlessBilling": "Yes",
  "PaymentMethod": "Electronic check",
  "MonthlyCharges": 70.0,
  "TotalCharges": 70.0
}

```

**Response:**

```json
{
  "churn_prediction": "Yes",
  "churn_probability": 0.3692,
  "threshold_used": 0.2818,
  "risk_level": "Medium"
}

```

---

*Built as a Portfolio Project focusing on MLOps Best Practices.*

```

```
