import sys
import pandas as pd
import joblib
from pathlib import Path
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

# --- PATH ADJUSTMENT ---
# Resolve project root to import custom modules from src/
project_root = Path(__file__).resolve().parents[1]
sys.path.append(str(project_root))

from src.features.build_features import FeatureEngineer

# 1. Load Model
app = FastAPI(title="Telco Churn Prediction API", version="1.0")
MODEL_PATH = project_root / "models" / "voting_classifier_v2_engineered.joblib"
OPTIMAL_THRESHOLD = 0.2818

try:
    model_pipeline = joblib.load(MODEL_PATH)
except FileNotFoundError:
    raise RuntimeError(f"Model not found at {MODEL_PATH}")

# 2. Input Schema
class CustomerData(BaseModel):
    gender: str
    tenure: int
    SeniorCitizen: int
    Partner: str
    Dependents: str
    PhoneService: str
    MultipleLines: str
    InternetService: str
    OnlineSecurity: str
    OnlineBackup: str
    DeviceProtection: str
    TechSupport: str
    StreamingTV: str
    StreamingMovies: str
    Contract: str
    PaperlessBilling: str
    PaymentMethod: str
    MonthlyCharges: float
    TotalCharges: float

# 3. Endpoints
@app.post("/predict", summary="Predict Customer Churn")
def predict_churn(customer: CustomerData):
    # FIXED: Replaced .dict() with .model_dump() for Pydantic V2 compliance
    data = customer.model_dump()
    
    df = pd.DataFrame([data])
    
    # Rename lowercase inputs to Title Case for model consistency
    column_mapping = {'gender': 'Gender', 'tenure': 'Tenure'}
    df = df.rename(columns=column_mapping)
    
    try:
        proba = model_pipeline.predict_proba(df)[0, 1]
        prediction = 1 if proba >= OPTIMAL_THRESHOLD else 0
        
        return {
            "churn_prediction": "Yes" if prediction == 1 else "No",
            "churn_probability": round(float(proba), 4),
            "threshold_used": OPTIMAL_THRESHOLD,
            "risk_level": "High" if proba > 0.7 else "Medium" if proba > OPTIMAL_THRESHOLD else "Low"
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction Error: {str(e)}")

@app.get("/", summary="Health Check")
def health_check():
    return {"status": "ok", "location": "api/main.py"}
