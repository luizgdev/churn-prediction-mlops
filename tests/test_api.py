from fastapi.testclient import TestClient
import sys
from pathlib import Path

# Fix Path: Add project root to sys.path to allow imports from 'api' and 'src'
# structure:
# root/
#   tests/test_api.py
#   api/main.py
project_root = Path(__file__).resolve().parents[1]
sys.path.append(str(project_root))

# Import the FastAPI app instance from the api module
from api.main import app

# Initialize the TestClient
client = TestClient(app)

def test_health_check():
    """
    Verifies if the API is up and running.
    Expected: Status 200 and 'status': 'ok'.
    """
    response = client.get("/")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"

def test_predict_churn_high_risk():
    """
    Integration Test: Verifies if a known High-Risk profile returns a 'Yes' prediction.
    This ensures the model, pipeline, and API logic are connected correctly.
    """
    # Payload representing a high-risk customer (Month-to-month, Fiber, Check, New customer)
    payload = {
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
    
    # Send POST request
    response = client.post("/predict", json=payload)
    
    # Assertions
    assert response.status_code == 200
    data = response.json()
    
    # Check response structure
    assert "churn_prediction" in data
    assert "churn_probability" in data
    
    # Check logic (High risk should result in Churn=Yes)
    assert data["churn_prediction"] == "Yes"
    assert data["risk_level"] in ["Medium", "High"]
