import pandas as pd
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin

class FeatureEngineer(BaseEstimator, TransformerMixin):
    """
    Custom Transformer to generate new features based on EDA insights.
    Compatible with Scikit-Learn Pipelines.
    """
    def fit(self, X, y=None):
        return self

    def transform(self, X):
        # Create a copy to avoid SettingWithCopyWarning
        df = X.copy()
        
        # 1. Feature: New Customer (High Risk Zone)
        # EDA showed that churn is massive in the first 6 months.
        df['Is_New_Customer'] = (df['Tenure'] <= 6).astype(int)
        
        # 2. Feature: Service Intensity (Stickiness)
        # Does the user have many services? (Security, Backup, TV, etc.)
        # We assume that more services = harder to leave (ecosystem lock-in).
        services = ['OnlineSecurity', 'OnlineBackup', 'DeviceProtection', 
                    'TechSupport', 'StreamingTV', 'StreamingMovies']
        
        # Convert "Yes" to 1, others to 0, and sum them up
        df['Service_Count'] = df[services].apply(lambda x: x.map(lambda v: 1 if v == 'Yes' else 0)).sum(axis=1)
        
        # 3. Feature: Average Monthly Spend relative to Tenure
        # Helps identify if a customer is paying too much too soon.
        # Avoid division by zero by replacing 0 tenure with 1 temporarily
        df['Avg_Spend_Per_Month'] = df['TotalCharges'] / df['Tenure'].replace(0, 1)
        
        # 4. Feature: High Risk Profile (The "Combo of Death")
        # Insight from EDA: Month-to-Month + Fiber Optic + Electronic Check
        df['High_Risk_Profile'] = (
            (df['Contract'] == 'Month-to-month') & 
            (df['InternetService'] == 'Fiber optic') & 
            (df['PaymentMethod'] == 'Electronic check')
        ).astype(int)

        # 5. Feature: Auto Payment Flag
        # Manual payments (Check) had higher churn.
        auto_methods = ['Bank transfer (automatic)', 'Credit card (automatic)']
        df['Is_Auto_Payment'] = df['PaymentMethod'].isin(auto_methods).astype(int)

        return df
