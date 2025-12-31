import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from typing import Optional

class DataCleaner(BaseEstimator, TransformerMixin):
    """
    Class responsible for the initial data cleaning pipeline.
    Compatible with Scikit-Learn Pipelines.
    """
    def fit(self, X: pd.DataFrame, y: Optional[pd.Series] = None):
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """
        Applies data cleaning and standardization.
        """
        df = X.copy()

        # 1. Standardize Column Names (Title Case)
        # gender -> Gender, tenure -> Tenure
        df = df.rename(columns={'gender': 'Gender', 'tenure': 'Tenure'})   
        
        # 2. Drop useless columns
        if 'customerID' in df.columns:
            df = df.drop('customerID', axis=1)

        # 3. Convert TotalCharges to numeric
        if 'TotalCharges' in df.columns:
            df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
            
            # Business Rule: If Tenure is 0 (or null), TotalCharges is 0
            df['TotalCharges'] = df['TotalCharges'].fillna(0)

        # 4. Text Normalization for Categorical Columns
        # Applies Title Case to the content (e.g., "bank transfer" -> "Bank Transfer")
        cat_cols = df.select_dtypes(include='object').columns
        for col in cat_cols:
            df[col] = df[col].astype(str).str.strip().str.title()

        return df

def load_and_clean_data(input_path: str) -> pd.DataFrame:
    """
    Helper function to load raw data and apply the DataCleaner.
    """
    df = pd.read_csv(input_path)
    cleaner = DataCleaner()
    return cleaner.transform(df)

if __name__ == "__main__":
    from pathlib import Path
    
    project_dir = Path(__file__).resolve().parents[2]
    input_file = project_dir / "data" / "raw" / "telco_customer_churn.csv"
    
    if input_file.exists():
        print("Loading and cleaning data...")
        df_clean = load_and_clean_data(input_file)
        
        print("Data cleaning successful!")
        print(f"Final Shape: {df_clean.shape}")
        print(f"Columns: {df_clean.columns.tolist()}")
        print(f"TotalCharges NaNs: {df_clean['TotalCharges'].isna().sum()}")
    else:
        print("File not found.")
