import sys
import pandas as pd
import numpy as np
import joblib
import logging
from pathlib import Path

# Scikit-Learn & Modeling Imports
from sklearn.model_selection import cross_validate, StratifiedKFold
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier

# --- IMPORT FIX ---
# Resolve project root to import custom modules
project_root = Path(__file__).resolve().parents[2]
sys.path.append(str(project_root))

from src.features.build_features import FeatureEngineer
# ------------------

# Logging Configuration
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(message)s")
logger = logging.getLogger()

def train():
    """
    Main training script.
    
    Pipeline Steps:
    1. Feature Engineering (Custom Transformer)
    2. Preprocessing (Scaling + OneHotEncoding)
    3. Model Training (Voting Ensemble)
    """
    
    # 1. Load Processed Data
    logger.info("Loading training data...")
    train_path = project_root / "data" / "processed" / "train.csv"
    
    if not train_path.exists():
        raise FileNotFoundError("train.csv not found. Please run src/data/split_data.py first.")
        
    df = pd.read_csv(train_path)
    
    X = df.drop("Churn", axis=1)
    y = df["Churn"].apply(lambda x: 1 if x == "Yes" else 0)

    # 2. Pipeline Step 1: Feature Engineering
    feat_engineer = FeatureEngineer()

    # 3. Pipeline Step 2: Preprocessing
    # make_column_selector is used to handle dynamic columns created by FeatureEngineer
    
    numeric_transformer = Pipeline(steps=[
        ('scaler', StandardScaler())
    ])

    categorical_transformer = Pipeline(steps=[
        ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numeric_transformer, make_column_selector(dtype_include=np.number)),
            ('cat', categorical_transformer, make_column_selector(dtype_include=object))
        ]
    )

    # 4. Pipeline Step 3: Model Definition (Voting Ensemble)
    rf = RandomForestClassifier(n_estimators=100, random_state=42)
    xgb = XGBClassifier(eval_metric='logloss', random_state=42)
    lr = LogisticRegression(max_iter=1000, random_state=42)

    voting_clf = VotingClassifier(
        estimators=[('rf', rf), ('xgb', xgb), ('lr', lr)],
        voting='soft'
    )

    # 5. Create the Master Pipeline
    # Structure: Data -> FeatureEngineer -> ColumnTransformer -> VotingClassifier
    model_pipeline = Pipeline(steps=[
        ('feature_engineering', feat_engineer), # <--- CORRECTION HERE (Direct Step)
        ('preprocessor', preprocessor),
        ('classifier', voting_clf)
    ])

    # 6. Cross-Validation (Stratified K-Fold)
    logger.info("Starting Stratified K-Fold Cross-Validation (k=5)...")
    
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    
    scoring = ['accuracy', 'precision', 'recall', 'f1', 'roc_auc']
    
    # This will now work because the pipeline structure is cleaner
    scores = cross_validate(model_pipeline, X, y, cv=cv, scoring=scoring, n_jobs=-1)

    # 7. Log Results
    logger.info("=== Cross-Validation Results (With Feature Engineering) ===")
    logger.info(f"Mean Accuracy:  {np.mean(scores['test_accuracy']):.4f} (+/- {np.std(scores['test_accuracy']):.4f})")
    logger.info(f"Mean ROC AUC:   {np.mean(scores['test_roc_auc']):.4f}")
    logger.info(f"Mean Recall:    {np.mean(scores['test_recall']):.4f}")
    logger.info(f"Mean F1-Score:  {np.mean(scores['test_f1']):.4f}")

    # 8. Train Final Model and Save
    logger.info("Retraining final model on the full training dataset...")
    model_pipeline.fit(X, y)

    model_dir = project_root / "models"
    model_dir.mkdir(exist_ok=True)
    
    model_path = model_dir / "voting_classifier_v2_engineered.joblib"
    joblib.dump(model_pipeline, model_path)
    
    logger.info(f"Model successfully saved at: {model_path}")

if __name__ == "__main__":
    train()
