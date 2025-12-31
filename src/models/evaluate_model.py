import sys
import pandas as pd
import numpy as np
import joblib
import logging
import json
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, precision_recall_curve
from sklearn.model_selection import learning_curve

# --- PATH SETUP ---
project_root = Path(__file__).resolve().parents[2]
sys.path.append(str(project_root))

from src.features.build_features import FeatureEngineer

# --- LOGGING ---
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(message)s")
logger = logging.getLogger()

def plot_learning_curve(estimator, X, y, save_path, cv=5, n_jobs=-1):
    """
    Generates and saves a learning curve plot to diagnose overfitting/underfitting.
    """
    logger.info("Generating Learning Curve (this might take a moment)...")
    
    train_sizes, train_scores, test_scores = learning_curve(
        estimator, 
        X, 
        y, 
        cv=cv, 
        n_jobs=n_jobs, 
        train_sizes=np.linspace(0.1, 1.0, 5), # 5 steps from 10% to 100% data
        scoring='roc_auc' # We check AUC stability
    )

    # Calculate mean and std
    train_scores_mean = np.mean(train_scores, axis=1)
    train_scores_std = np.std(train_scores, axis=1)
    test_scores_mean = np.mean(test_scores, axis=1)
    test_scores_std = np.std(test_scores, axis=1)

    # Plot
    plt.figure(figsize=(10, 6))
    plt.title("Learning Curve (Voting Ensemble)")
    plt.xlabel("Training Examples")
    plt.ylabel("Score (ROC AUC)")
    
    # Train Score
    plt.plot(train_sizes, train_scores_mean, 'o-', color="r", label="Training score")
    plt.fill_between(train_sizes, 
                     train_scores_mean - train_scores_std,
                     train_scores_mean + train_scores_std, alpha=0.1, color="r")
    
    # Cross-Validation Score
    plt.plot(train_sizes, test_scores_mean, 'o-', color="g", label="Cross-validation score")
    plt.fill_between(train_sizes, 
                     test_scores_mean - test_scores_std,
                     test_scores_mean + test_scores_std, alpha=0.1, color="g")

    plt.legend(loc="best")
    plt.grid(True)
    plt.tight_layout()
    
    plt.savefig(save_path)
    logger.info(f"Learning Curve saved to {save_path}")
    plt.close()

def evaluate():
    """
    Evaluates the trained model on TEST set and generates diagnostics plots.
    """
    
    # 1. Setup Paths
    test_path = project_root / "data" / "processed" / "test.csv"
    train_path = project_root / "data" / "processed" / "train.csv" # Need train for Learning Curve
    model_path = project_root / "models" / "voting_classifier_v2_engineered.joblib"
    reports_dir = project_root / "reports"
    figures_dir = reports_dir / "figures"
    
    reports_dir.mkdir(exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    # 2. Load Data and Model
    logger.info("Loading Data and Model...")
    if not test_path.exists() or not train_path.exists():
        raise FileNotFoundError("Data files not found.")
    
    df_test = pd.read_csv(test_path)
    df_train = pd.read_csv(train_path) # Loaded for Learning Curve
    
    X_test = df_test.drop("Churn", axis=1)
    y_test = df_test["Churn"].apply(lambda x: 1 if x == "Yes" else 0)
    
    X_train = df_train.drop("Churn", axis=1)
    y_train = df_train["Churn"].apply(lambda x: 1 if x == "Yes" else 0)
    
    model = joblib.load(model_path)

    # 3. DIAGNOSTIC 1: Learning Curve (Overfitting vs Underfitting)
    # We use X_train because Learning Curve needs to simulate training process
    lc_path = figures_dir / "learning_curve.png"
    plot_learning_curve(model, X_train, y_train, lc_path)

    # 4. Generate Predictions on Test Set
    logger.info("Generating predictions on Test Set...")
    y_proba = model.predict_proba(X_test)[:, 1]
    
    # 5. Threshold Tuning
    roc_auc = roc_auc_score(y_test, y_proba)
    precision, recall, thresholds = precision_recall_curve(y_test, y_proba)
    fscore = (2 * precision * recall) / (precision + recall)
    ix = np.argmax(fscore)
    best_thresh = thresholds[ix]
    
    logger.info(f"Best Threshold: {best_thresh:.4f} (Max F1: {fscore[ix]:.4f})")
    
    # 6. Final Metrics Report
    y_pred_optimized = (y_proba >= best_thresh).astype(int)
    
    report_dict = classification_report(y_test, y_pred_optimized, output_dict=True)
    report_dict['roc_auc'] = roc_auc
    report_dict['optimal_threshold'] = best_thresh
    
    with open(reports_dir / "metrics.json", 'w') as f:
        json.dump(report_dict, f, indent=4)

    # 7. DIAGNOSTIC 2: Confusion Matrix
    cm = confusion_matrix(y_test, y_pred_optimized)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False)
    plt.title(f"Confusion Matrix (Threshold: {best_thresh:.2f})")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    
    cm_path = figures_dir / "confusion_matrix.png"
    plt.savefig(cm_path)
    logger.info(f"Confusion Matrix saved to {cm_path}")
    
    print("\n" + "="*40)
    print(f"EVALUATION COMPLETE")
    print(f"Plots saved in: {figures_dir}")
    print("="*40)

if __name__ == "__main__":
    evaluate()
