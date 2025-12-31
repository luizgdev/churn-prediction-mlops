import pandas as pd
from sklearn.model_selection import train_test_split
from pathlib import Path
import logging
import sys

# gets the project root
project_root = Path(__file__).resolve().parents[2]
sys.path.append(str(project_root))

# Import our cleaner to process data BEFORE splitting
# (Since our cleaning is structural and rule-based, not statistical, it's safe here)
from src.data.preprocess import load_and_clean_data

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(message)s")
logger = logging.getLogger()

def split_and_save_data(
    input_path: Path, 
    output_dir: Path, 
    test_size: float = 0.2, 
    random_state: int = 42
):
    """
    Loads raw data, cleans it, splits into Train/Test, and saves to processed folder.
    Uses Stratified Split based on Churn target.
    """
    
    # 1. Load and Clean
    logger.info("Loading and cleaning raw data...")
    df = load_and_clean_data(str(input_path))
    
    # 2. Split Data
    # We need to ensure 'Churn' exists for stratification
    if 'Churn' not in df.columns:
        raise ValueError("Column 'Churn' not found in dataset.")

    logger.info(f"Splitting data (Test Size: {test_size}, Stratified)...")
    train, test = train_test_split(
        df, 
        test_size=test_size, 
        random_state=random_state, 
        stratify=df['Churn'] # CRITICAL for imbalanced datasets
    )
    
    # 3. Save to Disk
    output_dir.mkdir(parents=True, exist_ok=True)
    
    train_path = output_dir / "train.csv"
    test_path = output_dir / "test.csv"
    
    train.to_csv(train_path, index=False)
    test.to_csv(test_path, index=False)
    
    logger.info(f"Split completed!")
    logger.info(f"Train set: {train.shape} saved to {train_path}")
    logger.info(f"Test set:  {test.shape} saved to {test_path}")

if __name__ == "__main__":
    project_dir = Path(__file__).resolve().parents[2]
    raw_data_path = project_dir / "data" / "raw" / "telco_customer_churn.csv"
    processed_dir = project_dir / "data" / "processed"
    
    split_and_save_data(raw_data_path, processed_dir)
