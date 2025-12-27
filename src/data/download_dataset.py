import kagglehub
import shutil
import logging
import sys
from pathlib import Path
from typing import Optional

# Professional Logging Configuration
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout)
    ]
)

logger = logging.getLogger(__name__)

# Constants
DATASET_HANDLE = "blastchar/telco-customer-churn"
# Resolves to project root (2 levels up from this script)
RAW_DATA_PATH = Path(__file__).resolve().parents[2] / "data" / "raw"
DESTINATION_FILENAME = "telco_customer_churn.csv"

def download_data(
    dataset_handle: str = DATASET_HANDLE, 
    output_dir: Path = RAW_DATA_PATH
) -> None:
    """
    Downloads the dataset from Kaggle and moves the CSV file to the raw data directory.
    
    Args:
        dataset_handle (str): The Kaggle dataset identifier.
        output_dir (Path): The path where the file should be saved.
    """
    
    logger.info(f"Starting download process for: {dataset_handle}")

    # 1. Ensure destination directory exists
    try:
        output_dir.mkdir(parents=True, exist_ok=True)
    except OSError as e:
        logger.error(f"Failed to create directory {output_dir}: {e}")
        raise

    # 2. Download dataset (Network Operation)
    try:
        logger.info("Connecting to KaggleHub...")
        path_cache = kagglehub.dataset_download(dataset_handle)
        logger.info(f"Download successful in cache: {path_cache}")
    except Exception as e:
        logger.error(f"Critical error downloading dataset. Check connection and credentials. Details: {e}")
        raise 

    # 3. Process and Move file (File System Operation)
    try:
        cache_dir = Path(path_cache)
        # Search for any .csv file in the downloaded folder
        csv_files = list(cache_dir.glob("*.csv"))

        if not csv_files:
            error_msg = "No .csv file found in the downloaded package."
            logger.error(error_msg)
            raise FileNotFoundError(error_msg)

        source_file = csv_files[0]
        dest_file = output_dir / DESTINATION_FILENAME

        logger.info(f"CSV file identified: {source_file.name}")
        
        # Use copy2 to preserve metadata
        shutil.copy2(source_file, dest_file)
        
        logger.info(f"✅ Success! Dataset saved to: {dest_file}")

    except PermissionError:
        logger.error(f"Permission error writing to {dest_file}. Check folder permissions.")
        raise
    except Exception as e:
        logger.error(f"Unexpected error moving file: {e}")
        raise

if __name__ == "__main__":
    try:
        download_data()
    except Exception:
        # Returns error code to system (crucial for CI/CD)
        sys.exit(1)
