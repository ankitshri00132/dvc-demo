import pandas as pd
import numpy as np
import os
import yaml
import logging

from sklearn.model_selection import train_test_split


# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('app.log', mode='a'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger('data_ingestion')


def load_params(params_path: str) -> float:
    """Load test_size parameter from params.yaml."""
    try:
        logger.info(f"Loading parameters from {params_path}")
        with open(params_path, 'r') as file:
            params = yaml.safe_load(file)
            test_size = params['data_ingestion']['test_size']
        logger.info(f"Parameter loaded: test_size={test_size}")
        return test_size

    except FileNotFoundError:
        logger.error(f"Parameter file not found: {params_path}")
        raise
    except KeyError as e:
        logger.error(f"Missing key in params file: {e}")
        raise
    except Exception as e:
        logger.error(f"Error loading parameters: {e}")
        raise


def load_data(url: str) -> pd.DataFrame:
    """Load data from a URL and select relevant columns."""
    try:
        logger.info(f"Loading data from URL: {url}")
        df = pd.read_csv(url)
        df = df[['type', 'sqft', 'stories', 'beds',
                 'baths', 'garage', 'lastSoldPrice']]
        logger.info(f"Data loaded successfully. Shape: {df.shape}")
        return df
    except Exception as e:
        logger.error(f"Error loading data from URL: {e}")
        raise


def save_data(path: str, train_data: pd.DataFrame, test_data: pd.DataFrame) -> None:
    """Save train and test data to CSV files."""
    try:
        os.makedirs(path, exist_ok=True)
        train_data.to_csv(os.path.join(path, 'train.csv'), index=False)
        test_data.to_csv(os.path.join(path, 'test.csv'), index=False)
        logger.info(
            f"Data saved to {path}: train={train_data.shape}, test={test_data.shape}")
    except Exception as e:
        logger.error(f"Error saving data to {path}: {e}")
        raise


def main() -> None:
    try:
        logger.info("===== Data Ingestion Stage Started =====")

        test_size = load_params('params.yaml')
        df = load_data(
            'https://drive.google.com/uc?export=download&id=1AqwldWGL5OwNXu0IvokGffzC-rPqm7df')
        train_data, test_data = train_test_split(
            df, test_size=test_size, random_state=42)

        path = os.path.join('data', 'raw')
        save_data(path, train_data, test_data)

        logger.info("===== Data Ingestion Stage Completed =====")
    except Exception as e:
        logger.error(f"Data Ingestion Stage Failed: {e}")
        raise


if __name__ == '__main__':
    main()
