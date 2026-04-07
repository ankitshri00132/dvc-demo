import pandas as pd
import numpy as np
import os
import joblib
import logging

from sklearn.linear_model import LinearRegression
from sklearn.base import BaseEstimator


# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('app.log', mode='a'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger('model_building')


def load_data(url: str) -> pd.DataFrame:
    """Load data from a CSV file."""
    try:
        logger.info(f"Loading data from {url}")
        df = pd.read_csv(url)
        logger.info(f"Data loaded successfully. Shape: {df.shape}")
        return df
    except FileNotFoundError:
        logger.error(f"File not found: {url}")
        raise
    except Exception as e:
        logger.error(f"Error loading data from {url}: {e}")
        raise


def train_model(model: BaseEstimator, X_train: np.ndarray, y_train: np.ndarray) -> BaseEstimator:
    """Train a model on the given data."""
    try:
        logger.info(f"Training model: {model.__class__.__name__}")
        trained_model = model.fit(X_train, y_train)
        logger.info("Model trained successfully")
        return trained_model
    except Exception as e:
        logger.error(f"Error training model: {e}")
        raise


def save_model(model: BaseEstimator) -> None:
    """Save the trained model to disk."""
    try:
        path = os.path.join("models")
        os.makedirs(path, exist_ok=True)
        model_path = os.path.join(path, 'model.joblib')
        joblib.dump(model, model_path)
        logger.info(f"Model saved to {model_path}")
    except Exception as e:
        logger.error(f"Error saving model: {e}")
        raise


def main():
    try:
        logger.info("===== Model Building Stage Started =====")

        train_data = load_data('./data/processed/train.csv')

        X_train = train_data.iloc[:, :-1].values
        y_train = train_data.iloc[:, -1].values
        logger.info(f"Training data split: X_train={X_train.shape}, y_train={y_train.shape}")

        trained_model = train_model(LinearRegression(), X_train, y_train)

        save_model(trained_model)

        logger.info("===== Model Building Stage Completed =====")
    except Exception as e:
        logger.error(f"Model Building Stage Failed: {e}")
        raise


if __name__ == '__main__':
    main()