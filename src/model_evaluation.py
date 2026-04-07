import pandas as pd
import numpy as np
import os
import joblib
import json
import logging

from sklearn.metrics import mean_squared_error, r2_score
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
logger = logging.getLogger('model_evaluation')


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


def load_model(model_path: str) -> BaseEstimator:
    """Load a trained model from disk."""
    try:
        logger.info(f"Loading model from {model_path}")
        model = joblib.load(model_path)
        logger.info("Model loaded successfully")
        return model
    except FileNotFoundError:
        logger.error(f"Model file not found: {model_path}")
        raise
    except Exception as e:
        logger.error(f"Error loading model: {e}")
        raise


def metric_evaluation(model: BaseEstimator, X_test: pd.DataFrame, y_test: pd.DataFrame) -> None:
    """Evaluate model and save metrics to metrics.json."""
    try:
        logger.info("Running model evaluation...")
        y_pred = model.predict(X_test)
        R2_score = r2_score(y_test, y_pred)
        MSE = mean_squared_error(y_test, y_pred)

        metrics = {
            'Model': 'Linear Regression',
            'R2 Score': R2_score,
            'MSE': MSE
        }

        logger.info(f"Metrics — R2 Score: {R2_score:.4f}, MSE: {MSE:.4f}")

        with open('metrics.json', 'w') as f:
            json.dump(metrics, f, indent=4)
        logger.info("Metrics saved to metrics.json")
    except Exception as e:
        logger.error(f"Error during metric evaluation: {e}")
        raise


def main():
    try:
        logger.info("===== Model Evaluation Stage Started =====")

        test_data = load_data('./data/processed/test.csv')

        X_test = test_data.iloc[:, :-1]
        y_test = test_data.iloc[:, -1]

        model = load_model('./models/model.joblib')

        metric_evaluation(model, X_test, y_test)

        logger.info("===== Model Evaluation Stage Completed =====")
    except Exception as e:
        logger.error(f"Model Evaluation Stage Failed: {e}")
        raise


if __name__ == '__main__':
    main()
