import pandas as pd
import numpy as np
import os
import logging

from sklearn.impute import KNNImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('app.log', mode='a'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger('data_preprocessing')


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


def transformer_pipeline(columns: list) -> Pipeline:
    """Create a preprocessing pipeline with encoding, scaling, and imputation."""
    try:
        logger.info("Building transformer pipeline")
        transformer = ColumnTransformer(
            [
                ('encoder', OneHotEncoder(
                    max_categories=5, sparse_output=False), ['type']),
                ('scale_fill', make_pipeline(StandardScaler()), columns)
            ],
            remainder='passthrough',
            verbose_feature_names_out=False
        ).set_output(transform='pandas')

        pipeline = Pipeline(
            [
                ('transform', transformer),
                ('fillna', KNNImputer())
            ]
        ).set_output(transform='pandas')

        logger.info("Transformer pipeline created successfully")
        return pipeline
    except Exception as e:
        logger.error(f"Error building transformer pipeline: {e}")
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
        logger.info("===== Data Preprocessing Stage Started =====")

        train_data = load_data('./data/raw/train.csv')
        test_data = load_data('./data/raw/test.csv')

        columns = ['sqft', 'stories', 'beds', 'baths', 'garage']

        pipeline = transformer_pipeline(columns=columns)

        logger.info("Applying transformations to training data...")
        train_data = pipeline.fit_transform(train_data)
        logger.info("Applying transformations to test data...")
        test_data = pipeline.transform(test_data)

        path = os.path.join('data', 'processed')
        save_data(path, train_data=train_data, test_data=test_data)

        logger.info("===== Data Preprocessing Stage Completed =====")
    except Exception as e:
        logger.error(f"Data Preprocessing Stage Failed: {e}")
        raise


if __name__ == '__main__':
    main()
