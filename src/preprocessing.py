
import logging
import os
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv


# Load environment configuration
PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")

PROJECT_ROOT = Path(
    os.getenv("PROJECT_ROOT", PROJECT_ROOT)
).resolve()

DATA_DIR = PROJECT_ROOT / "data"

logger = logging.getLogger(__name__)


def load_datasets(data_dir=DATA_DIR):
    """
    Load and validate training, validation,
    and December datasets.
    """

    train_path = data_dir / "train-test.csv"
    validation_path = data_dir / "validation.csv"
    december_path = data_dir / "december-chart-inputs.csv"

    for file_path in [train_path, validation_path, december_path]:
        if not file_path.exists():
            raise FileNotFoundError(
                f"Dataset not found: {file_path}"
            )

    train_df = pd.read_csv(train_path)
    validation_df = pd.read_csv(validation_path)
    december_df = pd.read_csv(december_path)

    required_columns = {
        "training": {
            "pickup", "delivery", "distance",
            "equipment", "weight", "date", "posted_rate"
        },
        "validation": {
            "load_id", "pickup", "delivery", "distance",
            "equipment", "weight", "date"
        },
        "december": {
            "pickup", "delivery", "distance",
            "equipment", "weight", "date"
        }
    }

    datasets = {
        "training": train_df,
        "validation": validation_df,
        "december": december_df
    }

    for name, df in datasets.items():
        missing = required_columns[name] - set(df.columns)

        if missing:
            raise ValueError(
                f"{name} dataset is missing columns: {sorted(missing)}"
            )

        logger.info(
            "%s dataset loaded successfully. Shape: %s",
            name.capitalize(),
            df.shape
        )

    return train_df, validation_df, december_df


def preprocess_datasets(train_df, validation_df, december_df):
    """
    Clean the datasets and handle missing values.

    The weight median is calculated only from the training dataset
    and reused for validation and December data to avoid data leakage.
    """

    logger.info("Starting dataset preprocessing")

    # Work on copies so the original raw datasets remain unchanged.
    train = train_df.copy()
    validation = validation_df.copy()
    december = december_df.copy()

    datasets = {
        "Training": train,
        "Validation": validation,
        "December": december
    }

    # 1. Convert date columns to datetime.
    for name, df in datasets.items():
        df["date"] = pd.to_datetime(df["date"], errors="raise")
        logger.info("%s date column converted to datetime", name)

    # 2. Ensure weight is numeric.
    for name, df in datasets.items():
        df["weight"] = pd.to_numeric(df["weight"], errors="raise")

    # 3. Create missing-value indicator before modifying weights.
    for df in datasets.values():
        df["weight_missing"] = df["weight"].isna().astype(int)

    # 4. Convert negative weights to absolute values.
    for name, df in datasets.items():
        negative_count = (df["weight"] < 0).sum()
        df["weight"] = df["weight"].abs()

        logger.info(
            "%s: converted %d negative weight values to absolute values",
            name,
            negative_count
        )

    # 5. Calculate median using training data only.
    weight_median = train["weight"].median()

    if pd.isna(weight_median):
        raise ValueError("Cannot calculate training weight median.")

    logger.info("Training weight median: %.2f", weight_median)

    # 6. Impute missing weights using the training median.
    for name, df in datasets.items():
        missing_count = df["weight"].isna().sum()
        df["weight"] = df["weight"].fillna(weight_median)

        logger.info(
            "%s: imputed %d missing weight values",
            name,
            missing_count
        )

        if df["weight"].isna().any():
            raise ValueError(
                f"{name} dataset still contains missing weight values."
            )

    logger.info("Dataset preprocessing completed successfully")

    return train, validation, december, weight_median


def preprocess_with_median(df, weight_median):
    """
    Preprocess a dataset using a weight median calculated
    from the appropriate training dataset.
    """

    data = df.copy()

    # Convert date to datetime
    data["date"] = pd.to_datetime(data["date"], errors="raise")

    # Ensure weight is numeric
    data["weight"] = pd.to_numeric(data["weight"], errors="raise")

    # Preserve missingness before cleaning
    data["weight_missing"] = data["weight"].isna().astype(int)

    # Correct negative weights
    negative_count = (data["weight"] < 0).sum()
    data["weight"] = data["weight"].abs()

    # Impute using the supplied training median
    missing_count = data["weight"].isna().sum()
    data["weight"] = data["weight"].fillna(weight_median)

    if data["weight"].isna().any():
        raise ValueError("Missing weights remain after imputation.")

    logger.info(
        "Preprocessed dataset | Negative weights: %d | "
        "Missing weights imputed: %d",
        negative_count,
        missing_count
    )

    return data