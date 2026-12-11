
import logging

import pandas as pd

logger = logging.getLogger(__name__)

# Categorical features
CATEGORICAL_FEATURES = [
    "pickup",
    "delivery",
    "equipment"
]

# Numerical features
NUMERICAL_FEATURES = [
    "distance",
    "weight",
    "month",
    "day_of_week",
    "weight_missing"
]

# Final feature order used by the model
FEATURES = CATEGORICAL_FEATURES + NUMERICAL_FEATURES


def build_features(df):
    """
    Generate the final model features from a preprocessed dataset.

    Expected input:
        Dataset returned by preprocess_datasets().

    Returns:
        DataFrame containing the eight final model features.
    """

    data = df.copy()

    required_columns = [
        "pickup",
        "delivery",
        "equipment",
        "distance",
        "weight",
        "weight_missing",
        "date"
    ]

    missing_columns = [
        col for col in required_columns if col not in data.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns for feature engineering: "
            f"{missing_columns}"
        )

    # Extract date-based features
    data["month"] = data["date"].dt.month
    data["day_of_week"] = data["date"].dt.dayofweek

    # Handle missing categorical values
    for col in CATEGORICAL_FEATURES:
        data[col] = data[col].fillna("Unknown").astype(str)

    # Select features in a consistent order
    X = data[FEATURES].copy()

    logger.info(
        "Feature engineering completed. Shape: %s",
        X.shape
    )

    return X
