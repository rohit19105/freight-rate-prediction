
import logging

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from src.features import (
    CATEGORICAL_FEATURES,
    NUMERICAL_FEATURES
)

logger = logging.getLogger(__name__)


def build_model():
    """
    Build the preprocessing and Gradient Boosting model pipeline.
    """

    preprocessor = ColumnTransformer([
        (
            "cat",
            OneHotEncoder(handle_unknown="ignore"),
            CATEGORICAL_FEATURES
        ),
        (
            "num",
            SimpleImputer(strategy="median"),
            NUMERICAL_FEATURES
        )
    ])

    model = Pipeline([
        ("preprocessor", preprocessor),
        (
            "model",
            GradientBoostingRegressor(
                n_estimators=300,
                learning_rate=0.05,
                max_depth=4,
                min_samples_leaf=30,
                loss="huber",
                random_state=42
            )
        )
    ])

    logger.info("Gradient Boosting model pipeline created")

    return model


def train_model(X_train, y_train):
    """
    Train the model using the prepared training features and target.
    """

    if X_train.empty or y_train.empty:
        raise ValueError("Training features or target cannot be empty.")

    if len(X_train) != len(y_train):
        raise ValueError(
            "Training features and target have different row counts."
        )

    model = build_model()

    logger.info("Starting model training")
    model.fit(X_train, y_train)

    logger.info("Model training completed successfully")

    return model
