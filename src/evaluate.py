
import logging
import numpy as np

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

logger = logging.getLogger(__name__)


def evaluate_model(model, X_validation, y_validation):
    """
    Evaluate a trained model using validation data.

    Returns:
        Dictionary containing MAE, RMSE and R2.
    """

    if len(X_validation) != len(y_validation):
        raise ValueError(
            "Validation features and target have different row counts."
        )

    predictions = model.predict(X_validation)

    mae = mean_absolute_error(y_validation, predictions)
    rmse = np.sqrt(mean_squared_error(y_validation, predictions))
    r2 = r2_score(y_validation, predictions)

    metrics = {
        "mae": mae,
        "rmse": rmse,
        "r2": r2
    }

    logger.info(
        "Validation results | MAE: %.2f | RMSE: %.2f | R2: %.4f",
        mae,
        rmse,
        r2
    )

    return metrics
