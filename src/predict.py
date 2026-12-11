
import logging
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def generate_predictions(model, X_validation, X_december):
    """
    Generate predictions for validation and December datasets.
    """

    logger.info("Generating validation predictions")
    validation_predictions = model.predict(X_validation)

    logger.info("Generating December predictions")
    december_predictions = model.predict(X_december)

    if not np.isfinite(validation_predictions).all():
        raise ValueError("Validation predictions contain invalid values.")

    if not np.isfinite(december_predictions).all():
        raise ValueError("December predictions contain invalid values.")

    logger.info(
        "Generated %d validation and %d December predictions",
        len(validation_predictions),
        len(december_predictions)
    )

    return validation_predictions, december_predictions


def save_predictions(
    validation_df,
    december_df,
    validation_predictions,
    december_predictions,
    output_dir
):
    """
    Save validation and December prediction CSV files.
    """

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if len(validation_df) != len(validation_predictions):
        raise ValueError("Validation row count does not match predictions.")

    if len(december_df) != len(december_predictions):
        raise ValueError("December row count does not match predictions.")

    # Validation output: exactly load_id and predicted_rate.
    validation_output = pd.DataFrame({
        "load_id": validation_df["load_id"].values,
        "predicted_rate": validation_predictions
    })

    validation_path = output_dir / "validation_predictions.csv"
    validation_output.to_csv(validation_path, index=False)

    # December output: retain original columns and update predicted_rate.
    december_output = december_df.copy()
    december_output["predicted_rate"] = december_predictions

    assert len(december_output) == len(december_predictions)
    assert list(december_output.columns) == list(december_df.columns)
    assert december_output["predicted_rate"].notna().all()

    december_path = output_dir / "december_predictions.csv"
    december_output.to_csv(december_path, index=False)

    logger.info("Validation predictions saved to %s", validation_path)
    logger.info("December predictions saved to %s", december_path)

    logger.info(
        "Validation prediction range: %.2f to %.2f",
        validation_output["predicted_rate"].min(),
        validation_output["predicted_rate"].max()
    )

    logger.info(
        "December prediction range: %.2f to %.2f",
        december_output["predicted_rate"].min(),
        december_output["predicted_rate"].max()
    )

    return validation_output, december_output
