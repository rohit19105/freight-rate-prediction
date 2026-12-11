
import logging

from src.preprocessing import (
    PROJECT_ROOT,
    load_datasets,
    preprocess_datasets,
    preprocess_with_median
)
from src.features import build_features
from src.train import train_model
from src.predict import generate_predictions, save_predictions
from src.evaluate import evaluate_model

# def main():
#     logging.basicConfig(
#         level=logging.INFO,
#         format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
#         datefmt="%Y-%m-%d %H:%M:%S"
#     )
#
#     logger = logging.getLogger(__name__)
#
#     logger.info("Starting freight rate prediction pipeline")
#
#     train_df, validation_df, december_df = load_datasets()
#
#     train_df, validation_df, december_df, weight_median = (
#         preprocess_datasets(train_df, validation_df, december_df)
#     )
#
#     logger.info("All datasets loaded and preprocessed successfully")
#     logger.info("Training shape: %s", train_df.shape)
#     logger.info("Validation shape: %s", validation_df.shape)
#     logger.info("December shape: %s", december_df.shape)
#
#     # Chronological evaluation split
#     model_train_df = train_df[
#         train_df["date"] < "2025-09-01"
#         ].copy()
#
#     model_valid_df = train_df[
#         (train_df["date"] >= "2025-09-01") &
#         (train_df["date"] <= "2025-10-31")
#         ].copy()
#
#     logger.info(
#         "Chronological split | Training: %d | Validation: %d",
#         len(model_train_df),
#         len(model_valid_df)
#     )
#
#     X_train = build_features(train_df)
#     X_validation = build_features(validation_df)
#     X_december = build_features(december_df)
#
#     logger.info("Feature engineering completed successfully")
#     logger.info("Training features: %s", X_train.shape)
#     logger.info("Validation features: %s", X_validation.shape)
#     logger.info("December features: %s", X_december.shape)
#
#     y_train = train_df["posted_rate"]
#
#     model = train_model(X_train, y_train)
#
#     logger.info("Model training pipeline executed successfully")
#
#     validation_predictions, december_predictions = generate_predictions(
#         model,
#         X_validation,
#         X_december
#     )
#
#     validation_output, december_output = save_predictions(
#         validation_df,
#         december_df,
#         validation_predictions,
#         december_predictions,
#         PROJECT_ROOT / "outputs"
#     )
#
#     logger.info("Prediction generation and saving completed successfully")
#
#
# if __name__ == "__main__":
#     main()



def main():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"
    )

    logger = logging.getLogger(__name__)
    logger.info("Starting freight rate prediction pipeline")

    # --------------------------------------------------
    # 1. Load raw datasets
    # --------------------------------------------------
    train_raw, validation_raw, december_raw = load_datasets()

    logger.info("All raw datasets loaded successfully")

    # --------------------------------------------------
    # 2. Chronological evaluation split
    # --------------------------------------------------
    model_train_raw = train_raw[
        train_raw["date"] < "2025-09-01"
    ].copy()

    model_valid_raw = train_raw[
        (train_raw["date"] >= "2025-09-01") &
        (train_raw["date"] <= "2025-10-31")
    ].copy()

    logger.info(
        "Chronological split | Training: %d | Validation: %d",
        len(model_train_raw),
        len(model_valid_raw)
    )

    # --------------------------------------------------
    # 3. Preprocess evaluation datasets
    # --------------------------------------------------
    evaluation_weight_median = (
        model_train_raw["weight"].abs().median()
    )

    model_train_df = preprocess_with_median(
        model_train_raw,
        evaluation_weight_median
    )

    model_valid_df = preprocess_with_median(
        model_valid_raw,
        evaluation_weight_median
    )

    # --------------------------------------------------
    # 4. Build evaluation features
    # --------------------------------------------------
    X_eval_train = build_features(model_train_df)
    X_eval_valid = build_features(model_valid_df)

    y_eval_train = model_train_df["posted_rate"]
    y_eval_valid = model_valid_df["posted_rate"]

    logger.info("Evaluation feature engineering completed")
    logger.info("Evaluation training features: %s", X_eval_train.shape)
    logger.info("Evaluation validation features: %s", X_eval_valid.shape)

    # --------------------------------------------------
    # 5. Train and evaluate chronological model
    # --------------------------------------------------
    evaluation_model = train_model(
        X_eval_train,
        y_eval_train
    )

    metrics = evaluate_model(
        evaluation_model,
        X_eval_valid,
        y_eval_valid
    )

    logger.info(
        "Chronological evaluation completed | "
        "MAE: %.2f | RMSE: %.2f | R2: %.4f",
        metrics["mae"],
        metrics["rmse"],
        metrics["r2"]
    )

    # --------------------------------------------------
    # 6. Preprocess complete datasets for final training
    # --------------------------------------------------
    train_df, validation_df, december_df, weight_median = (
        preprocess_datasets(
            train_raw,
            validation_raw,
            december_raw
        )
    )

    logger.info("Final training datasets preprocessed successfully")
    logger.info("Final training weight median: %.2f", weight_median)

    # --------------------------------------------------
    # 7. Build final features
    # --------------------------------------------------
    X_train = build_features(train_df)
    X_validation = build_features(validation_df)
    X_december = build_features(december_df)

    y_train = train_df["posted_rate"]

    logger.info("Final feature engineering completed")
    logger.info("Training features: %s", X_train.shape)
    logger.info("Validation features: %s", X_validation.shape)
    logger.info("December features: %s", X_december.shape)

    # --------------------------------------------------
    # 8. Train final model on all 48,000 rows
    # --------------------------------------------------
    final_model = train_model(X_train, y_train)

    logger.info("Final model training completed")

    # --------------------------------------------------
    # 9. Generate final predictions
    # --------------------------------------------------
    validation_predictions, december_predictions = (
        generate_predictions(
            final_model,
            X_validation,
            X_december
        )
    )

    # --------------------------------------------------
    # 10. Save prediction files
    # --------------------------------------------------
    validation_output, december_output = save_predictions(
        validation_raw,
        december_raw,
        validation_predictions,
        december_predictions,
        PROJECT_ROOT / "outputs"
    )

    logger.info("Prediction generation and saving completed")
    logger.info("Freight rate prediction pipeline completed successfully")


if __name__ == "__main__":
    main()
