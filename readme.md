# Freight Rate Prediction Challenge

A machine learning solution for predicting freight shipment rates using historical shipment, location, equipment, distance, and weight information.

## Project Overview

This project develops and evaluates a regression model to predict freight rates. It includes exploratory data analysis, data preprocessing, feature engineering, model experimentation, chronological validation, and final prediction generation.

The final model uses a Gradient Boosting Regressor within a Scikit-learn preprocessing pipeline.

## Project Structure

```text
freight-rate-prediction/
│
├── data/
│   ├── train-test.csv
│   ├── validation.csv
│   ├── validation-predictions-template.csv
│   └── december-chart-inputs.csv
│
├── notebooks/
│   ├── 01_exploratory_data_analysis.ipynb
│   ├── 02_data_preprocessing.ipynb
│   ├── 03_model_experiments.ipynb
│   └── 04_final_training_and_predictions.ipynb
│
├── src/
│   ├── __init__.py
│   ├── preprocessing.py
│   ├── features.py
│   ├── train.py
│   ├── evaluate.py
│   └── predict.py
│
├── outputs/
│   ├── validation_predictions.csv
│   └── december_predictions.csv
│
├── scorer_results/
│   └── candidate_december.png
│
├── models/
├── main.py
├── score.py
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
```

## Methodology

### 1. Exploratory Data Analysis
- Analyzed shipment characteristics, target distribution, and feature relationships.
- Examined missing values, negative weights, and potential data-quality issues.
- Investigated the relationship between shipment distance and posted freight rates.

### 2. Data Preprocessing and Feature Engineering
- Converted negative weight values to absolute values.
- Imputed missing weights using the training-set median.
- Created a missing-weight indicator.
- Extracted month and day of the week from shipment dates.
- Encoded categorical features using OneHotEncoder with unknown-category handling.

### 3. Model Training and Validation

A chronological split was used to evaluate the model:

- Training set: 38,477 records.
- Validation set: 9,523 records.
- Training period: January–August 2025.
- Validation period: September–October 2025.

The final model was subsequently trained on all 48,000 labeled records.

### 4. Final Model

Gradient Boosting Regressor with the following configuration:

- `n_estimators=300`
- `learning_rate=0.05`
- `max_depth=4`
- `min_samples_leaf=30`
- `loss="huber"`
- `random_state=42`

### 5. Validation Results

| Metric | Result |
|---|---:|
| MAE | 111.10 |
| RMSE | 634.55 |
| R² | 0.8271 |

## Setup and Execution

### Prerequisites
- Python 3.10 or later
- pip

### 1. Clone the repository

```bash
git clone https://github.com/rohit19105/freight-rate-prediction.git
cd freight-rate-prediction
```

### 2. Create and activate a virtual environment

```bash
python -m venv .venv
```

Windows:

```bash
.venv\Scripts\activate
```

### 3. Install dependencies

```bash
python -m pip install -r requirements.txt
```

### 4. Configure the project root

Copy `.env.example` to `.env` and set `PROJECT_ROOT` to the absolute path of the project directory.

Example:

```text
PROJECT_ROOT=E:/path/to/freight-rate-prediction
```

### 5. Run the complete pipeline

```bash
python main.py
```

The pipeline performs chronological evaluation, trains the final model on the full training dataset, and generates predictions for the validation and December datasets.

Generated files:

- `outputs/validation_predictions.csv`
- `outputs/december_predictions.csv`

## Run the Assessment Scorer

After generating predictions, run:

```bash
python score.py --predictions outputs/validation_predictions.csv --december-predictions outputs/december_predictions.csv
```

The scorer validates the prediction files and generates:

```text
scorer_results/candidate_december.png
```