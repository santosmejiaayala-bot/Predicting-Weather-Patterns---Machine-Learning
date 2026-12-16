# Predicting Weather Patterns — Machine Learning

## Overview

This project uses historical weather observations from 18 European cities to predict each city's mean temperature. The notebook builds a multi-output regression workflow in Python and compares Decision Tree and Random Forest models with a training-set mean baseline.

## Data

- `weather_prediction_dataset.csv` — the historical dataset used by the notebook (3,654 rows and 165 original columns).
- `DATE` is parsed as a date and used to construct calendar features.
- The target variables are the city-specific `*_temp_mean` columns.

Please retain the dataset's original attribution and license when redistributing it.

## Methods

The notebook:
1. Parses the date and creates month, day-of-year, and season features.
2. Engineers lagged, rolling-average, interaction, and difference features from prior observations.
3. Uses a chronological 80/20 train/test split.
4. Fits median imputation and tree-based regression models in scikit-learn pipelines.
5. Uses time-series cross-validation and randomized hyperparameter search.
6. Compares test-set MSE, MAE, and R² with a mean baseline, including location-level diagnostics.

The feature engineering uses shifted measurements for lagged and rolling features so that the engineered inputs refer to prior observations.

## Run locally

Python 3.9+ is recommended.

```bash
python -m venv .venv
# Windows:
.venv\\Scripts\\activate
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt
jupyter notebook WeatherBoy.ipynb
```

Run the notebook from the first cell through the final cell. Model fitting and evaluation can take time because randomized search is performed with time-series cross-validation.

## Results

The notebook is designed to report the comparison against the mean baseline and performance by city. Run the notebook end-to-end to regenerate those results. Do not quote a metric unless it is present in the current executed notebook.

## Limitations and next steps

- The target is same-day mean temperature using historical measurements available in this dataset; this is not a live operational weather forecast.
- The chronological holdout covers the final period in the dataset. Performance on other time periods or locations may differ.
- Consider comparing against a persistence baseline (for example, yesterday's temperature), reporting a separate metric per city, and saving the fitted model and evaluation tables.
- Re-run and save the notebook after execution so reviewers can inspect the results as well as the code.

## Files

- `WeatherBoy.ipynb` — data preparation, feature engineering, model training, and evaluation.
- `weather_prediction_dataset.csv` — input data.
- `Project Overview.pdf` — supplementary project overview.
- `requirements.txt` — Python dependencies.
