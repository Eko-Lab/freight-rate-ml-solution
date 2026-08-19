# Freight Rate Prediction Solution

This repository contains a reproducible solution for the Freight Rate Prediction Challenge. The pipeline trains on `train-test.csv`, uses a time-based October holdout for validation, fits the final model on all labeled rows, predicts every validation load, and fills the supplied December chart-input file.

## Method

The selected model is a scikit-learn `GradientBoostingRegressor` with 300 estimators, depth 3, learning rate 0.05, Huber loss, and fixed random seed 42. Categorical pickup, delivery, and equipment fields are one-hot encoded; numeric fields are median-imputed. Date is expanded into elapsed days from 2025-01-01, month, day of week, and day of year. Predictions are clipped to a minimum of $1 to satisfy the scorer's positivity constraint.

The validation split is chronological rather than random: rows dated before 2025-10-01 are used for fitting and October 2025 is held out. This mimics the actual forward-looking challenge setting, where labeled development data ends on October 31 and validation begins on November 1.

## Run

From the repository root, install dependencies and run:

```bash
python -m pip install -r requirements.txt
python solution.py --data-dir /path/to/data --output-dir outputs
python score.py --predictions outputs/validation_predictions.csv --december-predictions outputs/december_chart_inputs.csv --output-dir outputs/scorer_results
```

The final prediction file is `outputs/validation_predictions.csv`. The December file is `outputs/december_chart_inputs.csv`, and the scorer-generated chart is `outputs/scorer_results/candidate_december.png`.

## Validation result

The October holdout produced MAE 108.41, RMSE 647.08, and R² 0.821. The supplied scorer validated 12,000 validation predictions and 31 December predictions successfully.

## Files

| File | Purpose |
|---|---|
| `solution.py` | End-to-end training, validation, and prediction pipeline |
| `score.py` | Supplied structural scorer |
| `requirements.txt` | Runtime dependencies |
| `outputs/validation_predictions.csv` | Final 12,000-row validation submission |
| `outputs/december_chart_inputs.csv` | Completed December inputs |
| `outputs/scorer_results/candidate_december.png` | Required December chart |
| `report.md` / `report.pdf` | Assessment report |
