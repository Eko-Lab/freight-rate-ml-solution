# Freight Rate Prediction Challenge Report

**Author:** Manus AI  
**Deliverable:** Freight-rate prediction pipeline and submission outputs

## Executive summary

This solution trains a robust regression model on 48,000 labeled loads and predicts the 12,000 unlabeled validation loads. The development data covers 2025-01-01 through 2025-10-31, while the validation data covers 2025-11-01 through 2025-12-31. I used a chronological October holdout to measure forward-looking performance rather than a random split. The selected Gradient Boosting model achieved an October holdout MAE of **$108.41**, RMSE of **$647.08**, and R² of **0.821**. The supplied scorer accepted all 12,000 validation predictions and all 31 December predictions.

## Data exploration and quality

The labeled development table contains 48,000 rows and 14 columns, including the target `posted_rate`. The validation table contains 12,000 rows and the same predictors without the target. The primary quantitative driver is `distance`, whose Pearson correlation with `posted_rate` is 0.909 in the supplied development data. Equipment also matters: the mean posted rates are approximately $2,271.55 for Dry Van, $2,445.09 for Flatbed, and $2,553.64 for Reefer. Location fields are important because rates vary materially by origin-destination lane even after accounting for distance.

| Diagnostic | Result | Treatment |
|---|---:|---|
| Development rows | 48,000 | Used for final fit |
| Validation rows | 12,000 | Predicted in ID order from the template |
| Development date range | 2025-01-01 to 2025-10-31 | Chronological source data |
| Validation date range | 2025-11-01 to 2025-12-31 | Future forecast horizon |
| Missing development weights | 300 | Median imputation |
| Missing validation weights | 165 | Median imputation |
| Missing development market index | 374 | Median imputation |
| Missing validation market index | 249 | Median imputation |
| Missing values in other modeled fields | 0 | No special treatment required |
| Duplicate full development rows | 0 | No deduplication required |
| Unseen validation pickup/delivery names | 725 / 722 | One-hot encoder ignores unseen levels safely |

The target distribution is right-skewed, with mean $2,373.98, median $2,030.76, and maximum $25,533.00. This motivated Huber loss, which is less sensitive to extreme residuals than ordinary squared-error fitting. Missing numeric inputs are imputed using training medians, while unknown future categorical levels are handled by `OneHotEncoder(handle_unknown='ignore')`.

## Validation design

The split is time-based. Rows dated before 2025-10-01 form the training portion with 43,147 observations, and October 2025 forms the holdout with 4,853 observations. This is intentionally aligned with deployment: the model learns from earlier months and is evaluated on a later month. A random split would allow observations from the future period to influence training and would produce a less realistic estimate of forecasting performance.

| Model | MAE | RMSE | R² |
|---|---:|---:|---:|
| Gradient Boosting, selected | **108.41** | **647.08** | **0.821** |
| Extra Trees | 155.12 | 683.78 | 0.800 |
| Ridge regression | 216.52 | 666.91 | 0.810 |
| Random Forest | 247.68 | 717.60 | 0.780 |

Gradient Boosting was selected because it had the lowest holdout MAE, the primary practical error measure for rate prediction. It combines one-hot categorical features, geographic coordinates, distance, weight, market index, quote signal, and calendar features. The final model is refit on all 48,000 labeled rows before generating the submission.

## December chart prediction

The December chart file contains only the lane descriptors, weight, and date; it does not include coordinates, market index, or quote signal. For this reduced schema, the pipeline fills the omitted location fields from the training route medians and fills the omitted market variables from the observed Lexington–Fort Wayne Dry Van route median, with a full-training fallback if necessary. The resulting rates are positive and are written back without changing the required seven-column order. The scorer produced the chart below.

![Candidate December predicted load rate](outputs/scorer_results/candidate_december.png)

The nearly flat profile reflects the reduced December input schema and the route-level median defaults for omitted live-market variables. This is appropriate for the supplied chart contract, but a production system should supply the actual market and quote signals for each future day.

## Reproduction and submission files

The main implementation is `solution.py`. It writes `validation_predictions.csv`, `december_chart_inputs.csv`, and `validation_metrics.json` under the selected output directory. Running the supplied `score.py` validates exact IDs, row counts, date coverage, fixed December inputs, finite numeric values, and positive predictions; it then writes `candidate_december.png`.

The final artifacts are:

| Artifact | Description |
|---|---|
| `outputs/validation_predictions.csv` | Exactly 12,000 rows with `load_id,predicted_rate` |
| `outputs/december_chart_inputs.csv` | 31 dated December rows with predictions |
| `outputs/scorer_results/candidate_december.png` | Scorer-generated chart |
| `outputs/validation_metrics.json` | Holdout metrics |
| `solution.py` | Reproducible pipeline |
| `README.md` | Setup and run instructions |

## References

[1]: `assessment_findings.md` "Assessment requirements extracted from the supplied Freight Rate ML Assessment PDF and README"

[2]: `profile_output.txt` "Exploratory profiling of the supplied train-test.csv and validation.csv files"

[3]: `score.py` "Supplied structural scorer and December chart generator"
