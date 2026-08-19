from __future__ import annotations

from pathlib import Path
import argparse
import json
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

FEATURES = [
    'pickup','delivery','equipment','pickup_lat','pickup_lon','delivery_lat','delivery_lon',
    'distance','weight','market_index','quote_signal','date_ord','month','dayofweek','dayofyear'
]
CATEGORICAL = ['pickup','delivery','equipment']
NUMERIC = [c for c in FEATURES if c not in CATEGORICAL]
TARGET = 'posted_rate'


def add_features(frame: pd.DataFrame, origin: pd.Timestamp) -> pd.DataFrame:
    out = frame.copy()
    out['date'] = pd.to_datetime(out['date'], errors='coerce')
    out['date_ord'] = (out['date'] - origin).dt.days
    out['month'] = out['date'].dt.month
    out['dayofweek'] = out['date'].dt.dayofweek
    out['dayofyear'] = out['date'].dt.dayofyear
    return out


def make_model() -> Pipeline:
    pre = ColumnTransformer([
        ('cat', Pipeline([
            ('impute', SimpleImputer(strategy='most_frequent')),
            ('onehot', OneHotEncoder(handle_unknown='ignore')),
        ]), CATEGORICAL),
        ('num', SimpleImputer(strategy='median'), NUMERIC),
    ])
    model = GradientBoostingRegressor(
        n_estimators=300, max_depth=3, learning_rate=0.05, loss='huber', random_state=42
    )
    return Pipeline([('preprocess', pre), ('model', model)])


def make_december_features(december: pd.DataFrame, train: pd.DataFrame) -> pd.DataFrame:
    """Complete the reduced chart-input schema using training-derived route defaults."""
    out = december.copy()
    route = train[(train.pickup == 'Lexington') & (train.delivery == 'Fort Wayne') & (train.equipment == 'Dry Van')]
    if route.empty:
        route = train
    # Coordinates are deterministic for a named location; use route medians as a safe fallback.
    for c in ['pickup_lat','pickup_lon','delivery_lat','delivery_lon']:
        if c.startswith('pickup_'):
            vals = route[c].dropna()
        else:
            vals = route[c].dropna()
        out[c] = float(vals.median()) if len(vals) else float(train[c].median())
    # The chart schema omits live market inputs. Use the recent route/equipment median,
    # falling back to the full-training median if the lane is sparse.
    for c in ['market_index','quote_signal']:
        vals = route[c].dropna()
        out[c] = float(vals.median()) if len(vals) else float(train[c].median())
    return add_features(out, pd.Timestamp('2025-01-01'))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-dir', default='/home/ubuntu/upload')
    parser.add_argument('--output-dir', default='outputs')
    args = parser.parse_args()
    data_dir, output_dir = Path(args.data_dir), Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    train = pd.read_csv(data_dir/'train-test.csv')
    validation = pd.read_csv(data_dir/'validation.csv')
    template = pd.read_csv(data_dir/'validation-predictions-template.csv')
    december = pd.read_csv(data_dir/'december-chart-inputs.csv')
    origin = pd.Timestamp('2025-01-01')
    train = add_features(train, origin)
    validation = add_features(validation, origin)

    # Time-based holdout: October is held out to mimic the November-December forecast horizon.
    fit_mask = train['date'] < pd.Timestamp('2025-10-01')
    holdout_mask = ~fit_mask
    holdout_model = make_model()
    holdout_model.fit(train.loc[fit_mask, FEATURES], train.loc[fit_mask, TARGET])
    holdout_pred = np.maximum(holdout_model.predict(train.loc[holdout_mask, FEATURES]), 1.0)
    y_holdout = train.loc[holdout_mask, TARGET]
    metrics = {
        'holdout_period': '2025-10-01 to 2025-10-31',
        'train_rows': int(fit_mask.sum()),
        'holdout_rows': int(holdout_mask.sum()),
        'mae': float(mean_absolute_error(y_holdout, holdout_pred)),
        'rmse': float(mean_squared_error(y_holdout, holdout_pred) ** 0.5),
        'r2': float(r2_score(y_holdout, holdout_pred)),
    }
    (output_dir/'validation_metrics.json').write_text(json.dumps(metrics, indent=2))

    final_model = make_model()
    final_model.fit(train[FEATURES], train[TARGET])
    validation_pred = np.maximum(final_model.predict(validation[FEATURES]), 1.0)
    result = template.copy()
    pred_by_id = pd.Series(validation_pred, index=validation['load_id'].astype(str))
    result['predicted_rate'] = result['load_id'].astype(str).map(pred_by_id).astype(float)
    result.to_csv(output_dir/'validation_predictions.csv', index=False)

    december_features = make_december_features(december, train)
    december_out = december.copy()
    december_out['predicted_rate'] = np.maximum(final_model.predict(december_features[FEATURES]), 1.0)
    december_out.to_csv(output_dir/'december_chart_inputs.csv', index=False)
    print(json.dumps(metrics, indent=2))
    print(f'wrote {output_dir/"validation_predictions.csv"}')
    print(f'wrote {output_dir/"december_chart_inputs.csv"}')


if __name__ == '__main__':
    main()
