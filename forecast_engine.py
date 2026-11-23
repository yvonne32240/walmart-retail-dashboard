"""Leakage-safe, 28-day direct sales-only forecasting for a reusable prototype.

This is a DEPLOYMENT PROTOTYPE, not a reproduction of the M5 Step 2 all-feature model.
Only historical sales available at cutoff are used to build the future feature rows.
"""
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor

HORIZON = 28
LAGS = (28, 35, 42, 49, 56, 364)
WINDOWS = (7, 28, 56, 112)
REQUIRED = ('date', 'store_id', 'cat_id', 'units_sold')
FEATURES = ['store_code', 'cat_code', 'state_code'] + [f'lag_{x}' for x in LAGS] + [f'roll_mean_{x}' for x in WINDOWS] + ['roll_std_28']


def validate_sales(source: pd.DataFrame) -> pd.DataFrame:
    missing = sorted(set(REQUIRED) - set(source.columns))
    if missing:
        raise ValueError(f'Missing columns: {", ".join(missing)}')
    df = source[list(REQUIRED)].copy()
    df['date'] = pd.to_datetime(df['date'], errors='coerce').dt.normalize()
    df['units_sold'] = pd.to_numeric(df['units_sold'], errors='coerce')
    if df[['date','store_id','cat_id','units_sold']].isna().any().any():
        raise ValueError('Required columns contain missing or invalid values.')
    if (df['units_sold'] < 0).any():
        raise ValueError('Sales must be nonnegative.')
    df['store_id'] = df['store_id'].astype(str).str.strip()
    df['cat_id'] = df['cat_id'].astype(str).str.strip()
    if (df[['store_id','cat_id']] == '').any().any():
        raise ValueError('Store and category IDs cannot be blank.')
    if df.duplicated(['date','store_id','cat_id']).any():
        raise ValueError('Duplicate store/category/date records found. Aggregate or remove duplicates first.')
    df = df.sort_values(['store_id','cat_id','date']).reset_index(drop=True)
    latest = df['date'].max()
    earliest = df['date'].min()
    expected = pd.date_range(earliest, latest, freq='D')
    for (store, cat), group in df.groupby(['store_id','cat_id'], sort=False):
        if len(group) != len(expected) or not group['date'].reset_index(drop=True).equals(pd.Series(expected)):
            raise ValueError(f'Incomplete date coverage for {store} / {cat}. Each series must contain all dates from {earliest.date()} to {latest.date()}.')
    if len(expected) < 500:
        raise ValueError(f'Need at least 500 consecutive days of history; received {len(expected)}. This leaves enough rows after the 364-day lag.')
    return df


def make_features(history: pd.DataFrame):
    """Append 28 empty future days; lag features never use future actual sales."""
    cutoff = history['date'].max()
    ids = history[['store_id','cat_id']].drop_duplicates()
    dates = pd.date_range(cutoff + pd.Timedelta(days=1), periods=HORIZON)
    future = ids.merge(pd.DataFrame({'date': dates}), how='cross')
    future['units_sold'] = np.nan
    future['is_future'] = True
    past = history.copy()
    past['is_future'] = False
    df = pd.concat([past, future], ignore_index=True).sort_values(['store_id','cat_id','date']).reset_index(drop=True)
    # Stable ID mapping derived from this uploaded dataset (not the original M5 encoding).
    df['store_code'] = pd.Categorical(df['store_id']).codes
    df['cat_code'] = pd.Categorical(df['cat_id']).codes
    df['state_code'] = pd.Categorical(df['store_id'].str.split('_').str[0]).codes
    grouped = df.groupby(['store_id','cat_id'], sort=False)['units_sold']
    for lag in LAGS:
        df[f'lag_{lag}'] = grouped.shift(lag)
    shifted = grouped.shift(HORIZON)
    for w in WINDOWS:
        df[f'roll_mean_{w}'] = shifted.groupby([df['store_id'],df['cat_id']]).transform(lambda s: s.rolling(w).mean())
    df['roll_std_28'] = shifted.groupby([df['store_id'],df['cat_id']]).transform(lambda s: s.rolling(28).std())
    return df, cutoff


def forecast_next_28(source: pd.DataFrame):
    history = validate_sales(source)
    features, cutoff = make_features(history)
    train = features.loc[~features['is_future']].dropna(subset=FEATURES + ['units_sold']).copy()
    future = features.loc[features['is_future']].copy()
    if len(train) < 100:
        raise ValueError('Not enough training examples after creating historical features.')
    if future[FEATURES].isna().any().any():
        raise ValueError('Cannot construct future features from the uploaded history.')
    model = LGBMRegressor(objective='regression', n_estimators=1500, learning_rate=0.02,
                          num_leaves=63, random_state=42, verbosity=-1, n_jobs=2)
    model.fit(train[FEATURES], train['units_sold'])
    output = future[['date','store_id','cat_id']].copy()
    output['forecast_units'] = np.clip(model.predict(future[FEATURES]), 0, None)
    output['forecast_cutoff'] = cutoff.date().isoformat()
    return output.reset_index(drop=True), {'cutoff': cutoff.date().isoformat(), 'training_rows': len(train), 'series': len(output)//HORIZON, 'feature_set':'sales_only', 'horizon_days': HORIZON}


def validate_recent_28(source: pd.DataFrame):
    """Out-of-sample holdout of the most recent 28 actual days, without leakage."""
    history = validate_sales(source)
    last_date = history['date'].max()
    cutoff = last_date - pd.Timedelta(days=HORIZON)
    earlier = history.loc[history['date'] <= cutoff].copy()
    if earlier['date'].nunique() < 500:
        raise ValueError('Model validation requires at least 528 consecutive days of history (500 for training plus 28 held out).')
    predictions, info = forecast_next_28(earlier)
    actual = history.loc[history['date'] > cutoff, ['date','store_id','cat_id','units_sold']].copy()
    merged = predictions.merge(actual, on=['date','store_id','cat_id'], how='inner', validate='one_to_one')
    if len(merged) != len(predictions):
        raise ValueError('Holdout predictions and actual sales do not match.')
    merged = merged.rename(columns={'units_sold':'actual_units'})
    error = merged['forecast_units'] - merged['actual_units']
    actual_total = merged['actual_units'].abs().sum()
    metrics = {
        'wape_pct': float(100 * error.abs().sum() / actual_total) if actual_total > 0 else None,
        'mae': float(error.abs().mean()),
        'forecast_bias_units': float(error.mean()),
        'cutoff': cutoff.date().isoformat(),
        'holdout_start': (cutoff + pd.Timedelta(days=1)).date().isoformat(),
        'holdout_end': last_date.date().isoformat(),
        'holdout_rows': len(merged),
    }
    return merged.reset_index(drop=True), metrics
