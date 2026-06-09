"""
XGBoost training with time-series-aware validation.

Two rules that separate a credible financial-ML pipeline from a leaky one:
  1. NEVER shuffle. The train set is strictly earlier in time than the test set.
  2. Hyperparameter search uses TimeSeriesSplit (expanding window), never k-fold.
"""

from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.model_selection import TimeSeriesSplit
from xgboost import XGBRegressor


def chronological_split(X: pd.DataFrame, y: pd.Series, test_frac: float = 0.2):
    """Final `test_frac` of the timeline becomes the out-of-sample test set."""
    n_test = int(len(X) * test_frac)
    split = len(X) - n_test
    return (X.iloc[:split], X.iloc[split:],
            y.iloc[:split], y.iloc[split:])


def train_model(X_train: pd.DataFrame, y_train: pd.Series, seed: int = 42):
    """Light hyperparameter search over a small grid using expanding-window CV."""
    tscv = TimeSeriesSplit(n_splits=5)
    grid = [
        dict(n_estimators=200, max_depth=3, learning_rate=0.03, subsample=0.8),
        dict(n_estimators=300, max_depth=4, learning_rate=0.02, subsample=0.8),
        dict(n_estimators=400, max_depth=3, learning_rate=0.02, subsample=0.7),
    ]
    common = dict(
        objective="reg:squarederror",
        colsample_bytree=0.8,
        reg_lambda=2.0,
        min_child_weight=5,
        random_state=seed,
        n_jobs=-1,
    )

    best_params, best_score = None, np.inf
    for params in grid:
        fold_rmse = []
        for tr, va in tscv.split(X_train):
            m = XGBRegressor(**common, **params)
            m.fit(X_train.iloc[tr], y_train.iloc[tr])
            pred = m.predict(X_train.iloc[va])
            fold_rmse.append(np.sqrt(np.mean((pred - y_train.iloc[va].values) ** 2)))
        score = float(np.mean(fold_rmse))
        if score < best_score:
            best_score, best_params = score, params

    model = XGBRegressor(**common, **best_params)
    model.fit(X_train, y_train)
    return model, best_params, best_score
