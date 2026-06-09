"""
Honest evaluation of a return-prediction model.

A low RMSE on returns is meaningless on its own, because daily returns are tiny
and a model that always predicts ~0 already scores well. So we report metrics
ONLY relative to naive baselines, plus the things that actually matter for a
trading use case:

  * RMSE / MAE vs baselines  -> did we beat "predict zero" and "predict yesterday"?
  * Directional accuracy     -> how often did we get the SIGN of tomorrow right?
  * A simple long/flat backtest vs buy-and-hold (with transaction costs).
"""

from __future__ import annotations
import numpy as np
import pandas as pd


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    err = y_pred - y_true
    return {"rmse": float(np.sqrt(np.mean(err ** 2))),
            "mae": float(np.mean(np.abs(err)))}


def baselines(y_train: pd.Series, y_test: pd.Series) -> dict:
    """Naive predictors evaluated on the test set."""
    yt = y_test.values
    zero = np.zeros_like(yt)                       # predict no move
    mean = np.full_like(yt, y_train.mean())        # predict historical mean
    persist = y_test.shift(1).fillna(0).values     # predict yesterday's return
    return {
        "predict_zero": regression_metrics(yt, zero),
        "predict_train_mean": regression_metrics(yt, mean),
        "persistence": regression_metrics(yt, persist),
    }


def directional_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    mask = y_true != 0
    return float(np.mean(np.sign(y_pred[mask]) == np.sign(y_true[mask])))


def backtest(y_true: pd.Series, y_pred: np.ndarray, cost_bps: float = 1.0) -> dict:
    """
    Long when predicted return > 0, otherwise flat. Charge `cost_bps` basis
    points each time the position changes. Compare to buy-and-hold.
    """
    pos = (y_pred > 0).astype(int)
    turnover = np.abs(np.diff(np.r_[0, pos]))
    cost = turnover * (cost_bps / 1e4)
    strat_ret = pos * y_true.values - cost
    bh_ret = y_true.values

    def annualised_sharpe(r):
        sd = np.std(r)
        return float(np.mean(r) / sd * np.sqrt(252)) if sd > 0 else 0.0

    strat_curve = np.cumprod(1 + strat_ret)
    bh_curve = np.cumprod(1 + bh_ret)
    return {
        "strategy_total_return": float(strat_curve[-1] - 1),
        "buy_hold_total_return": float(bh_curve[-1] - 1),
        "strategy_sharpe": annualised_sharpe(strat_ret),
        "buy_hold_sharpe": annualised_sharpe(bh_ret),
        "n_trades": int(turnover.sum()),
        "_strat_curve": strat_curve,
        "_bh_curve": bh_curve,
    }
