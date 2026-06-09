"""
Feature engineering for next-day return prediction.

LEAKAGE IS THE #1 KILLER OF STOCK ML PROJECTS, so the contract here is strict:

  * The TARGET is next-day return:  y_t = (Close_{t+1} - Close_t) / Close_t
    i.e. standing at the close of day t, we predict day t+1's return.

  * Every FEATURE is computed using only information available *at the close
    of day t* — lagged returns, trailing rolling windows, etc. Rolling windows
    in pandas are trailing by default (they end at the current row), and the
    current row's close is known at the close, so no future information leaks.

  * We drop the final row (its target is unknown) and any warm-up rows with NaNs.

If you can defend each column against the question "could you have known this
at the close of day t?", the pipeline is clean.
"""

from __future__ import annotations
import numpy as np
import pandas as pd


def _rsi(close: pd.Series, window: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0).rolling(window).mean()
    loss = (-delta.clip(upper=0)).rolling(window).mean()
    rs = gain / loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


def build_features(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Return (X features, y next-day return) aligned and leakage-free."""
    out = pd.DataFrame(index=df.index)
    close, volume = df["Close"], df["Volume"]
    ret = close.pct_change()

    # Lagged daily returns (today's and the previous few days')
    for lag in range(0, 6):
        out[f"ret_lag{lag}"] = ret.shift(lag)

    # Trailing realised volatility
    for w in (5, 10, 20):
        out[f"vol_{w}"] = ret.rolling(w).std()

    # Trailing momentum (cumulative return over the window)
    for w in (5, 10, 20):
        out[f"mom_{w}"] = close.pct_change(w)

    # Price relative to its own moving average (mean-reversion / trend signal)
    for w in (10, 20, 50):
        out[f"sma_ratio_{w}"] = close / close.rolling(w).mean() - 1

    # Momentum oscillator
    out["rsi_14"] = _rsi(close, 14)

    # High-Low range (intraday volatility proxy), scaled by close
    out["hl_range"] = (df["High"] - df["Low"]) / close

    # Volume signals
    out["vol_chg"] = volume.pct_change()
    out["vol_ratio_20"] = volume / volume.rolling(20).mean()

    # Calendar effect
    out["dow"] = df.index.dayofweek

    # TARGET: next-day return (shift -1 brings tomorrow's return onto today's row)
    y = ret.shift(-1)
    y.name = "target_next_ret"

    data = out.join(y).dropna()  # drops warm-up rows AND the final (target-less) row
    return data.drop(columns="target_next_ret"), data["target_next_ret"]
