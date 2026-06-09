"""
Data loading for the stock-return-prediction pipeline.

Source priority (real data first):
  1. A cached real CSV in data/<TICKER>.csv  -> default, fully reproducible offline.
  2. yfinance download                        -> for fresh data / other tickers.
  3. (last resort) a synthetic series         -> only if nothing else is available,
                                                 emitted with a loud warning.

The shipped CSVs (AAPL, MSFT, AMZN) are slices of the public Kaggle
"S&P 500 stock data" dataset (camnugent/sandp500): daily OHLCV for every
S&P 500 constituent from 2013-02-08 to 2018-02-07. See README for the source URL.
"""

from __future__ import annotations
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def load_prices(ticker: str = "AAPL",
                start: str = "2013-01-01",
                end: str = "2018-12-31",
                seed: int = 42) -> tuple[pd.DataFrame, str]:
    """Return (OHLCV DataFrame indexed by date, source_label)."""
    # 1) Cached real CSV (preferred)
    csv_path = DATA_DIR / f"{ticker}.csv"
    if csv_path.exists():
        df = pd.read_csv(csv_path, parse_dates=["Date"]).set_index("Date").sort_index()
        df = df[["Open", "High", "Low", "Close", "Volume"]].dropna()
        return df, f"cached_csv:{ticker} (Kaggle S&P500 daily)"

    # 2) Live download via yfinance
    try:
        import yfinance as yf  # noqa
        df = yf.download(ticker, start=start, end=end, progress=False, auto_adjust=True)
        if df is not None and len(df) > 250:
            df = df.rename(columns=str.title)[["Open", "High", "Low", "Close", "Volume"]]
            df.index.name = "Date"
            return df.dropna(), f"yfinance:{ticker}"
    except Exception:
        pass

    # 3) Synthetic last resort
    warnings.warn(
        f"No cached CSV for '{ticker}' and yfinance unavailable; "
        "falling back to SYNTHETIC data. Results are not from real markets.",
        RuntimeWarning,
    )
    return _synthetic_prices(start, end, seed), "synthetic"


def _synthetic_prices(start: str, end: str, seed: int) -> pd.DataFrame:
    """GBM with GARCH-like volatility clustering (fallback only)."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start=start, end=end)
    n = len(dates)
    omega, alpha, beta = 1e-6, 0.08, 0.90
    sigma2 = np.empty(n); eps = np.empty(n)
    sigma2[0] = omega / (1 - alpha - beta)
    eps[0] = rng.normal(0.0, np.sqrt(sigma2[0]))
    for t in range(1, n):
        sigma2[t] = omega + alpha * eps[t - 1] ** 2 + beta * sigma2[t - 1]
        eps[t] = rng.normal(0.0, np.sqrt(sigma2[t]))
    mu, vol_hi = 0.0003, np.median(sigma2)
    rets = np.empty(n); rets[0] = mu + eps[0]; rets[1] = mu + eps[1]
    for t in range(2, n):
        regime = -1.0 if sigma2[t] > 1.4 * vol_hi else 1.0
        rets[t] = mu + regime * (0.18 * rets[t - 1] + 0.08 * rets[t - 2]) + eps[t]
    close = 100 * np.exp(np.cumsum(rets))
    intraday = np.abs(rng.normal(0, np.sqrt(sigma2)))
    return pd.DataFrame(
        {"Open": np.r_[close[0], close[:-1]] * (1 + rng.normal(0, 0.002, n)),
         "High": close * (1 + intraday), "Low": close * (1 - intraday),
         "Close": close, "Volume": rng.lognormal(15, 0.4, n) * (1 + 5 * np.sqrt(sigma2))},
        index=pd.Index(dates, name="Date"),
    )
