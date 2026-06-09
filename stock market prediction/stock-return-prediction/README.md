# Stock Return Prediction with XGBoost

Predicting **next-day returns** for individual equities with a gradient-boosted
tree model — built deliberately to avoid the traps that make most "stock
prediction" projects fall apart under questioning.

> **The honest headline:** next-day returns are *barely* predictable. Across
> three real stocks the model's directional accuracy lands around a coin-flip
> (**50.4% / 54.4% / 49.0%** for AAPL / MSFT / AMZN), and its return-RMSE is no
> better than simply predicting zero. That small, inconsistent edge — reported
> honestly against proper baselines — *is the finding*, and it's exactly what
> market-efficiency theory predicts.

---

## Dataset (real market data)

Daily OHLCV from the public **Kaggle "S&P 500 stock data"** dataset
(`camnugent/sandp500`): every S&P 500 constituent, **2013-02-08 → 2018-02-07**.

- Source mirror used: `https://raw.githubusercontent.com/plotly/datasets/master/all_stocks_5yr.csv`
- The repo ships pre-extracted slices for three tickers in `data/` (`AAPL.csv`,
  `MSFT.csv`, `AMZN.csv`), **1,259 trading days each**, no missing values.
- For other tickers or fresher data, the loader will use `yfinance` if installed.

```python
# src/data_loader.py priority: cached real CSV  ->  yfinance  ->  synthetic (last resort)
```

---

## Why most stock-prediction projects are not credible

Search "stock prediction with XGBoost/LSTM" and you'll find notebooks claiming
95% accuracy or an RMSE of "0.39". Those are almost always artefacts of one of
three mistakes a sharp interviewer will probe for:

1. **Predicting price *levels* instead of returns.** Tomorrow's price is ~99%
   explained by today's. A model that essentially copies today's close gets a
   tiny RMSE and *zero* predictive value.
2. **Look-ahead leakage.** Shuffling time-series rows, scaling on the full
   dataset, or using future information inflates results that die in live use.
3. **No baseline.** A return RMSE is meaningless alone — daily returns are tiny,
   so "always predict 0" already scores well.

This project is structured so all three are impossible, and it reports the
metrics that actually matter.

---

## What this project does differently

| Decision | Why |
|---|---|
| **Target = next-day return**, not price | Honest, stationary target; kills the "copy today's price" illusion. |
| **Strict chronological split** + `TimeSeriesSplit` CV | Train is always earlier than test. No shuffling, ever. |
| **Trailing-only features** | Each feature passes "could I have known this at today's close?" |
| **Three naive baselines** (zero / mean / persistence) | The model is judged *relative* to them, not in a vacuum. |
| **Directional accuracy + cost-aware backtest** | What matters is the *sign* and risk-adjusted return, not squared error. |

---

## Results — real data, held-out test set (2017-02-23 → 2018-02-06, 241 days)

| Ticker | Model RMSE | Zero-baseline RMSE | Directional acc. | Backtest Sharpe | Buy&hold Sharpe |
|---|---|---|---|---|---|
| **AAPL** | 0.01232 | 0.01216 | 50.4% | 1.18 | 0.94 |
| **MSFT** | 0.01078 | 0.01061 | 54.4% | 2.94 | 2.13 |
| **AMZN** | 0.01506 | 0.01429 | 49.0% | 0.81 | 2.48 |

**How to read this honestly:**
- Directional accuracy scatters **around 50%** — MSFT looks good, AMZN is *below*
  a coin-flip. On ~241 test days a few points either side of 50% is well within
  sampling noise, so this is **not** evidence of a durable edge.
- The model's RMSE is *marginally worse than predicting zero* on every ticker.
  That's expected: returns are noise-dominated, and squared error is the wrong
  thing to optimise for if you care about direction or profit.
- The backtest "beats" buy-and-hold on AAPL/MSFT but **badly trails** it on AMZN
  (+10.7% vs the stock's +66.3% rally). A near-random timing model's biggest risk
  is sitting out the gains — which is exactly what happened to AMZN.

This is the credible story: **a rigorous pipeline applied to real data shows
daily returns are close to unpredictable.** Demonstrating that you understand and
measure this correctly is far more impressive than a fabricated 95% number.

### Figures (generated for AAPL by default)
- `outputs/figures/equity_curve.png` — strategy vs buy-and-hold, out-of-sample
- `outputs/figures/pred_vs_actual.png` — predicted vs realised returns
- `outputs/figures/feature_importance.png` — which signals the model leans on

---

## How to run

```bash
pip install -r requirements.txt

python -m src.main --ticker AAPL    # uses bundled real CSV
python -m src.main --ticker MSFT
python -m src.main --ticker AMZN

# Any other ticker -> pulled live via yfinance (needs internet):
python -m src.main --ticker NVDA
```

Outputs are written to `outputs/metrics.json` and `outputs/figures/`.

---

## Project structure

```
stock-return-prediction/
├── README.md
├── requirements.txt
├── data/                # real OHLCV CSVs (AAPL, MSFT, AMZN)
├── src/
│   ├── data_loader.py   # cached real CSV -> yfinance -> synthetic fallback
│   ├── features.py      # leakage-free feature engineering
│   ├── model.py         # XGBoost + TimeSeriesSplit hyperparameter search
│   ├── evaluate.py      # baselines, directional accuracy, backtest
│   └── main.py          # orchestration + plotting
└── outputs/
    ├── metrics.json
    └── figures/
```

## Features (all trailing / leakage-free)
Lagged daily returns (0–5 days), trailing realised volatility (5/10/20d),
trailing momentum (5/10/20d), price-to-moving-average ratios (10/20/50d),
RSI(14), intraday high-low range, volume change and volume-vs-20d-average, and
day-of-week.

---

## Honest limitations
- Five years (2013–2018) and a single fixed split. A walk-forward evaluation
  would be more robust.
- Single-asset, single-horizon; no portfolio construction or position sizing.
- Backtest is a simplified long/flat rule with flat per-trade costs (1 bp).
- **Not investment advice** — a methodology demonstration.

## What I'd do next
- Walk-forward retraining (rolling window) instead of one fixed split.
- Cross-sectional ranking across many stocks rather than single-name timing.
- Classify up/down with calibrated probabilities; size positions by confidence.
- Add market/sector factors and volatility-term-structure features.

---

*Built as a portfolio project to demonstrate rigorous, leakage-free time-series
ML and honest evaluation on real market data — the conclusion that daily returns
are hard to predict is a feature, not a bug.*
