"""
End-to-end runner for the stock-return-prediction pipeline.

    python -m src.main --ticker AAPL

Writes metrics.json and three figures into outputs/.
"""

from __future__ import annotations
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .data_loader import load_prices
from .features import build_features
from .model import chronological_split, train_model
from .evaluate import (regression_metrics, baselines,
                       directional_accuracy, backtest)

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs"
FIG = OUT / "figures"
PALETTE = {"model": "#2563eb", "baseline": "#9ca3af", "bh": "#f59e0b"}


def main(ticker: str = "AAPL", seed: int = 42) -> dict:
    FIG.mkdir(parents=True, exist_ok=True)

    prices, source = load_prices(ticker=ticker, seed=seed)
    X, y = build_features(prices)
    X_tr, X_te, y_tr, y_te = chronological_split(X, y, test_frac=0.2)

    model, best_params, cv_rmse = train_model(X_tr, y_tr, seed=seed)
    pred = model.predict(X_te)

    model_metrics = regression_metrics(y_te.values, pred)
    base = baselines(y_tr, y_te)
    dir_acc = directional_accuracy(y_te.values, pred)
    bh_dir = float(np.mean(y_te.values > 0))  # always-long directional rate
    bt = backtest(y_te, pred, cost_bps=1.0)

    results = {
        "data_source": source,
        "ticker": ticker,
        "n_total": int(len(X)),
        "n_train": int(len(X_tr)),
        "n_test": int(len(X_te)),
        "test_period": [str(y_te.index[0].date()), str(y_te.index[-1].date())],
        "best_params": best_params,
        "cv_rmse": cv_rmse,
        "model": model_metrics,
        "baselines": base,
        "directional_accuracy": dir_acc,
        "always_long_directional_rate": bh_dir,
        "backtest": {k: v for k, v in bt.items() if not k.startswith("_")},
    }

    _plot_curves(y_te.index, bt, results)
    _plot_pred_scatter(y_te.values, pred, dir_acc)
    _plot_importance(model, X.columns)

    with open(OUT / "metrics.json", "w") as f:
        json.dump(results, f, indent=2)

    _print_summary(results)
    return results


def _plot_curves(idx, bt, res):
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(idx, bt["_strat_curve"], color=PALETTE["model"], lw=1.8,
            label=f"XGBoost long/flat (Sharpe {res['backtest']['strategy_sharpe']:.2f})")
    ax.plot(idx, bt["_bh_curve"], color=PALETTE["bh"], lw=1.8,
            label=f"Buy & hold (Sharpe {res['backtest']['buy_hold_sharpe']:.2f})")
    ax.set_title(f"Out-of-sample equity curve — {res['ticker']} ({res['data_source']})")
    ax.set_ylabel("Growth of 1 unit"); ax.legend(); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(FIG / "equity_curve.png", dpi=130); plt.close(fig)


def _plot_pred_scatter(y_true, pred, dir_acc):
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(y_true, pred, s=8, alpha=0.4, color=PALETTE["model"])
    ax.axhline(0, color="k", lw=0.6); ax.axvline(0, color="k", lw=0.6)
    ax.set_xlabel("Actual next-day return"); ax.set_ylabel("Predicted next-day return")
    ax.set_title(f"Predicted vs actual (directional acc = {dir_acc:.1%})")
    ax.grid(alpha=0.3); fig.tight_layout()
    fig.savefig(FIG / "pred_vs_actual.png", dpi=130); plt.close(fig)


def _plot_importance(model, cols):
    imp = pd.Series(model.feature_importances_, index=cols).sort_values().tail(15)
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh(imp.index, imp.values, color=PALETTE["model"])
    ax.set_title("Top feature importances (gain)"); ax.grid(alpha=0.3, axis="x")
    fig.tight_layout(); fig.savefig(FIG / "feature_importance.png", dpi=130); plt.close(fig)


def _print_summary(r):
    print("\n" + "=" * 64)
    print(f"  DATA SOURCE : {r['data_source']}   |   test {r['test_period'][0]} → {r['test_period'][1]}")
    print(f"  Train / Test rows: {r['n_train']} / {r['n_test']}")
    print("-" * 64)
    print(f"  Model      RMSE {r['model']['rmse']:.5f}   MAE {r['model']['mae']:.5f}")
    print(f"  Zero base  RMSE {r['baselines']['predict_zero']['rmse']:.5f}")
    print(f"  Persist.   RMSE {r['baselines']['persistence']['rmse']:.5f}")
    print(f"  Directional accuracy : {r['directional_accuracy']:.2%}  (always-long {r['always_long_directional_rate']:.2%})")
    print(f"  Backtest   strat {r['backtest']['strategy_total_return']:+.1%} "
          f"(Sharpe {r['backtest']['strategy_sharpe']:.2f})  vs  "
          f"B&H {r['backtest']['buy_hold_total_return']:+.1%} "
          f"(Sharpe {r['backtest']['buy_hold_sharpe']:.2f})")
    print("=" * 64 + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ticker", default="AAPL")
    ap.add_argument("--seed", type=int, default=42)
    main(**vars(ap.parse_args()))
