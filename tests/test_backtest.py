import numpy as np
import pandas as pd
import pytest

from regime_ot.backtest import (
    performance_metrics,
    regime_strategy_backtest,
    walk_forward_regime_strategy_backtest,
)
from regime_ot.windows import make_rolling_windows


def test_regime_strategy_backtest_shifts_position_after_label():
    dates = pd.date_range("2020-01-01", periods=5, freq="D")
    prices = pd.Series([100.0, 101.0, 102.0, 103.0, 104.0], index=dates)
    label_dates = dates[1:]
    labels = np.array([0, 1, 1, 0])

    results, metrics = regime_strategy_backtest(
        prices,
        labels,
        label_dates,
        high_risk_regime=1,
    )

    assert results.loc[dates[2], "raw_position"] == 0.0
    assert results.loc[dates[2], "position"] == 1.0
    assert results.loc[dates[3], "position"] == 0.0
    assert metrics["turnover"] > 0.0


def test_performance_metrics_returns_expected_keys():
    equity = pd.Series([1.0, 1.01, 1.02, 1.01])

    metrics = performance_metrics(equity)

    assert set(metrics) == {
        "CAGR",
        "annual_volatility",
        "sharpe",
        "max_drawdown",
        "turnover",
    }
    assert metrics["max_drawdown"] < 0.0


def test_walk_forward_backtest_shifts_online_position():
    dates = pd.date_range("2020-01-01", periods=8, freq="D")
    prices = pd.Series([100.0, 101.0, 100.5, 102.0, 101.0, 103.0, 104.0, 103.5], index=dates)
    windows = np.array(
        [
            [0.001, 0.002, 0.001],
            [0.002, 0.001, 0.003],
            [-0.04, 0.05, -0.03],
            [-0.03, 0.04, -0.02],
            [0.001, 0.002, 0.000],
            [-0.05, 0.04, -0.04],
        ]
    )
    window_dates = dates[2:]

    results, metrics = walk_forward_regime_strategy_backtest(
        prices,
        windows,
        window_dates,
        n_clusters=2,
        min_train_windows=3,
        refit_every=1,
        n_init=2,
        random_state=0,
    )

    shifted_raw = results["raw_position"].shift(1).fillna(0.0)
    assert np.allclose(results["position"], shifted_raw)
    assert "online_label" in results
    assert np.isfinite(metrics["CAGR"])


def _calm_then_crisis():
    """120 calm days, then 60 days with ten times the volatility."""
    volatility = np.r_[np.full(120, 0.004), np.full(60, 0.04)]
    returns = volatility * np.random.default_rng(0).standard_normal(180)
    prices = 100 * (1 + pd.Series(returns, index=pd.bdate_range("2020-01-01", periods=180))).cumprod()
    windows, dates = make_rolling_windows(prices.pct_change().dropna(), window_size=20, step=5)
    return prices, windows, dates


def _walk_forward(prices, windows, dates):
    return walk_forward_regime_strategy_backtest(
        prices, windows, dates, n_clusters=2, min_train_windows=5, refit_every=5, random_state=0
    )[0]


def test_walk_forward_ignores_everything_after_the_decision_date():
    prices, windows, dates = _calm_then_crisis()
    known = 15
    changed = windows.copy()
    changed[known:] *= 5

    before = _walk_forward(prices, windows, dates).loc[: dates[known - 1]]
    after = _walk_forward(prices, changed, dates).loc[: dates[known - 1]]

    pd.testing.assert_frame_equal(before, after)
    assert before["online_label"].notna().any()


def test_walk_forward_is_in_cash_during_the_crisis():
    prices, windows, dates = _calm_then_crisis()

    position = _walk_forward(prices, windows, dates)["position"]

    assert position.iloc[-20:].tolist() == [0.0] * 20


def test_performance_metrics_are_annualized():
    equity = pd.Series([1.02, 1.0] * 126).cumprod()

    metrics = performance_metrics(equity)

    returns = equity.pct_change().fillna(0.0)
    assert metrics["annual_volatility"] == pytest.approx(returns.std() * 252**0.5)
    assert metrics["sharpe"] == pytest.approx(returns.mean() / returns.std() * 252**0.5)
