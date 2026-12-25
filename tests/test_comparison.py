import numpy as np
import pandas as pd
import pytest

from regime_ot import cli
from regime_ot.comparison import compare_models, next_period_volatility


@pytest.fixture
def returns() -> pd.Series:
    """Four calm years, one volatile year, twice over."""
    rng = np.random.default_rng(0)
    daily_vol = np.repeat([0.005] * 4 + [0.03] + [0.005] * 4 + [0.03], 252)
    dates = pd.bdate_range("2000-01-03", periods=len(daily_vol))
    return pd.Series(rng.normal(0, daily_vol), index=dates)


def test_next_period_volatility_starts_the_day_after_the_window():
    returns = pd.Series([9.0, 0.01, 0.03, 9.0], index=pd.bdate_range("2020-01-06", periods=4))

    volatility = next_period_volatility(returns, returns.index[[0, 2]], horizon=2)

    assert volatility[0] == pytest.approx(np.sqrt(0.0002))
    assert np.isnan(volatility[1])  # only one return is left after the third day


def test_every_model_finds_an_obvious_volatile_regime(returns):
    table = compare_models(returns, n_clusters=2)

    assert list(table.index) == [
        "Wasserstein k-means",
        "Moment k-means",
        "Gaussian mixture",
        "Volatility only",
    ]
    assert table.loc["Wasserstein k-means", "agreement"] == 1.0
    assert (table["agreement"] > 0.7).all()
    assert table["volatile_share"].between(0.15, 0.3).all()
    assert table["next_vol_r2"].between(0.5, 1.0).all()


def test_compare_command_writes_its_own_report(monkeypatch, tmp_path, returns):
    monkeypatch.chdir(tmp_path)
    landing_page = tmp_path / "reports" / "summary.md"
    landing_page.parent.mkdir()
    landing_page.write_text("landing page")
    (100 * np.exp(returns.cumsum())).rename("SPY").to_csv(tmp_path / "prices.csv")

    cli.main(["compare", "--ticker", "SPY", "--cache", "prices.csv", "--clusters", "2"])

    report = (tmp_path / "reports" / "model_comparison.md").read_text()
    assert "| Gaussian mixture |" in report
    assert landing_page.read_text() == "landing page"
