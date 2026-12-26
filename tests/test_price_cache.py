"""A cached download must never stand in for a request with other dates or tickers."""

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from regime_ot import cli

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def requests(monkeypatch):
    """Record what is asked of Yahoo and answer with synthetic prices."""
    seen = []

    def download_prices(tickers, start, end=None):
        seen.append((tuple(tickers), start, end))
        dates = pd.bdate_range(start, end or "2020-12-31")
        steps = np.random.default_rng(0).normal(0.0, 0.01, (len(dates), len(tickers)))
        return pd.DataFrame(100 * np.exp(steps.cumsum(axis=0)), index=dates, columns=list(tickers))

    monkeypatch.setattr("regime_ot.data.download_prices", download_prices)
    return seen


def test_cli_downloads_again_when_the_dates_change(monkeypatch, tmp_path, requests):
    monkeypatch.chdir(tmp_path)

    def load(*dates):
        return cli._load_or_download_prices(
            cli._build_parser().parse_args(["run-wkmeans", "--ticker", "SPY", *dates])
        )

    load()
    short = load("--start", "2018-01-01", "--end", "2019-12-31")
    load("--start", "2018-01-01", "--end", "2019-12-31")

    assert (short.index[0].year, short.index[-1].year) == (2018, 2019)
    assert len(requests) == 2


@pytest.mark.parametrize(
    ("script", "other_request"),
    [
        ("run_spy_experiment", ["--start", "2019-01-01"]),
        ("run_multi_asset_experiment", ["--start", "2019-01-01", "--tickers", "IWM"]),
    ],
)
def test_scripts_download_again_when_the_request_changes(
    monkeypatch, tmp_path, requests, script, other_request
):
    spec = importlib.util.spec_from_file_location(script, ROOT / "scripts" / f"{script}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "REPO_ROOT", tmp_path)
    monkeypatch.setattr("matplotlib.figure.Figure.savefig", lambda *args, **kwargs: None)

    for request in (["--start", "2018-06-01"], other_request):
        monkeypatch.setattr(sys, "argv", [script, "--window", "21", *request])
        module.main()

    assert [start for _, start, _ in requests] == ["2018-06-01", "2019-01-01"]
