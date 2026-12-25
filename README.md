# Wasserstein Market Regime Clustering

[![tests](https://github.com/mehul532/wasserstein-market-regime-clustering/actions/workflows/tests.yml/badge.svg)](https://github.com/mehul532/wasserstein-market-regime-clustering/actions/workflows/tests.yml)

**K-means on full return distributions, not just mean and volatility.**

This is a Python research-reproduction project for market regime clustering
with Wasserstein distance and optimal transport ideas. It downloads market
prices, converts rolling return windows into empirical probability
distributions, and clusters those full distributions with a custom Wasserstein
k-means implementation. It is compared with k-means and a Gaussian mixture on
moment features, and with k-means on volatility alone.

The main point: the Wasserstein model does **not** cluster only mean,
volatility, skew, or other summary features. Those summaries are used only by
the baselines. The primary model compares entire sorted return distributions.
On SPY the regimes it finds are still mainly low, medium, and high volatility:
almost all of the Wasserstein distance between the three centroids below comes
from their spread, very little from skew or tails.

## What This Repo Demonstrates

- A from-scratch 1D Wasserstein k-means implementation for empirical return
  distributions
- SPY regime clustering with price overlays, centroid quantile plots, and
  transition diagnostics
- A comparison with moment-feature KMeans, a Gaussian mixture, and volatility
  alone, on the same windows
- An illustrative walk-forward backtest path with explicit timing controls
- An installable package with unit tests covering the distance math, barycenters, rolling windows, clustering, baselines, the model comparison, price caching, evaluation, and backtest timing

## Research Background

The implementation is motivated by:

1. Blanka Horvath, Zacharia Issa, and Aitor Muguruza, *Clustering Market Regimes using the Wasserstein Distance*, 2021. [arXiv:2110.11848](https://arxiv.org/abs/2110.11848), [SSRN 3947905](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=3947905).
2. Yubo Zhuang, Xiaohui Chen, and Yun Yang, *Wasserstein K-means for clustering probability distributions*, NeurIPS 2022. [arXiv:2209.06975](https://arxiv.org/abs/2209.06975).
3. Related optimal transport methods for distributional time-series clustering

Traditional regime models often reduce each window to summary statistics such
as mean, volatility, skew, or drawdown. Those features are useful baselines, but
they discard distribution shape. Two windows can share similar volatility while
having very different downside tails, asymmetry, or quantile structure.

This repo keeps the full empirical distribution. A 63-day return window is not
converted into a scalar feature vector for the main model; it remains a set of
63 observed returns.

## Methodology

For a ticker such as SPY:

1. Download adjusted close prices.
2. Compute log returns.
3. Build overlapping rolling return windows.
4. Treat each window as an empirical distribution.
5. Compare windows using 1D Wasserstein distance.
6. Cluster windows with custom Wasserstein k-means.
7. Fit the baselines on the same windows and compare the labels.
8. Evaluate regimes with distance metrics, transition matrices, centroid
   quantile plots, price overlays, and an illustrative walk-forward backtest.

For equal-length 1D empirical distributions, the optimal transport matching is
simple: sort both samples and compare equal quantile ranks.

```python
W_2(x, y) = sqrt(mean((sort(x) - sort(y)) ** 2))
W_1(x, y) = mean(abs(sort(x) - sort(y)))
```

The Wasserstein barycenter is implemented as the average sorted quantile
function across all distributions assigned to a cluster (for `--p 1`, the
median at each quantile rank). Each centroid is therefore a sorted return
distribution, not a mean/variance vector.

## Project Layout

```text
notebooks/        # exploration, clustering, and backtest notebooks
reports/figures/  # small tracked sample figures for GitHub preview
scripts/          # reproducible experiment entry points
src/regime_ot/
  data.py          # download and cache adjusted close prices
  returns.py       # log/simple returns and cleaning
  windows.py       # rolling empirical distributions
  wasserstein.py   # 1D distance, pairwise matrix, barycenter
  wkmeans.py       # custom WassersteinKMeans
  baselines.py     # moment KMeans and GMM baselines
  comparison.py    # the four models side by side
  evaluation.py    # cluster stats, silhouettes, transitions
  plotting.py      # matplotlib regime diagnostics
  backtest.py      # illustrative walk-forward regime strategy
  cli.py           # command-line workflows
tests/             # unit tests for math, clustering, evaluation, backtest
```

## Quick Start

Python 3.11+ is the intended runtime.

```bash
conda env create -f environment.yml
conda activate regime-ot
pip install -e .
```

Run the primary SPY workflow:

```bash
python scripts/run_spy_experiment.py --ticker SPY --window 63 --clusters 3
```

This downloads/cache data under `data/raw/`, fits the Wasserstein model, writes
figures under `reports/figures/`, and prints clustering/backtest diagnostics.

## Usage

Download market data:

```bash
python -m regime_ot.cli download --tickers SPY QQQ TLT GLD --start 2000-01-01
```

Run the primary SPY Wasserstein clustering workflow:

```bash
python -m regime_ot.cli run-wkmeans --ticker SPY --window 63 --clusters 3
```

Run the script version:

```bash
python scripts/run_spy_experiment.py --ticker SPY --window 63 --clusters 3
```

If you prefer pip-only setup:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

The script uses full-sample Wasserstein clustering for exploratory regime plots
and silhouette diagnostics. Its printed backtest metrics use the stricter
walk-forward helper, which refits centroids only on windows available at each
decision date and shifts the position into the next return period.

Compare the model with its baselines and write `reports/model_comparison.md`:

```bash
python -m regime_ot.cli compare --ticker SPY
```

Run tests:

```bash
pytest
```

## Results And Outputs

The SPY experiment writes figures to `reports/figures/`, including:

- `reports/figures/SPY_regimes.png`: SPY price with regime-colored background spans
- `reports/figures/SPY_centroids.png`: Wasserstein centroid quantile functions
- `reports/figures/SPY_transitions.png`: regime transition matrix

Tracked sample figures are intentionally small PNG files suitable for GitHub
rendering. Raw downloaded data under `data/raw/` is ignored by Git.

Read the transition matrix with care: consecutive windows share 58 of their 63
days, so most of the persistence is mechanical. On simulated independent returns
with no regimes at all, the same code still puts about 0.9 on the diagonal,
against 0.94 to 0.98 for SPY.

![SPY price with Wasserstein regimes](reports/figures/SPY_regimes.png)

![Wasserstein centroid quantile functions](reports/figures/SPY_centroids.png)

The notebook `notebooks/02_wasserstein_regime_clustering.ipynb` runs k=2, k=3,
and k=4, compares silhouette scores, plots regimes over price, visualizes
centroid distributions, and lists the Wasserstein labels next to those of KMeans
on moment features.

## Does The Whole Distribution Help?

On 20 years of S&P 500 returns (1999 to 2018, 994 windows, three regimes), not
measurably:

| Model | Agreement with Wasserstein | Next-month volatility explained | Windows in most volatile regime |
| :--- | ---: | ---: | ---: |
| Wasserstein k-means | 1.00 | 37% | 2.5% |
| Moment k-means | 0.86 | 37% | 2.0% |
| Gaussian mixture | 0.36 | 35% | 10.5% |
| Volatility only | 0.86 | 40% | 4.0% |

Agreement is the adjusted Rand index: 1 means identical labels, 0 means chance.
Clustering on volatility alone gives nearly the same regimes (0.97 with two of
them, 0.96 with four), and those regimes say as much about the next month's
volatility. For this index, tails and skew add little that volatility does not
already carry. Both silhouette scores are in
[`reports/model_comparison.md`](reports/model_comparison.md).

The table uses the S&P 500 index because its history ships with the `arch`
package, so it can be rebuilt without Yahoo. With Yahoo, this gives the same
series:

```bash
python -m regime_ot.cli compare --ticker ^GSPC --start 1999-01-01 --end 2019-01-01
```

## Backtest Caveat

The backtest is illustrative, not predictive. Regime labels are unsupervised and
do not guarantee future returns. The stricter walk-forward helper fits
Wasserstein centroids only on historical windows available at each decision
date, identifies the high-risk centroid from historical centroid dispersion,
and shifts positions so labels can affect only subsequent returns. The printed
metrics leave out trading costs and a buy-and-hold comparison, and they include
roughly the first 360 trading days, which are spent in cash while the model waits
for 60 windows.

If you call `regime_strategy_backtest` with labels from a model fit on the full
sample, the position timing is shifted correctly, but the labels themselves are
still in-sample diagnostics rather than a fully out-of-sample signal.

This project is not investment advice.

## Limitations

- The first implementation focuses on single-asset SPY workflows.
- Multi-asset scripts are a lightweight extension, not a full cross-sectional
  allocation model.
- 1D Wasserstein distance is appropriate for univariate return windows; richer
  multivariate transport would require additional modeling choices.
- Clustering is unsupervised, so regime names such as "low risk" or "high risk"
  are interpretations based on diagnostics, not labels learned from future
  outcomes.
- Data quality depends on Yahoo Finance through `yfinance`.
- The implementation demonstrates the 1D equal-sample empirical case; it is not
  a full reproduction of every experiment, benchmark, or theorem in the papers.

## License

MIT. See [LICENSE](LICENSE).
