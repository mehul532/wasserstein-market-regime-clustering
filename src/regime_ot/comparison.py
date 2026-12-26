"""Compare the Wasserstein regimes with those of simpler models."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.preprocessing import StandardScaler

from regime_ot.baselines import extract_moment_features, run_gmm, run_standard_kmeans
from regime_ot.evaluation import silhouette_from_distance_matrix
from regime_ot.wasserstein import pairwise_wasserstein_distance
from regime_ot.windows import make_rolling_windows
from regime_ot.wkmeans import WassersteinKMeans


def next_period_volatility(returns: pd.Series, dates: pd.Index, horizon: int = 21) -> np.ndarray:
    """Daily volatility over the ``horizon`` returns after each date, NaN where fewer remain."""
    values = returns.to_numpy(dtype=float)
    starts = returns.index.searchsorted(dates, side="right")
    return np.array(
        [
            np.std(values[start : start + horizon], ddof=1)
            if start + horizon <= len(values)
            else np.nan
            for start in starts
        ]
    )


def _share_explained(labels: np.ndarray, target: np.ndarray) -> float:
    """R-squared of a target on the regime labels alone."""
    known = np.isfinite(target)
    frame = pd.DataFrame({"label": labels[known], "target": target[known]})
    residual = frame["target"] - frame.groupby("label")["target"].transform("mean")
    total = frame["target"] - frame["target"].mean()
    return float(1.0 - (residual**2).sum() / (total**2).sum())


def compare_models(
    returns: pd.Series,
    n_clusters: int = 3,
    window: int = 63,
    step: int = 5,
    horizon: int = 21,
) -> pd.DataFrame:
    """Fit every model on the same windows and score them side by side.

    ``agreement`` is the adjusted Rand index against the Wasserstein labels (1 is
    identical, 0 is chance). Each silhouette favours the model that optimises it,
    so ``next_vol_r2`` adds a measure that none of them was fitted to: the share of
    the next ``horizon`` days' log volatility that the label explains.
    """
    returns = returns.dropna()
    windows, dates = make_rolling_windows(returns, window_size=window, step=step)
    features = extract_moment_features(windows)
    window_vol = windows.std(axis=1)
    labels = {
        "Wasserstein k-means": WassersteinKMeans(n_clusters, random_state=42).fit(windows).labels_,
        "Moment k-means": run_standard_kmeans(features, n_clusters)["labels"],
        "Gaussian mixture": run_gmm(features, n_clusters)["labels"],
        "Volatility only": KMeans(n_clusters, n_init=10, random_state=42).fit_predict(
            window_vol.reshape(-1, 1)
        ),
    }

    distances = pairwise_wasserstein_distance(windows)
    scaled_features = StandardScaler().fit_transform(features)
    next_vol = np.log(next_period_volatility(returns, dates, horizon))
    rows = {}
    for name, model_labels in labels.items():
        most_volatile = max(
            np.unique(model_labels), key=lambda label: window_vol[model_labels == label].mean()
        )
        rows[name] = {
            "agreement": adjusted_rand_score(labels["Wasserstein k-means"], model_labels),
            "silhouette_wasserstein": silhouette_from_distance_matrix(distances, model_labels),
            "silhouette_moments": silhouette_score(scaled_features, model_labels),
            "next_vol_r2": _share_explained(model_labels, next_vol),
            "volatile_share": np.mean(model_labels == most_volatile),
        }
    return pd.DataFrame.from_dict(rows, orient="index")


def comparison_to_markdown(table: pd.DataFrame, title: str) -> str:
    """Format the comparison as a Markdown page."""
    lines = [
        f"# {title}",
        "",
        "| Model | Agreement with Wasserstein | Silhouette, Wasserstein distance "
        "| Silhouette, moment space | Next-month volatility explained | Windows in most volatile regime |",
        "| :--- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, row in table.iterrows():
        lines.append(
            f"| {name} | {row['agreement']:.2f} | {row['silhouette_wasserstein']:.2f} "
            f"| {row['silhouette_moments']:.2f} | {row['next_vol_r2']:.0%} | {row['volatile_share']:.1%} |"
        )
    lines += [
        "",
        "Agreement is the adjusted Rand index: 1 means identical labels, 0 means chance. Each",
        "silhouette favours the model that optimises it. The volatility column is the share of the",
        "variance of the next 21 days' log volatility that the label explains, which no model was",
        "fitted to. The labels use the whole sample, so this describes the past and is no forecast test.",
    ]
    return "\n".join(lines) + "\n"
