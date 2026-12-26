import numpy as np
import pytest

from regime_ot.wasserstein import wasserstein_1d, wasserstein_barycenter_1d
from regime_ot.wkmeans import WassersteinKMeans


def test_wasserstein_kmeans_separates_synthetic_distributions():
    rng = np.random.default_rng(7)
    low_risk = rng.normal(0.001, 0.005, size=(20, 30))
    high_risk = rng.normal(-0.002, 0.04, size=(20, 30))
    windows = np.vstack([low_risk, high_risk])

    model = WassersteinKMeans(
        n_clusters=2,
        random_state=42,
        n_init=5,
        max_iter=50,
    )
    labels = model.fit_predict(windows)

    low_majority = np.bincount(labels[:20]).argmax()
    high_majority = np.bincount(labels[20:]).argmax()
    assert low_majority != high_majority
    assert model.centroids_.shape == (2, 30)
    assert np.isfinite(model.inertia_)
    assert model.n_iter_ >= 1


def test_wasserstein_kmeans_predict_returns_labels_for_new_windows():
    windows = np.array(
        [
            [0.0, 0.0, 0.1],
            [0.01, 0.0, 0.09],
            [1.0, 1.1, 0.9],
            [1.05, 0.95, 1.0],
        ]
    )

    model = WassersteinKMeans(n_clusters=2, random_state=0, n_init=3).fit(windows)
    predictions = model.predict(windows[:2])

    assert predictions.shape == (2,)
    assert np.all((predictions >= 0) & (predictions < 2))
    assert np.array_equal(predictions, model.labels_[:2])
    assert model.predict(windows[2:]).tolist() == [1 - predictions[0]] * 2


def test_wasserstein_kmeans_rejects_too_many_clusters():
    model = WassersteinKMeans(n_clusters=3)

    with pytest.raises(ValueError, match="cannot exceed"):
        model.fit(np.array([[0.0, 1.0], [2.0, 3.0]]))


@pytest.mark.parametrize("p", [1, 2])
def test_centroid_minimizes_the_total_transport_cost(p):
    windows = np.random.default_rng(0).lognormal(sigma=1.0, size=(9, 40)) * 0.01
    quantiles = np.sort(windows, axis=1)

    model = WassersteinKMeans(n_clusters=1, p=p, n_init=1, random_state=0).fit(windows)

    def cost(center):
        return sum(wasserstein_1d(window, center, p=p) ** p for window in windows)

    best = min(cost(quantiles.mean(axis=0)), cost(np.median(quantiles, axis=0)))
    assert cost(model.centroids_[0]) == pytest.approx(best)
    assert model.inertia_ == pytest.approx(best)


def test_wasserstein_kmeans_rejects_orders_without_a_barycenter():
    with pytest.raises(ValueError, match="p must be 1 or 2"):
        WassersteinKMeans(p=1.5)


def _return_windows(seed, n_windows=600, size=30):
    """Daily-return windows whose volatility varies smoothly, around 1% a day."""
    rng = np.random.default_rng(seed)
    volatility = 0.01 * rng.lognormal(sigma=0.4, size=(n_windows, 1))
    return volatility * rng.standard_normal((n_windows, size))


def test_wasserstein_kmeans_stops_only_at_a_fixed_point():
    windows = _return_windows(seed=0)

    model = WassersteinKMeans(n_clusters=3, random_state=0, n_init=1).fit(windows)

    assert np.array_equal(model.labels_, model.predict(windows))
    for label in range(3):
        members = windows[model.labels_ == label]
        assert np.allclose(model.centroids_[label], wasserstein_barycenter_1d(members), atol=1e-12)
    distances = [wasserstein_1d(w, model.centroids_[k]) for w, k in zip(windows, model.labels_)]
    assert model.inertia_ == pytest.approx(np.sum(np.square(distances)), rel=1e-12)


def test_wasserstein_kmeans_finds_the_same_solution_from_every_seed():
    crisis = np.random.default_rng(103).normal(0.0, 0.05, size=(4, 30))
    windows = np.vstack([_return_windows(seed=0), crisis])

    fits = [WassersteinKMeans(n_clusters=3, random_state=seed).fit(windows) for seed in range(6)]

    inertias = [model.inertia_ for model in fits]
    assert max(inertias) == pytest.approx(min(inertias), rel=0.005)


def test_more_starts_never_give_a_worse_solution():
    windows = _return_windows(seed=3)

    first = WassersteinKMeans(n_clusters=5, random_state=0, n_init=1).fit(windows)
    best = WassersteinKMeans(n_clusters=5, random_state=0, n_init=8).fit(windows)

    assert best.inertia_ < first.inertia_
