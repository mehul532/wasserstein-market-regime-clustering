import numpy as np
import pytest

from regime_ot.baselines import extract_moment_features, run_gmm, run_standard_kmeans


def test_moment_features_match_hand_calculation():
    features = extract_moment_features(np.array([[-0.02, 0.0, 0.01, 0.05]])).iloc[0]

    assert features["mean"] == pytest.approx(0.01)
    assert features["std"] == pytest.approx(np.sqrt((9 + 1 + 0 + 16) / 3) * 0.01)
    assert (features["min"], features["max"]) == (-0.02, 0.05)


@pytest.mark.parametrize("run_baseline", [run_standard_kmeans, run_gmm])
def test_baselines_separate_calm_from_volatile_windows(run_baseline):
    rng = np.random.default_rng(0)
    windows = np.vstack([rng.normal(0, 0.005, (30, 63)), rng.normal(0, 0.03, (30, 63))])

    labels = run_baseline(extract_moment_features(windows), n_clusters=2)["labels"]

    assert set(labels[:30]) != set(labels[30:])
    assert len(set(labels[:30])) == len(set(labels[30:])) == 1
