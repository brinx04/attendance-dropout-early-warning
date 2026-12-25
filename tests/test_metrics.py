import numpy as np
import polars as pl
from sklearn.metrics import average_precision_score, roc_auc_score

from early_warning.metrics import calibration, ranked, student_weights, weekly_ranking


def test_matches_sklearn_and_hand_counts():
    rng = np.random.default_rng(0)
    y, s = rng.random(500) < 0.2, rng.random(500)
    out = ranked(y, s, np.ones((1, 500)), 0.1)
    assert np.isclose(out["auprc"][0], average_precision_score(y, s))
    assert np.isclose(out["auc"][0], roc_auc_score(y, s))
    top = np.argsort(-s)[:50]
    assert out["flagged"][0] == 50 and out["caught"][0] == y[top].sum()


def test_weights_equal_repeating_rows():
    rng = np.random.default_rng(1)
    y, s, w = rng.random(200) < 0.3, rng.random(200), rng.integers(0, 4, 200)
    out = ranked(y, s, w[None, :].astype(float), 0.1)
    assert np.isclose(out["auprc"][0], average_precision_score(y, s, sample_weight=w), atol=0.02)
    assert np.isclose(out["auc"][0], roc_auc_score(y, s, sample_weight=w))


def test_resampling_moves_a_student_as_a_block():
    w = student_weights(np.array([5, 9, 5, 9, 5]), draws=20)
    assert (w[0] == 1).all()
    assert (w[:, 0] == w[:, 2]).all() and (w[:, 1] == w[:, 3]).all()


def test_ties_earn_nothing():
    """A constant score must not benefit from leavers being listed first."""
    n = 2000
    rows = pl.DataFrame(
        {"student": range(n), "week": [2] * n, "leaves_soon": [True] * 200 + [False] * 1800}
    )
    out = weekly_ranking(rows, {"constant": np.zeros(n)}, [2], draws=1)
    assert out["constant"]["precision"][0] < 0.2


def test_calibration_error():
    y = np.array([0, 0, 0, 1] * 100)
    ones = np.ones((1, 400))
    assert np.isclose(calibration(y, np.full(400, 0.25), ones)["ece"][0], 0)
    off = calibration(y, np.full(400, 0.50), ones)
    assert np.isclose(off["ece"][0], 0.25) and np.isclose(off["ratio"][0], 0.5)
