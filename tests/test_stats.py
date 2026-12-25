"""The placement test is exact, as Proposition 2 of the paper states.

Exactness means that when the real value is one more draw from the ensemble's distribution,
``P(p <= alpha) <= alpha`` for every alpha. That holds because the deviations are taken from the
mean of all K + 1 values, a symmetric function, so they are exchangeable under the null. The
tests below check this by simulation at a small K, where a variant that excludes the real value
from the mean is visibly anti-conservative, and also pin the floor and the tie convention.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from nullsplit.stats import ensemble_p  # noqa: E402


def _simulate(k: int, trials: int, seed: int, excluded_mean: bool = False) -> np.ndarray:
    rng = np.random.default_rng(seed)
    ps = np.empty(trials)
    for i in range(trials):
        draws = rng.standard_normal(k + 1)
        real, nulls = draws[0], draws[1:]
        if excluded_mean:
            mean = nulls.mean()
            ps[i] = (np.sum(np.abs(nulls - mean) >= abs(real - mean)) + 1) / (k + 1)
        else:
            ps[i] = ensemble_p(real, nulls)["p_value"]
    return ps


def test_the_placement_test_is_exact_under_the_null():
    """P(p <= alpha) <= alpha, checked at alpha = 1/(K+1), 2/(K+1), ... for K = 9."""
    k, trials = 9, 20_000
    ps = _simulate(k, trials, seed=0)
    for j in range(1, k + 1):
        alpha = j / (k + 1)
        rate = np.mean(ps <= alpha + 1e-12)
        # three binomial standard errors of slack, one-sided: never anti-conservative
        se = np.sqrt(alpha * (1 - alpha) / trials)
        assert rate <= alpha + 3 * se, f"alpha={alpha:.3f}: rejection rate {rate:.4f}"
    # and not needlessly conservative either: the p-value is uniform on its K+1 support
    assert abs(np.mean(ps <= 0.5 + 1e-12) - 0.5) < 0.02


def test_excluded_mean_statistic_over_rejects_at_small_k():
    """At K = 3 the excluded-mean statistic over-rejects at the floor; the pooled one does not."""
    k, trials = 3, 40_000
    old = _simulate(k, trials, seed=1, excluded_mean=True)
    new = _simulate(k, trials, seed=1, excluded_mean=False)
    floor = 1 / (k + 1)
    se = np.sqrt(floor * (1 - floor) / trials)
    assert np.mean(old <= floor + 1e-12) > floor + 3 * se, "the excluded-mean statistic should over-reject here"
    assert np.mean(new <= floor + 1e-12) <= floor + 3 * se


def test_floor_and_tie_conventions():
    r = ensemble_p(10.0, [0.0, 0.1, -0.1, 0.05])
    assert r["p_floor"] == 1 / 5 and r["p_at_floor"] and r["p_value"] == 1 / 5
    r = ensemble_p(0.0, [0.0, 0.0, 0.0])          # all tied: every deviation is equal
    assert r["p_value"] == 1.0
    r = ensemble_p(0.0, [1.0, -1.0], n_null=50)  # floor follows the declared n, value the data
    assert r["p_floor"] == 1 / 51 and r["p_value"] == 1.0
