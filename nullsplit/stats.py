"""Inference for the three comparisons, each of which needs its own test.

The naive comparison puts one fixed structure against an ensemble, so its p-value has a
floor of 1/(n+1): at n=200 a reported 0.005 means that no null exceeded the real value, not a
measured 0.005. The wiring comparison puts two samples against each other (K weight-rule
draws on the real topology against n null draws), so it uses every draw and its floor is
1/(n_perm+1). Using the first test for the wiring comparison would discard the K draws.

The third test is for the weight-placement term. A ``delta_omega`` has no scale on its own.
The real structure is a single draw, so even a mask with no placement structure lies one or
two z from its matched mean. On random pruning masks this scatter reaches 1.8 z, larger than
many placement terms of interest. The K matched draws are the weight rule's ensemble on the
real topology, so :func:`ensemble_p` against them tests the condition under which
``delta_omega`` vanishes, namely that the empirical placement is a typical draw from the rule.
"""
from __future__ import annotations

import numpy as np

__all__ = [
    "ensemble_p",
    "two_sample_perm_p",
    "required_draws",
]


def ensemble_p(real: float, nulls, n_null: int | None = None) -> dict:
    """Exact two-sided Monte Carlo p for one fixed value against an ensemble.

    The statistic is the absolute deviation from the mean of all ``len(nulls) + 1`` values,
    the real one included. Under the null that the real value is one more draw from the same
    distribution, the ``K + 1`` values are exchangeable, hence so are their deviations from a
    symmetric function of them, and ``P(p <= alpha) <= alpha`` holds exactly for every alpha.
    Taking the mean over the ``K`` ensemble values alone breaks that symmetry by an ``O(1/K)``
    term and makes the test exact only in the limit. At ``K = 50`` the two versions differ in
    the third decimal of the p-value, and both have the floor ``1 / (K + 1)``.

    Returns the p-value together with its floor and a flag for whether it is sitting on
    that floor, because the two are indistinguishable from the number alone.
    """
    nulls = np.asarray(nulls, dtype=float)
    n = len(nulls) if n_null is None else int(n_null)
    mean = float((nulls.sum() + real) / (len(nulls) + 1))
    p = float((np.sum(np.abs(nulls - mean) >= abs(real - mean)) + 1) / (len(nulls) + 1))
    floor = 1.0 / (n + 1)
    return {
        "p_value": p,
        "p_floor": floor,
        "p_at_floor": bool(abs(p - floor) < 1e-12),
    }


def two_sample_perm_p(a, b, n_perm: int = 20_000, seed: int = 0) -> float:
    """Two-sided permutation p for a difference in means between two samples.

    For the wiring comparison the two samples are not exchangeable: the K weight-rule draws
    share the real topology, while each of the n null draws has its own. The permutation
    distribution treats every draw as independent, so it leaves out the between-topology
    variance that the matched draws share, and the p-value is optimistic.
    :func:`nullsplit.variance.decompose_variance` measures that component. On connectomes it is
    under half a percent of the degree-preserving ensemble's variance and about four percent of
    the annealed one. In the pruning-mask families the null draws differ in mask position while
    the matched draws share the real mask. Treat ``p_wiring`` as a screen, and report
    ``z_wiring`` with its Monte-Carlo standard error.
    """
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    na = len(a)
    pool = np.concatenate([a, b])
    obs = abs(a.mean() - b.mean())
    rng = np.random.default_rng(seed)
    idx = np.argsort(rng.random((n_perm, len(pool))), axis=1)
    perm = pool[idx]
    diffs = np.abs(perm[:, :na].mean(axis=1) - perm[:, na:].mean(axis=1))
    return float((np.sum(diffs >= obs) + 1) / (n_perm + 1))


def required_draws(draw_sd_over_sigma: float, resolution: float) -> int:
    """How many weight-rule draws K are needed to resolve a wiring term of a given size.

    The matched side is a mean over K draws, so its Monte-Carlo standard error in z units
    is ``SD_omega(s) / (sigma * sqrt(K))``. Requiring that error to be at most
    ``resolution`` z units gives

        K >= (draw_sd_over_sigma / resolution) ** 2

    On connectomes ``draw_sd_over_sigma`` is about 1, so resolving a wiring term to a
    tenth of a z unit needs K = 100, and K = 1 carries a full z unit of noise.

    Parameters
    ----------
    draw_sd_over_sigma : float
        SD of the score across weight-rule draws, divided by the null-ensemble SD. Measure
        it with a cheap pilot; :func:`nullsplit.core.decompose` reports it as
        ``z_draw_sd``.
    resolution : float
        The Monte-Carlo standard error you are willing to carry, in z units.
    """
    if resolution <= 0:
        raise ValueError("resolution must be positive")
    if draw_sd_over_sigma < 0:
        raise ValueError("draw_sd_over_sigma must be non-negative")
    return int(np.ceil((draw_sd_over_sigma / resolution) ** 2))
