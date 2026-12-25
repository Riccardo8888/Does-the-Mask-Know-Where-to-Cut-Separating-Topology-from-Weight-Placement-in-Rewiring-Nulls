r"""The denominator, which the decomposition of the numerator leaves untouched.

The decomposition of the numerator leaves sigma unchanged, but sigma also mixes two sources.
Each null draw has a new topology and a new weight placement. Conditioning on
the rewired topology and applying the law of total variance separates them,

    Var(s) = E_R[ Var_w(s | R) ]  +  Var_R[ E_w(s | R) ]
             \___ placement ___/     \___ rewiring ___/

so the fully corrected statistic divides the corrected numerator by the part of the spread
that rewiring causes:

    z_star = [ s_bar_w(A) - mu ] / sigma_rewiring

On the connectomes studied here, weight placement accounts for nearly all of the
degree-preserving ensemble's variance, so that family's reported z is close to a wiring
effect divided by a weight-placement standard deviation.

Estimating this needs the K weight-rule draws scored on a fixed rewiring as well as on the
real topology, which is why it needs ``NullFamily.reweight`` and why a run that only stored
the ordinary decomposition cannot be corrected after the fact.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from statistics import NormalDist
from typing import Any, Callable

import numpy as np

from .core import NullFamily

__all__ = [
    "VarianceSplit",
    "chi_square_quantile",
    "decompose_variance",
    "summarize_supports",
    "variance_draws",
]


def chi_square_quantile(p: float, df: int) -> float:
    """The ``p`` quantile of a chi-square distribution with ``df`` degrees of freedom.

    Wilson-Hilferty approximation, so that scipy stays out of the core dependencies: the cube
    root of a chi-square over its degrees of freedom is close to normal with mean ``1 - 2/(9 df)``
    and variance ``2/(9 df)``. Relative error is under 0.1% for ``df >= 29``, the smallest used
    here (``T - 1`` with ``T = 30``), and a test pins it against scipy where scipy is present.
    """
    if df < 1:
        raise ValueError("df must be at least 1")
    z = NormalDist().inv_cdf(p)
    a = 2.0 / (9.0 * df)
    return df * (1.0 - a + z * math.sqrt(a)) ** 3


def variance_draws(
    structure: Any,
    family: NullFamily,
    *,
    n_topologies: int,
    n_draws: int,
    topology_seed_offset: int = 0,
    draw_seed_offset: int = 500_000,
):
    """Yield ``(topology_index, draw_index, structure)`` for every score the split needs.

    :func:`decompose_variance` walks exactly this sequence, which is why it is public. A scorer
    expensive enough to want batching or a job queue can enumerate the draws, score them in
    whatever order suits it, and then hand :func:`decompose_variance` a memoised scorer that
    only hits the cache. Because both go through this one generator they cannot fall out of
    step, which is the same reason a :class:`~nullsplit.core.NullFamily` derives its rewiring
    and its weight rule from one function.
    """
    for t in range(n_topologies):
        rewired = family.rewiring(structure, topology_seed_offset + t)
        for j in range(n_draws):
            yield t, j, family.reweight(rewired, structure, draw_seed_offset + 1000 * t + j)


@dataclass
class VarianceSplit:
    """How much of a null ensemble's spread is rewiring, and how much is weight placement."""

    family: str
    sigma_total: float
    sigma_rewiring: float
    sigma_placement: float
    n_topologies: int
    n_draws: int
    placement_variance_underestimated: bool

    #: One-sided upper confidence limit on ``sigma_rewiring`` at level ``confidence``, from the
    #: chi-square limit on the between-support variance. The point estimate can floor at zero,
    #: and often does when placement dominates the variance; this limit keeps the correction
    #: reportable there. It is positive unless the between-support variance is
    #: implausibly small even for zero rewiring variance, in which case the quantities derived
    #: from it are not finite either; :attr:`inflation_lower` then returns NaN.
    sigma_rewiring_upper: float = 0.0
    confidence: float = 0.95

    topology_means: list[float] = field(repr=False, default_factory=list)
    topology_sds: list[float] = field(repr=False, default_factory=list)

    @property
    def placement_share(self) -> float:
        """Fraction of the ensemble variance that is weight placement rather than rewiring.

        Reads exactly 1.0 whenever the rewiring variance floored, because the floor sets the
        other term of the denominator to zero. Quote :attr:`placement_share_lower` instead,
        which is a bound the data support.
        """
        if self.sigma_total <= 0:
            return float("nan")
        return float(self.sigma_placement**2 / self.sigma_total**2)

    @property
    def placement_share_lower(self) -> float:
        """Conservative fraction of the ensemble variance that is weight placement.

        Uses the largest rewiring variance the data still permit, so it understates how much of
        the spread is placement. Unlike :attr:`placement_share` it does not read 1.0 merely
        because the point estimate floored.
        """
        vp = self.sigma_placement**2
        vr = self.sigma_rewiring_upper**2
        if vp + vr <= 0:
            return float("nan")
        return float(vp / (vp + vr))

    @property
    def inflation(self) -> float:
        """Factor by which dividing by the full null sigma shrinks a wiring term.

        Infinite when the point estimate floored. Prefer :attr:`inflation_lower`, which is
        finite whenever the upper limit on ``sigma_rewiring`` is positive.
        """
        if self.sigma_rewiring <= 0:
            return float("inf")
        return float(self.sigma_total / self.sigma_rewiring)

    @property
    def inflation_lower(self) -> float:
        """Conservative inflation factor, from the upper limit on ``sigma_rewiring``.

        Dividing by the largest ``sigma_rewiring`` the data still permit gives the smallest
        inflation they still permit, so this understates the correction rather than
        overstating it. Reportable whether or not the point estimate floored.
        """
        if self.sigma_rewiring_upper <= 0:
            return float("nan")
        return float(self.sigma_total / self.sigma_rewiring_upper)

    def corrected_z(self, z_wiring: float) -> float:
        """Rescale a wiring term computed against the full null sigma.

        ``z_wiring`` must be the value :func:`nullsplit.core.decompose` reports for the same
        structure and family, since it is the numerator that gets re-divided.

        Returns infinity when the rewiring variance hit its floor: the run could not tell
        ``sigma_rewiring`` from zero, so ``z_star`` is unbounded rather than large. Check
        :attr:`placement_variance_underestimated` before reporting the number, and do not write
        it to a results file without doing so, since JSON has no infinity and most parsers will
        refuse or silently mangle it. In practice report :meth:`corrected_z_conservative`
        instead, which is finite whenever the upper limit on ``sigma_rewiring`` is positive.
        """
        return float(z_wiring * self.inflation)

    def corrected_z_conservative(self, z_wiring: float) -> float:
        """``z_star`` computed against the largest ``sigma_rewiring`` the data still permit.

        This is the value to report. It is closer to zero than the true ``z_star``, so it
        understates the correction, and it stays finite where the point estimate does not.
        Where the rewiring variance is well resolved the two nearly coincide; where it floors,
        this turns an uninterpretable infinity into a statement of the form "the corrected z
        is at least this far from zero".
        """
        return float(z_wiring * self.inflation_lower)

    def summary(self) -> str:
        flag = ""
        if self.placement_variance_underestimated:
            flag = (
                "\n  NOTE: the rewiring variance point estimate hit its floor at zero, so these "
                "data cannot\n        tell it from zero and the point-estimate inflation is "
                "infinite. The spread of\n        the null ensemble is then almost entirely "
                "weight placement.\n        Report the conservative "
                "factor above. To resolve the point estimate, raise n_draws\n        before "
                "n_topologies: the quantity subtracted is var_placement / n_draws, so K\n"
                "        shrinks the bias directly while n_topologies only shrinks the noise "
                "around it."
            )
        point = "infinite" if not np.isfinite(self.inflation) else f"{self.inflation:.2f}x"
        return (
            f"[{self.family}] topologies={self.n_topologies} K={self.n_draws}\n"
            f"  sigma_total     {self.sigma_total:.5g}\n"
            f"  sigma_rewiring  {self.sigma_rewiring:.5g}"
            f"   (at most {self.sigma_rewiring_upper:.5g} with {self.confidence:.0%} "
            f"confidence)\n"
            f"  sigma_placement {self.sigma_placement:.5g}"
            f"   (at least {self.placement_share_lower:.1%} of the variance)\n"
            f"  dividing by the full null SD shrinks the wiring term by at least "
            f"{self.inflation_lower:.2f}x\n"
            f"  (point estimate {point})" + flag
        )


def decompose_variance(
    structure: Any,
    score: Callable[[Any], float],
    family: NullFamily,
    *,
    n_topologies: int = 40,
    n_draws: int = 25,
    higher_is_better: bool = True,
    topology_seed_offset: int = 0,
    draw_seed_offset: int = 500_000,
) -> VarianceSplit:
    """Split the null ensemble's SD into a rewiring part and a weight-placement part.

    Draws ``n_topologies`` rewired topologies and, holding each fixed, re-applies the
    family's weight rule ``n_draws`` times. The within-topology spread is weight placement;
    the spread of the per-topology means is rewiring.

    Cost is ``n_topologies * n_draws`` scoring passes, so it is the expensive correction.
    Run it once per (dataset, family) to get the inflation factor, then apply that factor to
    the cheap per-structure decompositions rather than repeating it for every structure.

    Parameters
    ----------
    n_topologies : int
        Rewired topologies to condition on. Shrinks the sampling noise around
        ``sigma_rewiring``, but cannot on its own make it resolvable.
    n_draws : int
        Weight-rule draws per fixed topology. At least 2, for a within-topology SD to exist.

        Raise this before ``n_topologies``. The rewiring variance is estimated as
        ``var(per-topology means) - var_placement / n_draws``, so ``n_draws`` shrinks the
        quantity being subtracted while ``n_topologies`` only shrinks the noise around it. Where
        placement dominates, as it does in both case studies, a small ``n_draws`` leaves
        ``sigma_rewiring`` at its floor no matter how many topologies are drawn. On connectomes
        under degree-preserving rewiring ``n_draws=50`` still floors on 2 of 5 graphs; on
        pruning masks it resolves comfortably.

    Returns
    -------
    VarianceSplit
        Report :meth:`VarianceSplit.corrected_z_conservative`, not
        :meth:`VarianceSplit.corrected_z`. The point estimate is unbounded when the floor
        applies, which is common when placement dominates.
    """
    if family.reweight is None:
        raise ValueError(
            f"family {family.name!r} has no reweight callable, so a rewired topology cannot "
            "be held fixed while the weight rule is re-drawn. Supply NullFamily.reweight."
        )
    if family.deterministic:
        raise ValueError(
            f"family {family.name!r} has a deterministic weight rule, so its conditional "
            "variance is zero by construction and there is nothing to split."
        )
    if not family.conditional_weight_rule:
        raise ValueError(
            f"family {family.name!r} carries its weight placement inside the rewiring itself, "
            "so holding a rewired topology fixed leaves no weight-rule randomness to measure "
            "and its conditional variance is zero. Re-drawing reweight() on it would estimate "
            "the exactly-paired family's variance split and label it with this family's name. "
            "Run the exactly-paired variant instead and carry its inflation factor across; the "
            "two agree on the numerator, which is what makes that legitimate."
        )
    if n_topologies < 2:
        raise ValueError("n_topologies must be at least 2")
    if n_draws < 2:
        raise ValueError("n_draws must be at least 2 to estimate a within-topology SD")

    sign = 1.0 if higher_is_better else -1.0

    scores = np.empty((n_topologies, n_draws), dtype=float)
    for t, j, draw in variance_draws(
        structure,
        family,
        n_topologies=n_topologies,
        n_draws=n_draws,
        topology_seed_offset=topology_seed_offset,
        draw_seed_offset=draw_seed_offset,
    ):
        scores[t, j] = sign * score(draw)

    return summarize_supports(
        scores.mean(axis=1),
        scores.std(axis=1, ddof=1),
        n_draws=n_draws,
        family_name=family.name,
    )


def summarize_supports(
    means,
    sds,
    *,
    n_draws: int,
    family_name: str = "",
    confidence: float = 0.95,
) -> VarianceSplit:
    """The variance split from per-support statistics: the mean and sample SD (ddof 1) of the
    ``n_draws`` placement scores on each of the ``T`` rewired supports.

    :func:`decompose_variance` ends here, and so do the checks that re-derive a stored split from
    the ``topology_means`` and ``topology_sds`` a results file carries
    (``scripts/verify_results.py``), so the arithmetic exists once.
    """
    means = np.asarray(means, dtype=float)
    variances = np.asarray(sds, dtype=float) ** 2
    n_topologies = means.size
    if n_topologies < 2:
        raise ValueError("at least two supports are needed for a between-support variance")
    if n_draws < 2:
        raise ValueError("n_draws must be at least 2 to estimate a within-topology SD")
    if not 0.5 < confidence < 1.0:
        raise ValueError("confidence must be in (0.5, 1)")

    # E_R[Var_w(s|R)]: the weight-placement component, directly observed.
    var_placement = float(variances.mean())

    # Var_R[E_w(s|R)]: the per-topology means each carry var_placement/n_draws of their own
    # Monte-Carlo noise, so the raw variance of the means is biased upward by exactly that.
    # Subtracting it gives the unbiased estimator. The estimate is floored at zero, and
    # ``hit_floor`` records when the floor applies.
    raw = float(means.var(ddof=1))
    var_rewiring = raw - var_placement / n_draws
    hit_floor = var_rewiring <= 0.0
    if hit_floor:
        var_rewiring = 0.0

    # An upper confidence limit, because the point estimate floors when placement dominates.
    # Each support mean averages n_draws placements, so the T means are close to normal and
    # (T - 1) raw / (var_rewiring + var_placement / n_draws) is close to chi-square with T - 1
    # degrees of freedom; the one-sided upper limit on that sum is therefore
    # raw (T - 1) / chi2_{1 - confidence, T - 1}, and subtracting the placement term gives the
    # largest rewiring variance the data still permit. The pooled within-support variance
    # carries T (n_draws - 1) degrees of freedom, over a thousand in every cell measured for the
    # paper, and is treated as known. Dividing by this limit gives an inflation factor that is
    # conservative rather than infinite where the point estimate floors. A limit formed as the
    # point estimate plus a one-sided normal multiple of the chi-square standard error would
    # undercover, because a variance estimate is right-skewed: a nominal 95% limit of that form
    # covers only 88.5% at T = 30 and 89.4% at T = 40. The chi-square limit can itself reach zero
    # when raw is implausibly small even for zero rewiring variance, which happens with
    # probability 1 - confidence under that null and then leaves the conservative correction
    # unbounded like the point estimate; it happened in no measured cell or graph.
    df = n_topologies - 1
    var_rewiring_upper = max(
        raw * df / chi_square_quantile(1.0 - confidence, df) - var_placement / n_draws, 0.0
    )

    var_total = var_rewiring + var_placement

    return VarianceSplit(
        family=family_name,
        sigma_total=float(np.sqrt(var_total)),
        sigma_rewiring=float(np.sqrt(var_rewiring)),
        sigma_placement=float(np.sqrt(var_placement)),
        sigma_rewiring_upper=float(np.sqrt(var_rewiring_upper)),
        confidence=float(confidence),
        n_topologies=int(n_topologies),
        n_draws=int(n_draws),
        placement_variance_underestimated=bool(hit_floor),
        topology_means=means.tolist(),
        topology_sds=np.sqrt(variances).tolist(),
    )
