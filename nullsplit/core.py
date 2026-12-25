r"""Decomposition of a rewiring-null z-score into a wiring term and a placement term.

A rewiring null changes which node pairs are joined and which edge carries which weight. The
usual z-score against the null ensemble sums both effects:

    z_naive(A) = [ s_bar_w(A) - mu ] / sigma  +  [ s(A) - s_bar_w(A) ] / sigma
                 \_______ z_wiring _______/     \______ delta_omega ______/

where ``s_bar_w(A) = E_w[s(w(A))]`` is the score of the real topology carrying the null's own
weight rule, averaged over the rule. The identity holds by construction, so testing it checks
nothing. The assumption that can fail is that the matched side carries the null's weight rule
on the original topology. A :class:`NullFamily` therefore pairs the rewiring with its weight
rule and validates the pairing.

For a stochastic weight rule the identity also holds for any single draw, but ``z_wiring``
then inherits that draw's variance. On connectomes that variance is comparable to sigma
itself, large enough to flip the sign of the wiring term between seeds, so the matched side
is averaged over many draws.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

import numpy as np

from .stats import ensemble_p, two_sample_perm_p

__all__ = ["NullFamily", "Decomposition", "decompose"]


@dataclass(frozen=True)
class NullFamily:
    """A rewiring paired with the weight rule it imposes.

    ``rewiring`` produces a null draw: a rewired topology carrying the weight multiset under
    ``weight_rule``'s logic. ``weight_rule`` applies the same logic to the original topology
    and leaves the wiring untouched. Because everything except the wiring is held equal, a
    comparison between the two isolates the effect of the wiring.

    Parameters
    ----------
    name : str
        Used in reports and error messages.
    rewiring : callable
        ``(structure, seed) -> structure``. A draw from the null ensemble.
    weight_rule : callable
        ``(structure, seed) -> structure``. The same weight logic on the original topology.
    deterministic : bool
        True when ``weight_rule`` ignores its seed, as the static-sort rank-matched rule
        does. Draw counts above 1 are then collapsed automatically, because averaging a
        deterministic function over seeds wastes compute and reports a meaningless standard error.
    validate : callable or None
        ``(structure, rewired, matched) -> None``, raising on a violated invariant. Built-in
        graph families supply one; leave it None for a custom family only if you have
        checked the pairing yourself.
    reweight : callable or None
        ``(topology, reference, seed) -> structure``. Places ``reference``'s weights onto
        ``topology``'s connectivity under this family's rule. Both ``rewiring`` and
        ``weight_rule`` are special cases of it, which is how the built-in families derive
        them and therefore cannot drift apart. Required by
        :func:`nullsplit.variance.decompose_variance`, which has to hold a rewired topology
        fixed and re-draw the weight rule on it; optional otherwise.
    conditional_weight_rule : bool
        True when re-drawing ``reweight`` on a rewired topology samples the null ensemble
        conditional on that topology. It holds for every family whose rewiring places weights
        by the same rule, which is every family here except one, and it is the premise under
        which :func:`nullsplit.variance.decompose_variance` applies the law of total variance.

        The exception is :data:`nullsplit.masks.MASK_SHUFFLE_LITERAL`, which reproduces the
        rearranging ablation of Frankle et al. (2021): the mask moves and the weights stay in
        place. Shuffling the mask is how this family re-places weights, so its only source of
        randomness is the rewiring itself, its conditional variance is zero by construction,
        and its denominator cannot be split. The exactly-paired
        :data:`nullsplit.masks.MASK_SHUFFLE_EXACT` restates the same null in a form that can be
        split. With False, the variance split raises an error instead of reporting another
        family's numbers under this family's name.
    """

    name: str
    rewiring: Callable[[Any, int], Any]
    weight_rule: Callable[[Any, int], Any]
    deterministic: bool = False
    validate: Callable[[Any, Any, Any], None] | None = None
    reweight: Callable[[Any, Any, int], Any] | None = None
    conditional_weight_rule: bool = True


@dataclass
class Decomposition:
    """Every term of the decomposition, plus what is needed to judge it."""

    family: str

    # The three terms, with z_naive = z_wiring + delta_omega. z_naive is the usual statistic.
    z_naive: float
    z_wiring: float
    delta_omega: float

    # Monte-Carlo quality of the matched side, in z units.
    z_mc_se: float
    z_draw_sd: float

    # Raw scale, in the caller's own orientation.
    real_score: float
    matched_mean: float
    null_mean: float
    null_sd: float

    # Inference. The three comparisons need three different tests; see nullsplit.stats.
    p_naive: float
    p_naive_floor: float
    p_naive_at_floor: bool
    p_wiring: float
    p_placement: float
    p_placement_floor: float
    p_placement_at_floor: bool

    n_nulls: int
    n_draws: int
    higher_is_better: bool
    deterministic_weight_rule: bool

    null_scores: list[float] = field(repr=False, default_factory=list)
    matched_scores: list[float] = field(repr=False, default_factory=list)

    @property
    def share_placement(self) -> float | None:
        """Fraction of the reported effect that is weight placement, or None.

        Only interpretable where the naive effect is large enough to divide by. Below half a
        z unit the ratio is a quotient of two noisy quantities, and this returns None.

        The guard covers only the denominator. Check :attr:`p_placement` before quoting this
        value: a share above 100% can come from a ``delta_omega`` that a typical draw of the
        weight rule would also produce. The ratio is largest when ``z_naive`` is small, which
        is also when the scatter of a single structure dominates it.
        """
        if abs(self.z_naive) < 0.5:
            return None
        return float(self.delta_omega / self.z_naive)

    def closes(self, tol: float = 1e-9) -> bool:
        """Whether ``z_wiring + delta_omega`` equals ``z_naive`` within ``tol``.

        True by construction, so this is a consistency check on the arithmetic.
        """
        return abs((self.z_wiring + self.delta_omega) - self.z_naive) < tol

    def summary(self) -> str:
        share = self.share_placement
        share_txt = "n/a (naive effect too small)" if share is None else f"{share:+.1%}"
        return (
            f"[{self.family}] n={self.n_nulls} K={self.n_draws}\n"
            f"  z_naive     {self.z_naive:+.3f}   (the reported statistic)\n"
            f"  z_wiring    {self.z_wiring:+.3f} +/- {self.z_mc_se:.3f} MC\n"
            f"  delta_omega {self.delta_omega:+.3f}   weight-placement share {share_txt}\n"
            f"  one draw would carry +/-{self.z_draw_sd:.3f} z of noise\n"
            f"  p_naive {self.p_naive:.4g}"
            f"{' (at floor)' if self.p_naive_at_floor else ''}"
            f"   p_wiring {self.p_wiring:.4g}"
            f"   p_placement {self.p_placement:.4g}"
            f"{' (at floor)' if self.p_placement_at_floor else ''}"
        )


def decompose(
    structure: Any,
    score: Callable[[Any], float],
    family: NullFamily,
    *,
    n_nulls: int = 200,
    n_draws: int = 50,
    higher_is_better: bool = True,
    null_seed_offset: int = 0,
    draw_seed_offset: int = 10_000,
    n_perm: int = 20_000,
    validate: bool = True,
    null_scores: Sequence[float] | None = None,
    matched_scores: Sequence[float] | None = None,
) -> Decomposition:
    """Split a rewiring-null comparison into a wiring term and a weight-placement term.

    Parameters
    ----------
    structure : Any
        Whatever ``score``, ``family.rewiring`` and ``family.weight_rule`` accept. A
        weighted adjacency for graph work, a (mask, weights) pair for pruning work.
    score : callable
        ``structure -> float``. Deterministic given its input, or averaged internally by
        the caller; this function does not average over scoring noise, only over the
        weight rule.
    family : NullFamily
        The rewiring and the weight rule it imposes, paired.
    n_nulls : int
        Draws from the null ensemble.
    n_draws : int
        Draws of the weight rule on the real topology. Collapsed to 1 for a deterministic
        rule. See :func:`nullsplit.stats.required_draws` for how to choose it; the default
        of 50 resolves a wiring term to about 0.14 z at the connectome-typical draw SD.
    higher_is_better : bool
        Set False for error-like scores (NRMSE, loss). Everything is oriented internally so
        that a positive z always means the real structure did better.
    null_scores, matched_scores : sequence of float, optional
        Pre-computed scores, in the caller's own orientation. Lets an expensive scorer be
        run once under a job scheduler and the decomposition assembled afterwards. When
        given, the corresponding draws are not recomputed.

    Returns
    -------
    Decomposition
    """
    if n_nulls < 2:
        raise ValueError("n_nulls must be at least 2 to estimate an ensemble SD")
    if n_draws < 1:
        raise ValueError("n_draws must be at least 1")

    k = 1 if family.deterministic else int(n_draws)

    if validate and family.validate is not None:
        family.validate(
            structure,
            family.rewiring(structure, null_seed_offset),
            family.weight_rule(structure, draw_seed_offset),
        )

    if matched_scores is None:
        matched = np.array(
            [score(family.weight_rule(structure, draw_seed_offset + i)) for i in range(k)],
            dtype=float,
        )
    else:
        matched = np.asarray(matched_scores, dtype=float)
        k = len(matched)

    if null_scores is None:
        nulls = np.array(
            [score(family.rewiring(structure, null_seed_offset + i)) for i in range(n_nulls)],
            dtype=float,
        )
    else:
        nulls = np.asarray(null_scores, dtype=float)

    real = float(score(structure))

    sign = 1.0 if higher_is_better else -1.0
    o_real = sign * real
    o_matched = sign * matched
    o_nulls = sign * nulls

    mu = float(o_nulls.mean())
    sigma = float(o_nulls.std())
    if sigma <= 1e-12:
        raise ValueError(
            f"null ensemble SD is {sigma:.3g}; every null scored the same, so no z is "
            "defined. Check that the rewiring varies with its seed."
        )

    matched_mean = float(o_matched.mean())
    z_naive = (o_real - mu) / sigma
    z_wiring = (matched_mean - mu) / sigma
    delta = (o_real - matched_mean) / sigma

    if k > 1:
        draw_sd = float(o_matched.std(ddof=1))
        z_draw_sd = draw_sd / sigma
        z_mc_se = z_draw_sd / np.sqrt(k)
    else:
        z_draw_sd = 0.0
        z_mc_se = 0.0

    naive_p = ensemble_p(o_real, o_nulls, n_null=n_nulls)
    p_wiring = two_sample_perm_p(o_matched, o_nulls, n_perm=n_perm, seed=0)

    # Placement test. The K matched draws are the weight rule's ensemble on this topology, so
    # comparing the real score against them is the exact test of the hypothesis that the
    # empirical placement is a typical draw from w, which is the condition under which
    # delta_omega vanishes. Without it delta_omega has no scale. A mask with no placement
    # structure still lies one or two z from its matched mean, because the real structure is
    # a single draw and there is nothing to average it over.
    placement_p = (
        ensemble_p(o_real, o_matched, n_null=k)
        if k > 1
        else {"p_value": float("nan"), "p_floor": float("nan"), "p_at_floor": False}
    )

    return Decomposition(
        family=family.name,
        z_naive=float(z_naive),
        z_wiring=float(z_wiring),
        delta_omega=float(delta),
        z_mc_se=float(z_mc_se),
        z_draw_sd=float(z_draw_sd),
        real_score=real,
        matched_mean=float(matched.mean()),
        null_mean=float(nulls.mean()),
        null_sd=sigma,
        p_naive=naive_p["p_value"],
        p_naive_floor=naive_p["p_floor"],
        p_naive_at_floor=naive_p["p_at_floor"],
        p_wiring=p_wiring,
        p_placement=placement_p["p_value"],
        p_placement_floor=placement_p["p_floor"],
        p_placement_at_floor=placement_p["p_at_floor"],
        n_nulls=int(len(nulls)),
        n_draws=int(k),
        higher_is_better=bool(higher_is_better),
        deterministic_weight_rule=bool(family.deterministic),
        null_scores=nulls.tolist(),
        matched_scores=matched.tolist(),
    )
