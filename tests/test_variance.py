"""The denominator correction.

The main test is ``test_estimator_recovers_known_variance_components``: a synthetic family with
known variance components, which the estimator has to recover. The other tests guard the
confidence bound, the refusals and the path from stored per-support statistics.
"""
import numpy as np
import pytest

from nullsplit.masks import MASK_SHUFFLE_EXACT, MASK_SHUFFLE_LITERAL, MaskedNet


def test_the_conservative_correction_stays_finite_where_the_point_estimate_floors():
    """When placement dominates, the point estimate floors and the bound remains reportable.

    When weight placement is nearly all of the ensemble variance, the unbiased rewiring variance
    lands at or below zero, sigma_rewiring floors, and the inflation factor is infinite, which
    cannot go in a table or in standard JSON. The upper confidence limit on sigma_rewiring is
    positive here, so the inflation derived from it is finite and understates the correction,
    which is the conservative direction.
    """
    from nullsplit import decompose_variance

    rng = np.random.default_rng(3)
    w = rng.standard_normal((30, 20))
    net = MaskedNet.build([np.abs(w) > 0.5], [w])

    # A score that depends only on which weights survived, never on where they are, so the
    # rewiring variance is zero by construction and the floor is guaranteed to bite.
    def placement_only(n):
        return float(np.abs(n.weights[0][n.masks[0]]).mean())

    v = decompose_variance(net, placement_only, MASK_SHUFFLE_EXACT, n_topologies=8, n_draws=8)

    assert v.placement_variance_underestimated
    assert not np.isfinite(v.inflation)
    assert np.isfinite(v.inflation_lower) and v.inflation_lower > 0
    assert v.sigma_rewiring_upper > v.sigma_rewiring
    assert abs(v.corrected_z_conservative(2.0)) < abs(v.corrected_z(2.0))
    assert "at least" in v.summary()
    # The uncorrected share is exactly 1.0 whenever the rewiring variance floors, by arithmetic alone.
    assert v.placement_share == pytest.approx(1.0)
    assert v.placement_share_lower < 1.0


def test_the_conservative_and_point_corrections_converge_when_rewiring_dominates():
    """Where the split is well resolved the bound should not be doing much work."""
    from nullsplit import decompose_variance

    rng = np.random.default_rng(5)
    w = rng.standard_normal((40, 25))
    net = MaskedNet.build([np.abs(w) > 0.3], [w])

    # Dominated by which positions survive, with only a tiny placement sensitivity.
    def wiring_heavy(n):
        m = n.masks[0]
        return float(np.argwhere(m).sum() + 1e-6 * np.abs(n.weights[0][m]).mean())

    v = decompose_variance(net, wiring_heavy, MASK_SHUFFLE_EXACT, n_topologies=25, n_draws=8)

    assert not v.placement_variance_underestimated
    assert v.inflation_lower <= v.inflation
    assert v.inflation_lower > 0.5 * v.inflation


def test_a_family_whose_rewiring_carries_its_own_weight_rule_is_refused():
    """The literal mask-shuffle family has no conditional variance to measure.

    Shuffling the mask is how the literal family re-places weights, so conditioning on one of
    its shuffled masks leaves nothing random. Re-drawing reweight() on it would silently
    estimate the exactly-paired family's split and report it under the literal family's name.
    """
    from nullsplit import decompose_variance

    rng = np.random.default_rng(0)
    w = rng.standard_normal((20, 12))
    net = MaskedNet.build([np.abs(w) > 0.8], [w])

    with pytest.raises(ValueError, match="carries its weight placement inside the rewiring"):
        decompose_variance(net, lambda n: float(n.weights[0].sum()), MASK_SHUFFLE_LITERAL,
                           n_topologies=3, n_draws=3)

    # The exactly-paired variant is accepted.
    v = decompose_variance(
        net,
        lambda n: float(np.abs(n.weights[0][n.masks[0]]).mean()),
        MASK_SHUFFLE_EXACT,
        n_topologies=6,
        n_draws=4,
    )
    assert v.sigma_placement > 0

from nullsplit import NullFamily, decompose_variance


def synthetic_family(sigma_rewiring, sigma_placement):
    """A family whose score has exactly the two components we are trying to separate.

    A "topology" is just its index. Its mean is a fixed function of that index, so the spread
    of the per-topology means is sigma_rewiring by construction. Draws add independent noise
    of size sigma_placement on top. The estimator should find both.
    """

    def rewiring(structure, seed):
        return ("topology", int(seed))

    def reweight(topology, reference, seed):
        t = topology[1] if isinstance(topology, tuple) else -1
        mean_t = sigma_rewiring * np.random.default_rng(9_000 + t).standard_normal()
        noise = sigma_placement * np.random.default_rng(int(seed)).standard_normal()
        return float(mean_t + noise)

    return NullFamily(
        name=f"synthetic(r={sigma_rewiring},p={sigma_placement})",
        rewiring=rewiring,
        weight_rule=lambda structure, seed: reweight(("topology", -1), structure, seed),
        reweight=reweight,
    )


@pytest.mark.parametrize(
    "sigma_r, sigma_p",
    [(1.0, 1.0), (2.0, 0.5), (0.5, 2.0), (1.0, 0.0001)],
)
def test_estimator_recovers_known_variance_components(sigma_r, sigma_p):
    fam = synthetic_family(sigma_r, sigma_p)
    split = decompose_variance(
        structure=None, score=float, family=fam, n_topologies=400, n_draws=40
    )

    # 400 topologies gives the rewiring SD about 3.5% relative precision; allow 15% for
    # both components so this does not become a flaky test about a random seed.
    assert split.sigma_rewiring == pytest.approx(sigma_r, rel=0.15)
    assert split.sigma_placement == pytest.approx(sigma_p, rel=0.15)
    assert split.sigma_total == pytest.approx(np.hypot(sigma_r, sigma_p), rel=0.12)


def test_bias_correction_matters_when_draws_are_few():
    """Without subtracting var_placement/K the rewiring term absorbs the draw noise.

    This is why the estimator is not just var(means): at K=3 the uncorrected version is
    visibly inflated.
    """
    fam = synthetic_family(sigma_rewiring=0.2, sigma_placement=3.0)
    split = decompose_variance(
        structure=None, score=float, family=fam, n_topologies=600, n_draws=3
    )

    naive_sigma_r = float(np.std(split.topology_means, ddof=1))
    assert naive_sigma_r > 3 * split.sigma_rewiring, "the uncorrected estimate should be badly inflated"
    assert split.sigma_rewiring == pytest.approx(0.2, abs=0.35)


def test_a_score_that_ignores_weights_puts_all_the_variance_in_rewiring():
    import networkx as nx
    from nullsplit.graphs import DEGREE_PRESERVING

    rng = np.random.default_rng(5)
    n = 26
    A = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            if rng.random() < 0.3:
                A[i, j] = A[j, i] = rng.uniform(0.5, 3.0)

    def triangles(B):
        return float(sum(nx.triangles(nx.from_numpy_array((np.asarray(B) != 0).astype(int))).values()))

    split = decompose_variance(A, triangles, DEGREE_PRESERVING, n_topologies=12, n_draws=4)

    assert split.sigma_placement == pytest.approx(0.0, abs=1e-9)
    assert split.sigma_rewiring > 0.0
    assert split.placement_share == pytest.approx(0.0, abs=1e-12)
    assert split.inflation == pytest.approx(1.0, rel=1e-9)


def test_a_fixed_topology_puts_all_the_variance_in_placement():
    """An extreme version of the connectome case: when the rewiring leaves the topology
    unchanged, z_star must differ from z_wiring by the full inflation factor."""
    from nullsplit.graphs import DEGREE_PRESERVING, apply_weight_rule

    rng = np.random.default_rng(11)
    n = 24
    A = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            if rng.random() < 0.3:
                A[i, j] = A[j, i] = rng.lognormal(0, 1)

    # A "rewiring" that does not rewire. Everything it varies is weight placement.
    fixed = NullFamily(
        name="fixed_topology",
        rewiring=lambda M, seed: apply_weight_rule(M, "shuffle", seed=seed),
        weight_rule=DEGREE_PRESERVING.weight_rule,
        reweight=DEGREE_PRESERVING.reweight,
    )

    def strength_var(B):
        return float(np.var(np.asarray(B).sum(axis=1)))

    split = decompose_variance(A, strength_var, fixed, n_topologies=30, n_draws=20)

    assert split.placement_share > 0.9
    assert split.sigma_placement > split.sigma_rewiring


def test_deterministic_family_is_refused_rather_than_reporting_zero():
    from nullsplit.graphs import RANK_MATCHED_STATIC

    A = np.array([[0.0, 1.0, 2.0], [1.0, 0.0, 3.0], [2.0, 3.0, 0.0]])
    with pytest.raises(ValueError, match="deterministic"):
        decompose_variance(A, lambda B: float(np.sum(B)), RANK_MATCHED_STATIC,
                           n_topologies=4, n_draws=4)


def test_family_without_reweight_is_refused():
    fam = NullFamily(name="no_reweight", rewiring=lambda s, i: s, weight_rule=lambda s, i: s)
    with pytest.raises(ValueError, match="no reweight callable"):
        decompose_variance(None, float, fam, n_topologies=4, n_draws=4)


def test_corrected_z_applies_the_inflation():
    fam = synthetic_family(1.0, 1.0)
    split = decompose_variance(None, float, fam, n_topologies=200, n_draws=20)
    assert split.corrected_z(2.0) == pytest.approx(2.0 * split.inflation)
    assert split.inflation > 1.0, "the full null sigma must shrink the wiring term"


def test_chi_square_quantile_is_close_to_scipy():
    scipy_stats = pytest.importorskip("scipy.stats")
    from nullsplit.variance import chi_square_quantile
    # The degrees of freedom the paper uses (T - 1 with T = 30 and 40, and the pooled
    # within-support counts) are where the approximation has to be tight.
    for df in (29, 39, 1170, 1960):
        for p in (0.025, 0.05, 0.95):
            assert chi_square_quantile(p, df) == pytest.approx(scipy_stats.chi2.ppf(p, df), rel=2e-3)
    # Far tails at small df are coarser; the docstring promises nothing there beyond a few percent.
    assert chi_square_quantile(0.025, 7) == pytest.approx(scipy_stats.chi2.ppf(0.025, 7), rel=3e-2)


def test_upper_limit_covers_the_rewiring_variance_at_the_nominal_level():
    """The one-sided 95% limit must cover about 95% of the time, at and away from the floor.

    A limit that adds a normal multiple of the chi-square standard error covers only about
    88.5% at T = 30, because a variance estimate is right-skewed. Simulate the design the paper
    uses (T = 30 supports, K = 40 placements, normal scores) with a known rewiring variance and
    count how often the limit covers it.
    """
    from nullsplit.variance import summarize_supports

    rng = np.random.default_rng(11)
    T, K, reps = 30, 40, 3000

    def run(var_rewiring, var_placement=1.0):
        covered = zero = 0
        for _ in range(reps):
            support_means = rng.normal(0.0, np.sqrt(var_rewiring), size=T)
            scores = support_means[:, None] + rng.normal(0.0, np.sqrt(var_placement), size=(T, K))
            s = summarize_supports(scores.mean(axis=1), scores.std(axis=1, ddof=1), n_draws=K)
            covered += var_rewiring <= s.sigma_rewiring_upper**2
            zero += s.sigma_rewiring_upper == 0.0
        return covered / reps, zero / reps

    # Away from the floor the limit is a plain one-sided 95% interval.
    for var_rewiring in (0.05, 0.3, 1.0):
        coverage, _ = run(var_rewiring)
        assert 0.93 <= coverage <= 0.975, (var_rewiring, coverage)
    # At zero rewiring variance every non-negative limit covers, so coverage is trivially one.
    # The informative property is that the limit collapses to zero about 5% of the time: that is
    # the non-coverage the one-sided level promises, and the case the paper's appendix describes.
    coverage, zero = run(0.0)
    assert coverage == 1.0
    assert 0.03 <= zero <= 0.075, zero


def test_summarize_supports_matches_decompose_variance():
    """The split from stored per-support statistics is the split the run computed."""
    from nullsplit import decompose_variance
    from nullsplit.variance import summarize_supports

    rng = np.random.default_rng(5)
    w = rng.standard_normal((40, 25))
    net = MaskedNet.build([np.abs(w) > 0.3], [w])

    def wiring_heavy(n):
        m = n.masks[0]
        return float(np.argwhere(m).sum() + 1e-6 * np.abs(n.weights[0][m]).mean())

    v = decompose_variance(net, wiring_heavy, MASK_SHUFFLE_EXACT, n_topologies=12, n_draws=6)
    s = summarize_supports(v.topology_means, v.topology_sds, n_draws=6, family_name=v.family)
    assert s.sigma_rewiring_upper == pytest.approx(v.sigma_rewiring_upper)
    assert s.inflation_lower == pytest.approx(v.inflation_lower)
    assert s.placement_variance_underestimated == v.placement_variance_underestimated
