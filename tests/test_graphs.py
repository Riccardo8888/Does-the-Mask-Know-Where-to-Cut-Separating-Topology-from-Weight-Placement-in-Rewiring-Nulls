"""Graph null families: do they preserve what they claim, and are the three views consistent?

The consistency tests matter most. A family's rewiring, its weight rule and its reweight
callable must all be the same rule applied to different connectivity. If they drift
apart the decomposition is measuring a difference between two rules rather than a difference
between two topologies, and nothing downstream would notice.
"""
import numpy as np
import pytest

from nullsplit.graphs import (
    ANNEALED,
    DEGREE_PRESERVING,
    FAMILIES,
    RANK_MATCHED_RS,
    RANK_MATCHED_STATIC,
    apply_weight_rule,
    strength_correlation,
    validate_graph_pairing,
    weight_strength_coupling,
    _upper_weights,
)


@pytest.fixture
def A():
    rng = np.random.default_rng(3)
    n = 30
    M = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            if rng.random() < 0.25:
                M[i, j] = M[j, i] = rng.lognormal(0.0, 1.0)
    np.fill_diagonal(M, 0.0)
    return M


@pytest.mark.parametrize("name", sorted(FAMILIES))
def test_rewiring_preserves_degrees_and_weight_multiset(A, name):
    B = FAMILIES[name].rewiring(A, 0)
    assert np.array_equal(np.sort((A != 0).sum(1)), np.sort((B != 0).sum(1)))
    assert np.allclose(np.sort(_upper_weights(A)), np.sort(_upper_weights(B)))
    assert np.allclose(B, B.T)
    assert np.all(np.diag(B) == 0)


@pytest.mark.parametrize("name", sorted(FAMILIES))
def test_weight_rule_leaves_the_wiring_alone(A, name):
    M = FAMILIES[name].weight_rule(A, 0)
    assert np.array_equal(A != 0, M != 0)
    assert np.allclose(np.sort(_upper_weights(A)), np.sort(_upper_weights(M)))


@pytest.mark.parametrize("name", sorted(FAMILIES))
def test_the_three_views_of_a_family_agree(A, name):
    """reweight onto the original topology equals the weight rule for the same seed."""
    fam = FAMILIES[name]
    assert fam.reweight is not None
    np.testing.assert_allclose(fam.reweight(A, A, 4), fam.weight_rule(A, 4))


@pytest.mark.parametrize("name", sorted(FAMILIES))
def test_validator_passes_on_every_shipped_family(A, name):
    fam = FAMILIES[name]
    validate_graph_pairing(A, fam.rewiring(A, 0), fam.weight_rule(A, 1))


def test_stochastic_rules_actually_vary_with_their_seed(A):
    for fam in (DEGREE_PRESERVING, ANNEALED, RANK_MATCHED_RS):
        a = fam.weight_rule(A, 1)
        b = fam.weight_rule(A, 2)
        assert not np.allclose(a, b), f"{fam.name} ignored its seed"


def test_static_sort_pins_the_coupling_and_rubinov_sporns_does_not(A):
    """The static sort pins the weight-strength coupling; the Rubinov-Sporns rule does not.

    The static sort forces Spearman(weight, endpoint-strength product) to 1 by construction.
    The procedure whose name it carries does not, and lands closer to the coupling of the
    input graph.
    """
    real = weight_strength_coupling(A)
    static = weight_strength_coupling(RANK_MATCHED_STATIC.weight_rule(A, 0))
    rs = weight_strength_coupling(RANK_MATCHED_RS.weight_rule(A, 0))

    # Not 1.0 exactly: the sort ranks edges by the ORIGINAL strength products, but the
    # coupling is measured against the strengths the re-placement produces, which have
    # moved. On real connectomes this lands at 0.985 and here at 0.979.
    assert static > 0.95, "static sort should pin the coupling close to 1"
    assert rs < static, "Rubinov-Sporns must not pin it"
    assert abs(rs - real) < abs(static - real), "RS should sit closer to the real coupling"


def test_annealed_null_recovers_strength_better_than_the_degree_preserving_one(A):
    ann = strength_correlation(A, ANNEALED.rewiring(A, 0))
    deg = strength_correlation(A, DEGREE_PRESERVING.rewiring(A, 0))
    assert ann > deg
    assert ann > 0.95, "the annealed null exists to preserve strength; it should"


def test_anneal_weight_rule_recovers_strength_far_better_than_a_shuffle(A):
    """How close the annealed rule gets to identity is graph-dependent, not automatic.

    A's own weights reproduce A's strengths exactly, so the identity is always available to
    the annealer, but it starts from a random shuffle and has to find its way back. On the
    83-node connectomes, where 725 edges give the schedule 145k iterations, it reaches
    r = 1.0000. On this 30-node, 103-edge graph it lands between 0.94 and 0.98 depending on
    the seed, because there are far fewer edges to trade. The invariant that always holds is
    the ordering against a plain shuffle, so that is what carries the test; the absolute
    floor is deliberately loose and the connectome regression suite pins the tight value.
    """
    annealed = strength_correlation(A, apply_weight_rule(A, "anneal", seed=0))
    shuffled = strength_correlation(A, apply_weight_rule(A, "shuffle", seed=0))
    assert annealed > 0.90
    assert annealed > shuffled + 0.3


def test_unknown_weight_rule_is_rejected(A):
    with pytest.raises(ValueError, match="unknown weight rule"):
        apply_weight_rule(A, "nonsense")


def test_asymmetric_input_is_rejected_rather_than_silently_symmetrised():
    M = np.array([[0.0, 1.0], [2.0, 0.0]])
    with pytest.raises(ValueError, match="symmetric"):
        apply_weight_rule(M, "shuffle")


def test_self_loops_are_rejected():
    M = np.array([[1.0, 1.0], [1.0, 0.0]])
    with pytest.raises(ValueError, match="zero diagonal"):
        apply_weight_rule(M, "shuffle")


def test_validator_catches_a_rewiring_that_did_nothing(A):
    with pytest.raises(ValueError, match="degenerate"):
        validate_graph_pairing(A, A.copy(), apply_weight_rule(A, "shuffle", 0))


def test_validator_catches_a_changed_weight_multiset(A):
    bad = apply_weight_rule(A, "shuffle", 0) * 2.0
    with pytest.raises(ValueError, match="weight multiset"):
        validate_graph_pairing(A, DEGREE_PRESERVING.rewiring(A, 0), bad)
