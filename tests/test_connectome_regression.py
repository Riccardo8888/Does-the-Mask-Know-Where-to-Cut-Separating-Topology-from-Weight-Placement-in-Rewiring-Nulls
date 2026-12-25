"""Regression tests for the graph null families on the five adult connectomes.

Every expected value below is a reference diagnostic measured on the same five graphs with 25
draws each. These tests use fewer draws, so the tolerances are loose enough to absorb
Monte-Carlo scatter and tight enough that a real regression in any of the four weight rules
would trip them.

If one of these fails, a rule's behaviour has changed. Do not widen the tolerance to make it
pass.
"""
import numpy as np
import networkx as nx
import pytest

from nullsplit.graphs import (
    ANNEALED,
    DEGREE_PRESERVING,
    RANK_MATCHED_RS,
    RANK_MATCHED_STATIC,
    apply_weight_rule,
    strength_correlation,
    weight_strength_coupling,
)

DATA = None


def _load_all():
    from pathlib import Path

    root = Path(__file__).resolve().parent.parent / "data" / "connectomes" / "scale83"
    paths = sorted(root.glob("*.graphml"))
    if not paths:
        pytest.skip(f"no connectome fixtures under {root}")
    out = []
    for p in paths:
        G = nx.read_graphml(p)
        A = nx.to_numpy_array(G, weight="number_of_fibers")
        A = 0.5 * (A + A.T)
        np.fill_diagonal(A, 0.0)
        out.append(A)
    return out


@pytest.fixture(scope="module")
def graphs():
    return _load_all()


def _mean_over(graphs, fn, n_seeds=3):
    return float(np.mean([fn(A, s) for A in graphs for s in range(n_seeds)]))


def test_fixtures_are_actually_weighted(graphs):
    """Check that the fixtures carry real weights.

    networkx returns an all-ones matrix when the requested edge attribute is missing. With a
    constant weight multiset every re-placement rule becomes the identity, and every diagnostic
    below would pass without measuring anything.
    """
    assert len(graphs) == 5
    for A in graphs:
        w = A[np.triu_indices(A.shape[0], 1)]
        w = w[w != 0]
        assert len(np.unique(w)) > 100, "fixture looks unweighted; check the edge attribute"
        assert A.shape == (83, 83)


def test_real_weight_strength_coupling_matches_the_reference(graphs):
    # Reference value: the real connectomes sit at 0.437.
    got = float(np.mean([weight_strength_coupling(A) for A in graphs]))
    assert got == pytest.approx(0.437, abs=0.06), f"real coupling drifted to {got:.4f}"


@pytest.mark.parametrize(
    "family, expected, tol",
    [
        # Reference couplings: degree-preserving 0.139, annealed 0.582, static sort 0.987,
        # Rubinov-Sporns 0.654. The static sort is the outlier by construction.
        (DEGREE_PRESERVING, 0.139, 0.06),
        (ANNEALED, 0.582, 0.07),
        (RANK_MATCHED_STATIC, 0.987, 0.03),
        (RANK_MATCHED_RS, 0.654, 0.07),
    ],
    ids=["degree_preserving", "annealed", "rank_static", "rank_rs"],
)
def test_each_weight_rule_installs_the_reference_coupling(graphs, family, expected, tol):
    got = _mean_over(graphs, lambda A, s: weight_strength_coupling(family.weight_rule(A, s)))
    assert got == pytest.approx(expected, abs=tol), (
        f"{family.name} coupling is {got:.4f}, reference value {expected}"
    )


@pytest.mark.parametrize(
    "family, expected, tol",
    [
        # Reference strength recovery of the rewired null: degree-preserving 0.6347,
        # annealed 0.9998, static sort 0.8758, Rubinov-Sporns 0.9916.
        (DEGREE_PRESERVING, 0.6347, 0.10),
        (ANNEALED, 0.9998, 0.01),
        (RANK_MATCHED_STATIC, 0.8758, 0.05),
        (RANK_MATCHED_RS, 0.9916, 0.02),
    ],
    ids=["degree_preserving", "annealed", "rank_static", "rank_rs"],
)
def test_each_rule_recovers_the_reference_strength_sequence(graphs, family, expected, tol):
    got = _mean_over(graphs, lambda A, s: strength_correlation(A, family.weight_rule(A, s)))
    assert got == pytest.approx(expected, abs=tol), (
        f"{family.name} strength recovery is {got:.4f}, reference value {expected}"
    )


def test_static_sort_is_further_from_the_data_than_the_other_rules(graphs):
    """The static sort recovers the strength sequence less well than the annealed and
    Rubinov-Sporns rules, and moves the weight-strength coupling further from the data.

    Reference values: static sort 0.8758 against annealed 0.9998 and Rubinov-Sporns 0.9916.
    """
    static = _mean_over(graphs, lambda A, s: strength_correlation(A, RANK_MATCHED_STATIC.weight_rule(A, s)))
    annealed = _mean_over(graphs, lambda A, s: strength_correlation(A, ANNEALED.weight_rule(A, s)))
    rs = _mean_over(graphs, lambda A, s: strength_correlation(A, RANK_MATCHED_RS.weight_rule(A, s)))

    assert static < annealed
    assert static < rs

    real = float(np.mean([weight_strength_coupling(A) for A in graphs]))
    static_coup = _mean_over(graphs, lambda A, s: weight_strength_coupling(RANK_MATCHED_STATIC.weight_rule(A, s)))
    rs_coup = _mean_over(graphs, lambda A, s: weight_strength_coupling(RANK_MATCHED_RS.weight_rule(A, s)))
    assert abs(static_coup - real) > abs(rs_coup - real)


@pytest.mark.slow
def test_delta_omega_on_a_pure_weight_placement_score(graphs):
    """A score that only sees weight placement must put the whole effect in delta_omega.

    Strength variance is fixed by the placement of weights and does not care which node
    pairs are joined beyond that, so the wiring term should be near zero while the naive
    statistic is not. This checks the decomposition on a case where the answer is known in
    advance.
    """
    from nullsplit import decompose

    A = graphs[0]

    def strength_var(B):
        return float(np.var(np.asarray(B).sum(axis=1)))

    r = decompose(A, strength_var, DEGREE_PRESERVING, n_nulls=60, n_draws=20, n_perm=2000)

    assert abs(r.z_naive) > 2.0, "the naive statistic should see a large effect here"
    assert abs(r.z_wiring) < abs(r.delta_omega), (
        "on a placement-only score the wiring term must be the smaller of the two"
    )
    assert r.share_placement is not None and r.share_placement > 0.7
