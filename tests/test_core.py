"""Core decomposition behaviour.

The identity z_naive = z_wiring + delta_omega holds by construction, so asserting it is only a
consistency check. The tests cover what can go wrong: orientation, draw collapsing, the
guards, the placement test and the pairing invariant.
"""
import numpy as np
import pytest

from nullsplit import NullFamily, decompose as _decompose


def _permuting_family():
    """A vector of values with a fixed 'mask': rewiring and weight rule both permute."""
    def perm(v, seed):
        rng = np.random.default_rng(seed)
        out = np.array(v, dtype=float)
        rng.shuffle(out)
        return out

    return NullFamily(name="perm", rewiring=perm, weight_rule=perm)


def test_placement_p_is_uninformative_when_the_real_placement_is_typical():
    """A structure that is itself a draw from the weight rule must not look atypical.

    delta_omega has no scale of its own, because the real structure is a single draw with
    nothing to average it against. The placement test supplies the scale, so it has to be
    calibrated: on a typical structure it must return large p-values, or every placement term
    would read as significant.
    """
    rng = np.random.default_rng(0)
    family = _permuting_family()
    ps = []
    for seed in range(30):
        v = rng.standard_normal(60)
        r = _decompose(v, lambda x: float(x[:10].sum()), family,
                       n_nulls=60, n_draws=50, n_perm=500)
        ps.append(r.p_placement)
    ps = np.array(ps)
    assert (ps < 0.05).mean() < 0.20, f"false positive rate {(ps < 0.05).mean():.2f} is too high"
    assert ps.max() > 0.5


def test_placement_p_fires_when_the_real_placement_is_atypical():
    """Sort the values so the scored slots hold the largest ones: maximally atypical."""
    family = _permuting_family()
    v = np.sort(np.random.default_rng(1).standard_normal(60))[::-1].copy()
    r = _decompose(v, lambda x: float(x[:10].sum()), family,
                   n_nulls=60, n_draws=50, n_perm=500)
    assert r.delta_omega > 1.0
    assert r.p_placement == pytest.approx(r.p_placement_floor)
    assert r.p_placement_at_floor

from nullsplit import NullFamily, decompose, required_draws


def ring_graph(n=24, seed=0):
    """A weighted ring plus chords: enough edges to rewire, small enough to be fast."""
    rng = np.random.default_rng(seed)
    A = np.zeros((n, n))
    for i in range(n):
        A[i, (i + 1) % n] = A[(i + 1) % n, i] = rng.uniform(0.5, 2.0)
        A[i, (i + 5) % n] = A[(i + 5) % n, i] = rng.uniform(0.5, 2.0)
    np.fill_diagonal(A, 0.0)
    return A


def strength_variance(B):
    """A score sensitive to both wiring and weight placement."""
    return float(np.var(np.asarray(B).sum(axis=1)))


def test_identity_closes_and_terms_are_reported():
    from nullsplit.graphs import DEGREE_PRESERVING

    A = ring_graph()
    r = decompose(A, strength_variance, DEGREE_PRESERVING, n_nulls=20, n_draws=8, n_perm=500)

    assert r.closes()
    assert r.n_draws == 8
    assert r.n_nulls == 20
    assert r.z_mc_se > 0
    assert r.z_draw_sd >= r.z_mc_se  # the MC error is the draw SD divided by sqrt(K)


def test_orientation_flips_the_sign_but_not_the_magnitude():
    from nullsplit.graphs import DEGREE_PRESERVING

    A = ring_graph()
    kw = dict(n_nulls=20, n_draws=8, n_perm=500)
    hi = decompose(A, strength_variance, DEGREE_PRESERVING, higher_is_better=True, **kw)
    lo = decompose(A, strength_variance, DEGREE_PRESERVING, higher_is_better=False, **kw)

    assert hi.z_naive == pytest.approx(-lo.z_naive)
    assert hi.z_wiring == pytest.approx(-lo.z_wiring)
    assert hi.delta_omega == pytest.approx(-lo.delta_omega)
    # The share is a ratio of two flipped quantities, so it must be invariant.
    if hi.share_placement is not None:
        assert hi.share_placement == pytest.approx(lo.share_placement)


def test_deterministic_rule_collapses_draws_and_reports_no_fake_error():
    from nullsplit.graphs import RANK_MATCHED_STATIC

    A = ring_graph()
    r = decompose(A, strength_variance, RANK_MATCHED_STATIC,
                  n_nulls=20, n_draws=50, n_perm=500)

    assert r.n_draws == 1, "a deterministic weight rule must not be averaged over 50 seeds"
    assert r.z_mc_se == 0.0
    assert r.z_draw_sd == 0.0


def test_share_is_withheld_when_the_naive_effect_is_too_small_to_divide_by():
    from nullsplit.graphs import DEGREE_PRESERVING

    A = ring_graph()
    r = decompose(A, strength_variance, DEGREE_PRESERVING, n_nulls=20, n_draws=4, n_perm=500)
    object.__setattr__(r, "z_naive", 0.2)
    assert r.share_placement is None

    object.__setattr__(r, "z_naive", 3.0)
    object.__setattr__(r, "delta_omega", 1.5)
    assert r.share_placement == pytest.approx(0.5)


def test_degenerate_ensemble_raises_rather_than_dividing_by_zero():
    from nullsplit.graphs import DEGREE_PRESERVING

    A = ring_graph()
    with pytest.raises(ValueError, match="every null scored the same"):
        decompose(A, lambda B: 1.0, DEGREE_PRESERVING, n_nulls=20, n_draws=4, n_perm=500)


def test_precomputed_scores_reproduce_a_live_run():
    from nullsplit.graphs import DEGREE_PRESERVING

    A = ring_graph()
    live = decompose(A, strength_variance, DEGREE_PRESERVING,
                     n_nulls=20, n_draws=8, n_perm=500)
    replayed = decompose(A, strength_variance, DEGREE_PRESERVING,
                         n_nulls=20, n_draws=8, n_perm=500,
                         null_scores=live.null_scores, matched_scores=live.matched_scores)

    assert replayed.z_naive == pytest.approx(live.z_naive)
    assert replayed.z_wiring == pytest.approx(live.z_wiring)
    assert replayed.delta_omega == pytest.approx(live.delta_omega)


def test_a_broken_pairing_is_caught_rather_than_silently_decomposed():
    """The matched side must not rewire. This is the failure the validator exists for."""
    from nullsplit.graphs import rewire_degree_preserving, validate_graph_pairing

    broken = NullFamily(
        name="broken",
        rewiring=rewire_degree_preserving,
        # Wrong on purpose: the "weight rule" rewires too, so nothing is held fixed.
        weight_rule=lambda A, seed: rewire_degree_preserving(A, seed + 7),
        validate=validate_graph_pairing,
    )
    A = ring_graph()
    with pytest.raises(ValueError, match="matched side changed the wiring"):
        decompose(A, strength_variance, broken, n_nulls=8, n_draws=4, n_perm=200)


def test_guards_on_counts():
    from nullsplit.graphs import DEGREE_PRESERVING

    A = ring_graph()
    with pytest.raises(ValueError, match="n_nulls"):
        decompose(A, strength_variance, DEGREE_PRESERVING, n_nulls=1)
    with pytest.raises(ValueError, match="n_draws"):
        decompose(A, strength_variance, DEGREE_PRESERVING, n_nulls=10, n_draws=0)


def test_required_draws_matches_the_arithmetic_in_the_paper():
    # A draw SD equal to the ensemble SD, resolved to a tenth of a z unit, needs K = 100.
    assert required_draws(1.0, 0.1) == 100
    # Resolving to a full z unit needs one draw, so a single draw carries a full z unit of noise.
    assert required_draws(1.0, 1.0) == 1
    assert required_draws(0.5, 0.1) == 25
    with pytest.raises(ValueError):
        required_draws(1.0, 0.0)
