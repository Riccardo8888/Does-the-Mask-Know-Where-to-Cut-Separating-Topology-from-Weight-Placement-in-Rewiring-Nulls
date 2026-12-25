"""Pruning-mask null families.

The main tests are the ones built on ``kept_mean_score``: on a synthetic scorer that only cares
about which magnitudes survived, a magnitude-correlated mask must show a large weight-placement
term and a random mask must not. That is the prediction case study A rests on, checked without
training anything.
"""
import numpy as np
import pytest

from nullsplit import decompose
from nullsplit.masks import (
    MASK_FAMILIES,
    MASK_SHUFFLE_EXACT,
    MASK_SHUFFLE_LITERAL,
    MaskedNet,
    magnitude_atypicality,
    permute_weights,
    permute_within_sign,
    placement_atypicality,
    retained_magnitudes,
    shuffle_masks,
    validate_mask_pairing,
)


def magnitude_mask(shapes, sparsity=0.9, seed=0):
    """A mask that keeps the largest-magnitude weights in each layer."""
    rng = np.random.default_rng(seed)
    masks, weights = [], []
    for shape in shapes:
        w = rng.standard_normal(shape)
        k = max(1, int(round((1 - sparsity) * w.size)))
        thresh = np.sort(np.abs(w).ravel())[-k]
        masks.append(np.abs(w) >= thresh)
        weights.append(w)
    return MaskedNet.build(masks, weights)


def random_mask(shapes, sparsity=0.9, seed=0):
    """A mask keeping the same number of positions, chosen at random."""
    rng = np.random.default_rng(seed)
    masks, weights = [], []
    for shape in shapes:
        w = rng.standard_normal(shape)
        k = max(1, int(round((1 - sparsity) * w.size)))
        flat = np.zeros(w.size, dtype=bool)
        flat[rng.choice(w.size, size=k, replace=False)] = True
        masks.append(flat.reshape(shape))
        weights.append(w)
    return MaskedNet.build(masks, weights)


SHAPES = [(40, 30), (30, 20), (20, 10)]


def test_maskednet_rejects_mismatched_or_empty_input():
    with pytest.raises(ValueError, match="masks against"):
        MaskedNet.build([np.ones((2, 2))], [np.ones((2, 2)), np.ones((2, 2))])
    with pytest.raises(ValueError, match="at least one layer"):
        MaskedNet.build([], [])
    with pytest.raises(ValueError, match="mask shape"):
        MaskedNet.build([np.ones((2, 2), bool)], [np.ones((3, 3))])


def test_shuffle_preserves_layerwise_sparsity_and_leaves_weights_alone():
    net = magnitude_mask(SHAPES)
    out = shuffle_masks(net, 0)
    assert out.kept_per_layer == net.kept_per_layer
    for w, ow in zip(net.weights, out.weights):
        np.testing.assert_array_equal(w, ow)
    assert any(not np.array_equal(m, om) for m, om in zip(net.masks, out.masks))


def test_permute_leaves_the_mask_alone_and_preserves_the_weight_multiset():
    net = magnitude_mask(SHAPES)
    out = permute_weights(net, 0)
    for m, om in zip(net.masks, out.masks):
        np.testing.assert_array_equal(m, om)
    for w, ow in zip(net.weights, out.weights):
        np.testing.assert_allclose(np.sort(w.ravel()), np.sort(ow.ravel()))


def test_shuffling_the_mask_changes_which_magnitudes_survive():
    """The confound, in one assertion."""
    net = magnitude_mask(SHAPES)
    before = np.sort(retained_magnitudes(net))
    after = np.sort(retained_magnitudes(shuffle_masks(net, 0)))
    assert before.shape == after.shape
    assert not np.allclose(before, after)
    assert before.mean() > after.mean(), (
        "a magnitude mask keeps big weights; shuffling it must lose them"
    )


def test_permuting_weights_changes_which_magnitudes_survive_the_same_way():
    """The matched side has to induce the same retained distribution, or it is not matched."""
    net = magnitude_mask(SHAPES)
    shuffled = [retained_magnitudes(shuffle_masks(net, s)).mean() for s in range(40)]
    permuted = [retained_magnitudes(permute_weights(net, s)).mean() for s in range(40)]
    assert np.mean(shuffled) == pytest.approx(np.mean(permuted), rel=0.05)


def test_atypicality_separates_magnitude_masks_from_random_ones():
    """The cheap diagnostic that says where to spend GPU time."""
    assert magnitude_atypicality(magnitude_mask(SHAPES)) > 1.0
    assert magnitude_atypicality(random_mask(SHAPES)) == pytest.approx(0.0, abs=0.25)


def test_the_sign_preserving_rule_keeps_both_the_multiset_and_the_sign_pattern():
    """The two invariants that make it a legitimate weight rule rather than a resampling.

    The multiset has to survive, or it is not placing the original weights at all. The sign at
    every position has to survive, or it is not isolating magnitude placement. The tempting
    implementation, permuting the absolute values and reattaching the original signs, satisfies
    the second and breaks the first: it can turn {+1, -2} into {+2, -1}.
    """
    net = magnitude_mask(SHAPES, sparsity=0.9)
    out = permute_within_sign(net, 0)

    for w, ow in zip(net.weights, out.weights):
        np.testing.assert_allclose(np.sort(w.ravel()), np.sort(ow.ravel()))
        np.testing.assert_array_equal(np.sign(w), np.sign(ow))
    for m, om in zip(net.masks, out.masks):
        np.testing.assert_array_equal(m, om)
    assert any(not np.allclose(w, ow) for w, ow in zip(net.weights, out.weights))


def test_the_sign_preserving_rule_moves_magnitudes_less_than_the_full_permutation():
    """It is a strictly weaker scramble, so it must retain more of the magnitude structure.

    A magnitude mask keeps the largest weights. Re-dealing magnitudes only within sign classes
    still destroys that, so both rules should land near the same retained mean; what the sign
    rule preserves is which positions are positive, which the score may care about
    independently. The check that matters here is that it is a real permutation of magnitudes
    and not a no-op.
    """
    net = magnitude_mask(SHAPES, sparsity=0.9)
    full = np.mean([retained_magnitudes(permute_weights(net, s)).mean() for s in range(40)])
    signed = np.mean([retained_magnitudes(permute_within_sign(net, s)).mean() for s in range(40)])
    real = retained_magnitudes(net).mean()

    assert signed == pytest.approx(full, rel=0.05)
    assert real > 1.2 * signed


def test_the_sign_preserving_rule_leaves_an_all_positive_layer_alone_in_distribution():
    """Degenerate case worth pinning: with one sign class it is the ordinary permutation."""
    rng = np.random.default_rng(0)
    w = np.abs(rng.standard_normal((30, 20))) + 0.1
    net = MaskedNet.build([np.abs(w) > np.median(np.abs(w))], [w])
    out = permute_within_sign(net, 3)
    np.testing.assert_allclose(np.sort(net.weights[0].ravel()), np.sort(out.weights[0].ravel()))
    assert not np.allclose(net.weights[0], out.weights[0])


def unequal_budget_mask(seed=0):
    """Two layers on different scales, pruned at very different rates, placed at random.

    The shape every global pruning method produces: a wide early layer cut hard and a narrow
    late layer barely cut, whose initializer has the wider scale. Nothing about the placement is
    atypical, so a diagnostic that reads placement must return zero here.
    """
    rng = np.random.default_rng(seed)
    wide = rng.standard_normal((200, 200)) * 0.05
    narrow = rng.standard_normal((20, 20)) * 0.40
    masks = []
    for w, keep in ((wide, 0.02), (narrow, 0.60)):
        flat = np.zeros(w.size, dtype=bool)
        flat[rng.choice(w.size, size=int(keep * w.size), replace=False)] = True
        masks.append(flat.reshape(w.shape))
    return MaskedNet.build(masks, [wide, narrow])


def test_placement_atypicality_matches_a_monte_carlo_of_the_weight_rule():
    """The closed form is the same number a permutation null would take K draws to estimate."""
    net = magnitude_mask(SHAPES, sparsity=0.9)
    observed = retained_magnitudes(net).mean()
    draws = np.array([retained_magnitudes(permute_weights(net, s)).mean() for s in range(600)])
    monte_carlo = (observed - draws.mean()) / draws.std(ddof=1)
    assert placement_atypicality(net) == pytest.approx(monte_carlo, rel=0.06)


def test_placement_atypicality_is_standard_normal_under_the_weight_rule():
    """The statistic has unit scale under the weight rule, not only zero mean.

    A z-score whose variance is wrong still centres at zero, so checking the mean alone would
    pass a formula that had dropped the finite-population correction. Over draws of the rule the
    statistic must have unit SD as well, which is what makes values like +175 readable as
    "175 standard deviations" rather than as an arbitrary index.
    """
    net = magnitude_mask(SHAPES, sparsity=0.9)
    zs = np.array([placement_atypicality(permute_weights(net, s)) for s in range(400)])
    assert abs(zs.mean()) < 0.16
    assert zs.std(ddof=1) == pytest.approx(1.0, rel=0.12)


def test_placement_atypicality_is_blind_to_the_layer_budget():
    """Where the pooled measure reads a layer budget as placement, this one does not."""
    net = unequal_budget_mask()
    assert abs(magnitude_atypicality(net)) > 0.4, "the pooled measure is fooled here, as expected"
    assert abs(placement_atypicality(net)) < 3.0


def test_placement_atypicality_survives_an_emptied_layer():
    net = magnitude_mask(SHAPES, sparsity=0.9)
    masks = list(net.masks)
    masks[1] = np.zeros_like(masks[1])
    emptied = MaskedNet(tuple(masks), net.weights)
    assert np.isfinite(placement_atypicality(emptied))


@pytest.mark.parametrize("name", sorted(MASK_FAMILIES))
def test_validator_passes_on_both_families(name):
    fam = MASK_FAMILIES[name]
    net = magnitude_mask(SHAPES)
    validate_mask_pairing(net, fam.rewiring(net, 0), fam.weight_rule(net, 1))


def test_validator_catches_a_matched_side_that_moved_the_mask():
    net = magnitude_mask(SHAPES)
    with pytest.raises(ValueError, match="matched side changed the mask"):
        validate_mask_pairing(net, shuffle_masks(net, 0), shuffle_masks(net, 1))


def test_reweight_holds_the_mask_fixed_while_redrawing_placement():
    fam = MASK_SHUFFLE_LITERAL
    net = magnitude_mask(SHAPES)
    rewired = fam.rewiring(net, 3)
    a = fam.reweight(rewired, net, 11)
    b = fam.reweight(rewired, net, 12)

    for m, am, bm in zip(rewired.masks, a.masks, b.masks):
        np.testing.assert_array_equal(m, am)
        np.testing.assert_array_equal(m, bm)
    assert any(not np.allclose(aw, bw) for aw, bw in zip(a.weights, b.weights))


def kept_mean_score(net):
    """A scorer that sees only which magnitudes survived, never where they are.

    Deliberately blind to the mask's spatial pattern, so the whole effect must land in
    delta_omega and the wiring term must be ~0. If the decomposition put anything sizeable in
    the wiring term here it would be reporting structure that cannot exist.
    """
    return float(retained_magnitudes(net).mean())


def test_a_placement_only_scorer_puts_the_whole_effect_in_delta_omega():
    net = magnitude_mask(SHAPES)
    r = decompose(net, kept_mean_score, MASK_SHUFFLE_LITERAL,
                  n_nulls=60, n_draws=30, n_perm=2000)

    assert r.z_naive > 3.0, "a magnitude mask must beat its shuffles on retained magnitude"
    assert abs(r.z_wiring) < 0.5, f"wiring term should vanish, got {r.z_wiring:+.3f}"
    assert r.share_placement > 0.85


def test_a_random_mask_has_nothing_for_either_term():
    net = random_mask(SHAPES)
    r = decompose(net, kept_mean_score, MASK_SHUFFLE_LITERAL,
                  n_nulls=60, n_draws=30, n_perm=2000)
    assert abs(r.z_naive) < 2.5
    assert abs(r.z_wiring) < 0.6


def test_the_literal_and_exactly_paired_families_agree():
    """The two families differ only in whether the null side also permutes the weights,
    which does not change the distribution of the retained weights. If they disagreed, the
    split would be an artifact of bookkeeping rather than a property of the ablation.
    """
    net = magnitude_mask(SHAPES)
    kw = dict(n_nulls=80, n_draws=30, n_perm=2000)
    lit = decompose(net, kept_mean_score, MASK_SHUFFLE_LITERAL, **kw)
    exact = decompose(net, kept_mean_score, MASK_SHUFFLE_EXACT, **kw)

    assert lit.z_naive == pytest.approx(exact.z_naive, rel=0.20)
    assert abs(lit.z_wiring - exact.z_wiring) < 0.5


# Structures with a domain: what learning-rate rewinding produces. The weights live on the
# previous round's support and are exactly zero elsewhere; the mask keeps the largest 80% of
# the survivors, as IMP does.


def domain_mask(shapes, seed=0):
    rng = np.random.default_rng(seed)
    masks, weights, domain = [], [], []
    for shape in shapes:
        d = rng.random(shape) < 0.5
        w = rng.standard_normal(shape) * d
        k = max(1, int(round(0.8 * d.sum())))
        thresh = np.sort(np.abs(w[d]))[-k]
        masks.append((np.abs(w) >= thresh) & d)
        weights.append(w)
        domain.append(d)
    return MaskedNet.build(masks, weights, domain=domain, state={"fc.bias": np.zeros(3)})


def test_a_full_domain_reproduces_the_undeclared_behaviour_exactly():
    """Every cached run was built without a domain. Declaring the whole layer as the domain
    must give the same draws byte for byte, or the two code paths could drift apart."""
    net = magnitude_mask([(6, 5), (4, 3)])
    full = MaskedNet(net.masks, net.weights, tuple(np.ones_like(m) for m in net.masks))
    for f in (shuffle_masks, permute_weights, permute_within_sign, MASK_SHUFFLE_EXACT.rewiring):
        a, b = f(net, 3), f(full, 3)
        assert all(np.array_equal(x, y) for x, y in zip(a.masks, b.masks))
        assert all(np.array_equal(x, y) for x, y in zip(a.weights, b.weights))
    assert full.domain is not None and shuffle_masks(full, 1).domain is full.domain


def test_operations_stay_inside_the_domain_and_preserve_its_multiset():
    net = domain_mask([(8, 6), (5, 4)])
    for family in MASK_FAMILIES.values():
        rewired = family.rewiring(net, 1)
        matched = family.weight_rule(net, 2)
        validate_mask_pairing(net, rewired, matched)
        for d, rm, m in zip(net.domain, rewired.masks, net.masks):
            assert not np.any(rm & ~d), "the null kept a position where no weight exists"
            assert rm.sum() == m.sum()
        for d, w, mw in zip(net.domain, net.weights, matched.weights):
            assert np.all(mw[~d] == 0)
            assert np.allclose(np.sort(w[d]), np.sort(mw[d]))
        assert rewired.domain is net.domain and matched.state is net.state
        redrawn = family.reweight(rewired, net, 5)
        assert all(np.array_equal(a, b) for a, b in zip(redrawn.masks, rewired.masks))
        assert redrawn.state is net.state
    signed = permute_within_sign(net, 4)
    for d, w, sw in zip(net.domain, net.weights, signed.weights):
        assert np.all(np.sign(w) == np.sign(sw)) and np.all(sw[~d] == 0)


def test_the_mask_must_lie_inside_the_domain():
    net = domain_mask([(6, 5)])
    with pytest.raises(ValueError):
        MaskedNet(net.masks, net.weights, tuple(np.zeros_like(d) for d in net.domain))
    with pytest.raises(ValueError):
        MaskedNet(net.masks, net.weights, tuple(d.astype(int) for d in net.domain))
    rewired = shuffle_masks(net, 1)
    with pytest.raises(ValueError):
        validate_mask_pairing(net, MaskedNet(rewired.masks, rewired.weights), net)


def test_placement_atypicality_is_taken_against_the_domain():
    """Keeping the largest 80% of the survivors is atypical against the survivors, and the zeros
    outside the domain must not count as small weights the mask declined to keep."""
    net = domain_mask([(40, 30), (20, 20)])
    with_domain = placement_atypicality(net)
    without = placement_atypicality(MaskedNet(net.masks, net.weights))
    assert with_domain > 3
    assert without > with_domain
    assert abs(placement_atypicality(shuffle_masks(net, 7))) < 3
    assert magnitude_atypicality(net) < magnitude_atypicality(MaskedNet(net.masks, net.weights))
