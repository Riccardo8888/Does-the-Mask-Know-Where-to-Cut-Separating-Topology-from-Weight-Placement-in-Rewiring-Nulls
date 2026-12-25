r"""Null families for pruning masks, the pruning-at-initialization case.

The ablation under test is the layerwise "rearranging" check of Frankle et al. (ICLR 2021):
shuffle a pruning mask's positions within each layer, preserving the per-layer pruning
proportion, and see whether the method's accuracy advantage survives. It is used to judge
SNIP, GraSP, SynFlow and magnitude pruning.

The confound is the same one rewiring nulls have in network science. Weights stay where they
are while the mask moves, so shuffling changes which weight values survive. Methods whose
scores correlate with magnitude keep an atypical magnitude multiset by construction, and the
shuffle destroys it. The reported gap therefore sums the effect of where the mask cuts and the
effect of which weight values it keeps, and the ablation is usually read as measuring only
the first.

The mapping onto the graph case is exact:

    graph topology            <->  which positions the mask keeps
    which edge carries which  <->  which value of theta_0 sits at a surviving position
    weight multiset           <->  the layer's full multiset of initial weights

The matched surrogate therefore keeps the real mask and permutes theta_0's values within each
layer.
The real mask's spatial pattern then retains a *typical* magnitude multiset, which is the
same distribution the shuffle induces, and what is left is the pattern itself.

Two families are provided, and they differ in one detail. ``MASK_SHUFFLE_LITERAL`` decomposes
the ablation as Frankle et al. define it: the null shuffles the mask and leaves theta_0 in
place. ``MASK_SHUFFLE_EXACT`` also permutes theta_0 on the null side, which makes the two
sides the same rule rather than only equal in distribution. Both should give the same answer,
since a shuffled mask over fixed weights and a fixed mask over shuffled weights both retain a
uniformly random subset of the same size. Running both checks that the split does not depend
on this bookkeeping choice.

Learning-rate rewinding changes the weights a structure carries; the operations stay the same. Under
rewinding to iteration ``k`` every structure carries ``theta_k``, a dense tensor, and the layer is
the domain of every shuffle and permutation. Under learning-rate rewinding (Renda, Frankle and
Carbin, ICLR 2020) the surviving weights keep their trained values and only the schedule
restarts, so the multiset a structure carries is the previous pruning round's trained weights,
which live on the previous round's support and are exactly zero elsewhere. A
:class:`MaskedNet` therefore has an optional ``domain``, the positions that still carry a weight.
Every operation here shuffles masks and permutes values within the domain. The rearranging null
then tests whether it matters which survivors the last round cut, and the matched side tests
whether it matters which trained values the mask kept. It also has an optional ``state``, the rest of the network
at that point (biases, batch-norm parameters and statistics), which every structure in a
comparison shares exactly as they share ``theta_k``. With neither field set, every function
below shuffles or permutes whole layers and consumes the random generator in the same order as
without these fields, so the stored structures are reproduced bit for bit.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .core import NullFamily

__all__ = [
    "MaskedNet",
    "shuffle_masks",
    "permute_weights",
    "permute_within_sign",
    "retained_magnitudes",
    "magnitude_atypicality",
    "placement_atypicality",
    "validate_mask_pairing",
    "MASK_SHUFFLE_LITERAL",
    "MASK_SHUFFLE_EXACT",
    "MASK_FAMILIES",
]


@dataclass(frozen=True)
class MaskedNet:
    """A pruning mask over an initialization, layer by layer.

    ``masks[i]`` is a boolean array of surviving positions and ``weights[i]`` is the layer's
    full initialization, same shape. The scored object is the elementwise product, which
    :meth:`effective` returns; a scorer that wants the pieces separately can read the fields.

    Layers are kept separate rather than flattened because every operation here is layerwise:
    the rearranging ablation shuffles within a layer to hold the per-layer pruning proportion
    fixed, and flattening would let sparsity migrate between layers and silently change what
    is being compared.

    ``domain``, optional, is a boolean array per layer of the positions that carry a weight at
    all; the mask must lie inside it. ``None`` means the whole layer, which is the case under
    rewinding to an iteration. Under learning-rate rewinding it is the previous pruning round's
    mask, and the null shuffles and the weight rule permute inside it. ``state``, optional, is
    the network's full state at the point the structure is trained from (a mapping of parameter
    and buffer names to arrays), shared by every structure in a comparison; ``None`` means the
    initialization the trainer builds from its seed. Neither field takes part in
    :meth:`effective`; both travel with the structure through every operation in this module.
    """

    masks: tuple[np.ndarray, ...]
    weights: tuple[np.ndarray, ...]
    domain: tuple[np.ndarray, ...] | None = None
    state: dict | None = None

    def __post_init__(self):
        if len(self.masks) != len(self.weights):
            raise ValueError(
                f"{len(self.masks)} masks against {len(self.weights)} weight tensors"
            )
        if not self.masks:
            raise ValueError("a MaskedNet needs at least one layer")
        for i, (m, w) in enumerate(zip(self.masks, self.weights)):
            if m.shape != w.shape:
                raise ValueError(f"layer {i}: mask shape {m.shape} != weight shape {w.shape}")
            if m.dtype != bool:
                raise ValueError(f"layer {i}: mask dtype is {m.dtype}, expected bool")
        if self.domain is not None:
            if len(self.domain) != len(self.masks):
                raise ValueError(
                    f"{len(self.domain)} domain arrays against {len(self.masks)} masks"
                )
            for i, (m, d) in enumerate(zip(self.masks, self.domain)):
                if d.shape != m.shape or d.dtype != bool:
                    raise ValueError(
                        f"layer {i}: domain must be a bool array of shape {m.shape}, got "
                        f"{d.dtype} {d.shape}"
                    )
                if np.any(m & ~d):
                    raise ValueError(
                        f"layer {i}: the mask keeps positions outside the domain; a structure "
                        "cannot carry a weight where the previous round pruned one"
                    )

    @classmethod
    def build(cls, masks, weights, domain=None, state=None) -> "MaskedNet":
        """Construct from any sequences, coercing masks to bool and weights to float."""
        return cls(
            tuple(np.asarray(m, dtype=bool) for m in masks),
            tuple(np.asarray(w, dtype=float) for w in weights),
            None if domain is None else tuple(np.asarray(d, dtype=bool) for d in domain),
            state,
        )

    def carrying(self, masks=None, weights=None) -> "MaskedNet":
        """The same carrier (domain and state) under new masks and/or weights."""
        return MaskedNet(
            self.masks if masks is None else tuple(masks),
            self.weights if weights is None else tuple(weights),
            self.domain,
            self.state,
        )

    def _positions(self, i: int) -> np.ndarray | None:
        """Flat indices of layer ``i``'s domain, or None when the whole layer is the domain."""
        return None if self.domain is None else np.flatnonzero(self.domain[i].ravel())

    def effective(self) -> tuple[np.ndarray, ...]:
        """The masked weights, ``m * w`` per layer: what a scorer trains."""
        return tuple(m * w for m, w in zip(self.masks, self.weights))

    @property
    def kept_per_layer(self) -> tuple[int, ...]:
        return tuple(int(m.sum()) for m in self.masks)

    @property
    def sparsity(self) -> float:
        total = sum(m.size for m in self.masks)
        return 1.0 - sum(self.kept_per_layer) / total


def _shuffled_within(flat: np.ndarray, idx: np.ndarray | None, rng) -> np.ndarray:
    """A shuffled copy of ``flat``, over all of it (``idx`` None) or over the positions ``idx``.

    With ``idx`` None this is exactly ``rng.shuffle`` on a copy, the operation behind every
    cached score of a structure without a domain; the restricted form consumes the generator
    differently and is only reached by a structure that declares a domain.
    """
    out = flat.copy()
    if idx is None:
        rng.shuffle(out)
    else:
        values = out[idx]
        rng.shuffle(values)
        out[idx] = values
    return out


def shuffle_masks(net: MaskedNet, seed: int = 0) -> MaskedNet:
    """Permute mask positions within each layer, leaving the weights where they are.

    This is the rearranging ablation of Frankle et al. The per-layer survivor count is preserved
    exactly, so layerwise sparsity is unchanged, but which weight values survive is not. With a
    domain the positions move only inside it, so the null keeps a random subset of the weights
    that exist.
    """
    rng = np.random.default_rng(seed)
    out = []
    for i, m in enumerate(net.masks):
        out.append(_shuffled_within(m.ravel(), net._positions(i), rng).reshape(m.shape))
    return net.carrying(masks=out)


def permute_weights(net: MaskedNet, seed: int = 0) -> MaskedNet:
    """Permute each layer's weight values in place, leaving the mask alone.

    The matched side. The mask's spatial pattern is untouched and the layer's full weight
    multiset is untouched; only which value sits at which position changes, so the surviving
    set becomes a uniformly random subset of the same size. With a domain the values move only
    inside it, so the zeros outside it stay where the earlier pruning put them.
    """
    rng = np.random.default_rng(seed)
    out = []
    for i, w in enumerate(net.weights):
        out.append(_shuffled_within(w.ravel(), net._positions(i), rng).reshape(w.shape))
    return net.carrying(weights=out)


def permute_within_sign(net: MaskedNet, seed: int = 0) -> MaskedNet:
    """Permute each layer's weights within sign classes, leaving every position's sign fixed.

    A second, stricter weight rule, used to split ``delta_omega`` in two. Zhou et al. (2019)
    argue that what a lottery ticket carries is largely the sign of the initialization rather
    than its magnitude, and :func:`permute_weights` moves signs and magnitudes together, so a
    placement term measured against it absorbs both. Permuting only among the positive entries
    and only among the negative ones holds the sign pattern fixed and re-deals the magnitudes
    underneath it, so with

        delta_magnitude = [ s(A) - E_sign s ] / sigma
        delta_sign      = [ E_sign s - E_perm s ] / sigma

    the two add up to the ``delta_omega`` the full permutation gives, and each says which of the
    two kinds of placement the score responds to.

    This refines the weight rule and does not define a new null family: both expectations are
    taken on the real topology and divided by the same ``sigma``, so no second null ensemble is
    needed and the split costs K extra scores.

    The split is ordered, as every sequential variance attribution is. ``delta_magnitude`` is
    the magnitude effect given the real signs, and ``delta_sign`` is the sign effect given
    already-scrambled magnitudes. Scrambling in the other order would attribute their
    interaction to the other term. The ambiguity matters little when one part is near zero and
    the other is not. Report the ordering with the numbers.

    Permuting ``|theta_0|`` and reattaching each position's original sign does not preserve
    the multiset, and :func:`validate_mask_pairing` rejects it: it can turn ``{+1, -2}`` into
    ``{+2, -1}``. Permuting within sign classes preserves the signed multiset exactly.
    """
    rng = np.random.default_rng(seed)
    out = []
    for i, w in enumerate(net.weights):
        flat = w.ravel().copy()
        inside = np.ones(flat.size, dtype=bool) if net.domain is None else net.domain[i].ravel()
        # Zeros form their own class, so a weight that is exactly zero cannot acquire a sign.
        # Outside the domain every weight is zero, so the domain changes nothing here; it is
        # applied anyway so that the three weight rules read the same way.
        for selector in ((flat > 0) & inside, (flat < 0) & inside):
            idx = np.flatnonzero(selector)
            if idx.size > 1:
                values = flat[idx]
                rng.shuffle(values)
                flat[idx] = values
        out.append(flat.reshape(w.shape))
    return net.carrying(weights=out)


def _shuffle_both(net: MaskedNet, seed: int = 0) -> MaskedNet:
    """Shuffle the mask and permute the weights, so the null and matched sides apply one rule."""
    rng = np.random.default_rng(seed)
    masks, weights = [], []
    for i, (m, w) in enumerate(zip(net.masks, net.weights)):
        idx = net._positions(i)
        masks.append(_shuffled_within(m.ravel(), idx, rng).reshape(m.shape))
        weights.append(_shuffled_within(w.ravel(), idx, rng).reshape(w.shape))
    return net.carrying(masks=masks, weights=weights)


def _reweight_masks(topology: MaskedNet, reference: MaskedNet, seed: int = 0) -> MaskedNet:
    """Put ``reference``'s weights, re-placed, onto ``topology``'s mask.

    Holds a mask fixed while the placement is re-drawn, which is what the variance
    decomposition needs and what neither the mask shuffle nor the weight permutation does on
    its own.
    """
    rng = np.random.default_rng(seed)
    out = []
    for i, w in enumerate(reference.weights):
        out.append(_shuffled_within(w.ravel(), reference._positions(i), rng).reshape(w.shape))
    return reference.carrying(masks=topology.masks, weights=out)


# Diagnostics. These predict delta_omega without training anything.

def retained_magnitudes(net: MaskedNet) -> np.ndarray:
    """The multiset of surviving |weight| values, pooled across layers."""
    return np.concatenate([np.abs(w[m]) for m, w in zip(net.masks, net.weights)])


def magnitude_atypicality(net: MaskedNet) -> float:
    """How atypical the retained magnitudes are, as a standardised mean difference.

    Compares the mean surviving |weight| against the mean over the whole layer, pooled and
    scaled by the whole-layer SD. Zero means the mask keeps a representative sample of
    magnitudes, so its weight-placement term should be near zero. Large and positive means
    the mask preferentially keeps large weights. Shuffling such a mask then changes the
    retained magnitudes as well as the positions of the cuts.

    Magnitude pruning maximises this by construction; a mask drawn at random sits at zero.

    Pools across layers, which is safe only when the layers share a magnitude scale and a
    pruning proportion. Real pruning methods choose their layer budgets globally, so they keep
    a large fraction of a small late layer whose initializer has a wider scale, and this measure
    then reads a layer-budget effect as placement: on a globally magnitude-pruned LeNet at 98%
    sparsity it reports +0.51 for a shuffled mask, which by construction has no placement
    structure at all. Use :func:`placement_atypicality` where the layer budgets are unequal.
    """
    kept, allw = [], []
    for i, (m, w) in enumerate(zip(net.masks, net.weights)):
        a = np.abs(w)
        kept.append(a[m])
        allw.append(a.ravel() if net.domain is None else a[net.domain[i]])
    kept = np.concatenate(kept)
    allw = np.concatenate(allw)
    sd = allw.std()
    if sd <= 0:
        return 0.0
    return float((kept.mean() - allw.mean()) / sd)


def placement_atypicality(net: MaskedNet) -> float:
    """How atypical the retained magnitudes are *under the weight rule*, in closed form.

    This is ``delta_omega`` evaluated on a surrogate score that is cheap enough to have an
    analytic null. Take ``T(net)`` to be the mean retained ``|weight|`` and ask how far the real
    value sits from what the within-layer permutation rule produces,

        placement_atypicality = [ T(A) - E_w T(w(A)) ] / SD_w[ T(w(A)) ]

    Permuting layer ``l`` makes its survivors a simple random sample of size ``k_l`` from its
    ``N_l`` values, so both moments are exact and no Monte Carlo is needed. With
    ``K = sum_l k_l`` and ``mu_l``, ``sigma_l`` the layer's mean and population SD of ``|w|``,

        E[T]   = (1/K) sum_l k_l mu_l
        Var[T] = (1/K^2) sum_l k_l sigma_l^2 (N_l - k_l) / (N_l - 1)

    the second factor being the finite-population correction, which matters here because
    pruning keeps a large fraction of the small layers.

    Unlike :func:`magnitude_atypicality` this is zero in expectation for any mask whose
    survivors are placed at random, whatever the layer budgets are, because the layer budget is
    absorbed into ``E[T]``. That is what makes it comparable across sparsities and across
    methods that allocate layers differently. Returns 0.0 when the null has no spread, which
    happens only if every layer is kept whole or emptied. With a domain, the population the
    survivors are a sample from is the domain, since that is what the weight rule permutes.
    """
    total_kept = sum(int(m.sum()) for m in net.masks)
    if total_kept == 0:
        return 0.0

    observed = 0.0
    expected = 0.0
    variance = 0.0
    for i, (m, w) in enumerate(zip(net.masks, net.weights)):
        a = np.abs(w).ravel()
        observed += float(a[m.ravel()].sum())
        if net.domain is not None:
            a = a[net.domain[i].ravel()]
        n = a.size
        k = int(m.sum())
        if k == 0:
            continue
        expected += k * float(a.mean())
        if n > 1:
            variance += k * float(a.var()) * (n - k) / (n - 1)

    sd = np.sqrt(variance) / total_kept
    if sd <= 0:
        return 0.0
    return float((observed - expected) / total_kept / sd)


def validate_mask_pairing(net: MaskedNet, rewired: MaskedNet, matched: MaskedNet) -> None:
    """Assert the matched side re-places weights without moving the mask, and vice versa."""
    for i, (m, mm) in enumerate(zip(net.masks, matched.masks)):
        if not np.array_equal(m, mm):
            raise ValueError(
                f"layer {i}: matched side changed the mask. The weight rule must leave the "
                "mask untouched, otherwise it is a second rewiring and the split is void."
            )
    for i, (w, mw) in enumerate(zip(net.weights, matched.weights)):
        if not np.allclose(np.sort(w.ravel()), np.sort(mw.ravel())):
            raise ValueError(f"layer {i}: matched side changed the weight multiset.")

    if all(np.array_equal(m, rm) for m, rm in zip(net.masks, rewired.masks)):
        raise ValueError(
            "rewiring returned the original mask, so the null ensemble is degenerate."
        )
    for i, (m, rm) in enumerate(zip(net.masks, rewired.masks)):
        if int(m.sum()) != int(rm.sum()):
            raise ValueError(
                f"layer {i}: rewiring changed the survivor count from {int(m.sum())} to "
                f"{int(rm.sum())}; layerwise sparsity must be preserved."
            )
    for i, (w, rw) in enumerate(zip(net.weights, rewired.weights)):
        if not np.allclose(np.sort(w.ravel()), np.sort(rw.ravel())):
            raise ValueError(f"layer {i}: rewiring changed the weight multiset.")

    if net.domain is not None:
        for name, other in (("matched", matched), ("rewired", rewired)):
            if other.domain is None or not all(
                np.array_equal(d, od) for d, od in zip(net.domain, other.domain)
            ):
                raise ValueError(f"the {name} side does not carry the structure's domain.")
        for i, (d, rm) in enumerate(zip(net.domain, rewired.masks)):
            if np.any(rm & ~d):
                raise ValueError(
                    f"layer {i}: rewiring kept a position outside the domain, where no weight "
                    "exists to keep."
                )


#: The rearranging ablation of Frankle et al.: the null shuffles the mask over fixed weights.
#:
#: ``conditional_weight_rule`` is False because this family has no weight rule separate from its
#: rewiring: moving the mask is how it re-places weights, so conditioning on a shuffled mask
#: leaves nothing random. The numerator still splits, since the matched side only has to carry
#: the same weight distribution, but the denominator does not; use :data:`MASK_SHUFFLE_EXACT`
#: for the variance split.
MASK_SHUFFLE_LITERAL = NullFamily(
    name="mask_shuffle_literal",
    rewiring=shuffle_masks,
    weight_rule=permute_weights,
    deterministic=False,
    validate=validate_mask_pairing,
    reweight=_reweight_masks,
    conditional_weight_rule=False,
)

#: The exactly-paired variant: both sides permute the weights. It should agree with the literal
#: family; running both checks that the split is not an artifact of this bookkeeping choice.
MASK_SHUFFLE_EXACT = NullFamily(
    name="mask_shuffle_exact",
    rewiring=_shuffle_both,
    weight_rule=permute_weights,
    deterministic=False,
    validate=validate_mask_pairing,
    reweight=_reweight_masks,
)

MASK_FAMILIES = {f.name: f for f in (MASK_SHUFFLE_LITERAL, MASK_SHUFFLE_EXACT)}
