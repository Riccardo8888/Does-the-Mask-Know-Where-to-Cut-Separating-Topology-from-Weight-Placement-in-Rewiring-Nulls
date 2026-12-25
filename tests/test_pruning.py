"""The pruning scorer, case study A.

Split by what each test needs, because a portable CI run has neither a GPU nor the image
datasets. The structural tests need only torch, tests that need MNIST skip when it is absent,
and tests marked ``slow`` train networks.

Two tests matter most. ``test_training_is_reproducible`` justifies treating the score as a
deterministic function of the structure, which the decomposition assumes and which a naively
written training loop does not satisfy. ``test_batched_positions_are_symmetric`` justifies the
batched trainer: batching is sound only if a structure's score does not depend on its position
in the group. If it did, the real structure would be scored differently from the nulls
because of where it sat.
"""
import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from nullsplit import decompose  # noqa: E402
from nullsplit.masks import (  # noqa: E402
    MASK_SHUFFLE_LITERAL,
    placement_atypicality,
    permute_weights,
    shuffle_masks,
)
from nullsplit.pruning import (  # noqa: E402
    DATA_ROOT,
    TrainConfig,
    TrainingScorer,
    build_mask,
    build_model,
    global_mask,
    initial_masked_net,
    layer_density,
    load_dataset,
    load_into_model,
    prunable_parameters,
    structure_key,
    train_and_score,
    train_batched,
)

METHODS = ["random", "magnitude", "snip", "grasp", "synflow"]


def _have_data() -> bool:
    return (DATA_ROOT / "mnist" / "MNIST" / "raw" / "train-images-idx3-ubyte").exists() or (
        DATA_ROOT / "mnist" / "MNIST" / "processed"
    ).exists()


needs_data = pytest.mark.skipif(
    not _have_data(), reason=f"no MNIST under {DATA_ROOT}; tests do not download"
)
needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")


@pytest.fixture(scope="module")
def cfg():
    return TrainConfig(dataset="mnist", model="lenet_300_100", epochs=1)


@pytest.fixture(scope="module")
def ds(cfg):
    if not _have_data():
        pytest.skip("no MNIST available")
    return load_dataset(cfg.dataset, cfg.resolved_device())


# --------------------------------------------------------------------------------------
# Structure, no data and no training
# --------------------------------------------------------------------------------------


def test_prunable_parameters_are_the_conv_and_linear_weights_only():
    cfg = TrainConfig(model="resnet20", dataset="cifar10")

    class FakeDS:
        input_shape, n_classes, name = (3, 32, 32), 10, "cifar10"

    model = build_model(cfg, FakeDS())
    names = [n for n, _ in prunable_parameters(model)]
    assert all(n.endswith(".weight") for n in names)
    assert not any("bn" in n or "bias" in n for n in names)
    # ResNet-20: one stem convolution, two per block over nine blocks, two shortcut
    # convolutions where the width changes, and the classifier.
    assert len(names) == 1 + 18 + 2 + 1


def test_vgg16_matches_open_lth_cifar_vgg_16():
    """Thirteen 3x3 convolutions and one linear layer; 14,715,584 prunable weights."""
    cfg = TrainConfig(model="vgg16", dataset="cifar10", device="cpu")

    class FakeDS:
        input_shape, n_classes, name = (3, 32, 32), 10, "cifar10"

    model = build_model(cfg, FakeDS())
    params = prunable_parameters(model)
    assert len(params) == 13 + 1
    assert sum(p.numel() for _, p in params) == 14_715_584
    assert all(n.endswith(".weight") for n, _ in params)
    out = model(torch.zeros(2, 3, 32, 32))
    assert out.shape == (2, 10)


def test_resnet20_for_cifar100_differs_only_in_the_output_layer():
    """CIFAR-100 changes the classifier to 100 outputs; every convolution stays as on CIFAR-10."""
    class FakeDS:
        input_shape, name = (3, 32, 32), "cifar100"

        def __init__(self, n_classes):
            self.n_classes = n_classes

    ten = build_model(TrainConfig(model="resnet20", dataset="cifar10", device="cpu"), FakeDS(10))
    hundred = build_model(TrainConfig(model="resnet20", dataset="cifar100", device="cpu"),
                          FakeDS(100))
    p10, p100 = prunable_parameters(ten), prunable_parameters(hundred)
    assert [n for n, _ in p10] == [n for n, _ in p100]
    shapes10, shapes100 = [p.shape for _, p in p10], [p.shape for _, p in p100]
    assert shapes10[:-1] == shapes100[:-1]
    assert shapes100[-1] == (100, shapes10[-1][1])
    assert hundred(torch.zeros(2, 3, 32, 32)).shape == (2, 100)


def test_cifar100_and_cifar10_runs_never_share_a_cache_entry():
    a = TrainConfig(model="resnet20", dataset="cifar10", device="cpu")
    b = TrainConfig(model="resnet20", dataset="cifar100", device="cpu")
    assert a.fingerprint() != b.fingerprint()


def test_global_mask_hits_the_requested_density_exactly():
    scores = [torch.rand(97, 13), torch.rand(41)]
    total = sum(s.numel() for s in scores)
    for density in (0.5, 0.1, 0.02):
        masks = global_mask(scores, density)
        assert sum(int(m.sum()) for m in masks) == int(round(density * total))


def test_global_mask_breaks_ties_without_overshooting():
    """All-equal scores are the worst case: a threshold comparison would keep everything."""
    scores = [torch.ones(50, 4), torch.ones(20)]
    masks = global_mask(scores, 0.25)
    assert sum(int(m.sum()) for m in masks) == 55


def test_global_mask_never_revives_a_pruned_weight():
    scores = [torch.rand(60, 5)]
    first = global_mask(scores, 0.5)
    second = global_mask([torch.rand(60, 5)], 0.25, previous=first)
    assert bool((second[0] & ~first[0]).sum()) is False


def test_global_mask_hits_its_target_even_when_survivors_score_zero():
    """The requested density is met even when surviving weights score zero, as under SynFlow.

    A pruned weight is zeroed, so its SynFlow score is exactly zero. If enough surviving
    weights also score zero, the k-th largest score is zero as well, and a tie-break by index
    would hand slots to dead positions. Intersecting with the previous mask afterwards would
    then return fewer than k survivors, and the achieved density would fall below the requested
    one.
    """
    previous = [torch.zeros(200, dtype=torch.bool)]
    previous[0][:100] = True
    scores = [torch.zeros(200)]
    scores[0][:10] = 1.0  # ten live weights score above zero, ninety live ones tie at zero

    masks = global_mask(scores, 0.25, previous=previous)
    assert int(masks[0].sum()) == 50
    assert not bool((masks[0] & ~previous[0]).any()), "revived a pruned weight"
    assert bool(masks[0][:10].all()), "dropped a weight that outscored the ties"


def test_loading_a_structure_writes_only_the_prunable_weights(ds, cfg):
    model = build_model(cfg, ds)
    before = {n: p.detach().clone() for n, p in model.named_parameters()}
    net = build_mask("magnitude", 0.9, cfg, ds)
    load_into_model(model, net)
    for name, p in model.named_parameters():
        if name in {n for n, _ in prunable_parameters(model)}:
            continue
        torch.testing.assert_close(p, before[name])


def test_loading_a_structure_from_another_architecture_is_refused(ds, cfg):
    model = build_model(cfg, ds)
    net = initial_masked_net(model)
    truncated = type(net)(net.masks[:2], net.weights[:2])
    with pytest.raises(ValueError, match="masked layers against"):
        load_into_model(model, truncated)


# --------------------------------------------------------------------------------------
# The methods under test
# --------------------------------------------------------------------------------------


@needs_data
@pytest.mark.parametrize("method", METHODS)
def test_every_method_hits_the_target_sparsity_and_leaves_the_init_alone(method, cfg, ds):
    reference = initial_masked_net(build_model(cfg, ds))
    net = build_mask(method, 0.98, cfg, ds)
    assert net.sparsity == pytest.approx(0.98, abs=1e-5)
    for a, b in zip(reference.weights, net.weights):
        np.testing.assert_allclose(a, b, rtol=0, atol=0)


@needs_data
@pytest.mark.parametrize("method", ["snip", "grasp", "magnitude", "synflow"])
def test_a_mask_does_not_depend_on_what_ran_before_it(method, cfg, ds):
    """Masks must be a function of the seed, not of the process's history.

    ``torch.set_float32_matmul_precision`` is global state. If mask construction inherited it,
    a mask built after training would be built under TF32 and the same mask built in a fresh
    process at full precision. For SNIP at 98% sparsity those are different masks: the
    gradients differ in the last few digits and a handful of near-threshold weights swap
    places. Pooled diagnostics agree to the printed digit, so the difference would show up only
    as misses in the content-addressed score cache. The test builds the same mask under two
    precision settings and requires identical masks.
    """
    from nullsplit.pruning import configure_backend

    torch.set_float32_matmul_precision("highest")
    fresh = build_mask(method, 0.98, cfg, ds)

    torch.set_float32_matmul_precision("medium")
    after_other_work = build_mask(method, 0.98, cfg, ds)

    for a, b in zip(fresh.masks, after_other_work.masks):
        np.testing.assert_array_equal(a, b)
    configure_backend(cfg)


@needs_data
def test_methods_disagree_about_where_to_cut(cfg, ds):
    """If two methods produced the same mask, comparing their decompositions would be empty."""
    masks = {m: build_mask(m, 0.98, cfg, ds).masks[0] for m in METHODS}
    for i, a in enumerate(METHODS):
        for b in METHODS[i + 1 :]:
            assert not np.array_equal(masks[a], masks[b]), f"{a} and {b} produced one mask"


@needs_data
def test_magnitude_pruning_is_the_most_atypical_and_random_is_not_atypical(cfg, ds):
    """The ordering the case study rests on, measured before anything is trained."""
    z = {m: placement_atypicality(build_mask(m, 0.98, cfg, ds)) for m in METHODS}
    assert abs(z["random"]) < 4.0
    assert z["magnitude"] == max(z.values())
    for m in ("snip", "grasp", "synflow"):
        assert z[m] > 20.0, (
            f"{m} retains a typical magnitude multiset (z={z[m]:.1f}), so the ablation has no "
            "weight-placement term to remove for it"
        )


@needs_data
def test_both_surrogates_land_where_the_weight_rule_says_they_should(cfg, ds):
    """Shuffling the mask and permuting the weights must destroy the same atypicality.

    This is the assumption the whole split rests on, checked on a real pruning mask rather than
    on the synthetic one in test_masks. If these two diverged, the matched side would not be
    carrying the null's own weight rule and the split would not isolate the wiring.
    """
    net = build_mask("magnitude", 0.98, cfg, ds)
    shuffled = np.array([placement_atypicality(shuffle_masks(net, s)) for s in range(30)])
    permuted = np.array([placement_atypicality(permute_weights(net, s)) for s in range(30)])
    assert abs(shuffled.mean()) < 1.0
    assert abs(permuted.mean()) < 1.0
    assert placement_atypicality(net) > 50 * max(1.0, abs(shuffled.mean()))


@needs_data
def test_synflow_spreads_its_budget_more_evenly_than_magnitude(cfg, ds):
    """SynFlow's claim is that it avoids starving a layer. It should show up in the budgets."""
    early_synflow = layer_density(build_mask("synflow", 0.99, cfg, ds))[0]
    early_magnitude = layer_density(build_mask("magnitude", 0.99, cfg, ds))[0]
    assert early_synflow > early_magnitude
    assert all(d > 0 for d in layer_density(build_mask("synflow", 0.99, cfg, ds)))


# --------------------------------------------------------------------------------------
# Training
# --------------------------------------------------------------------------------------


@needs_data
@pytest.mark.slow
def test_training_is_reproducible(cfg, ds):
    """A structure determines its score exactly, which is what the decomposition assumes.

    The biases, the batch-norm parameters and the data order are all outside the structure. A
    loop that re-seeded any of them per run would make the score a noisy function and inflate the
    null ensemble's SD.
    """
    net = build_mask("snip", 0.95, cfg, ds)
    assert train_and_score(net, cfg, ds) == train_and_score(net, cfg, ds)


@needs_data
@pytest.mark.slow
def test_batched_positions_are_symmetric(cfg, ds):
    """One structure at three positions in one group must score identically.

    This justifies the batched trainer. If a slice's position changed its arithmetic,
    the real structure would be scored under a different rule from the nulls it is compared
    against, and the resulting z would be an artifact of layout.
    """
    net = build_mask("magnitude", 0.95, cfg, ds)
    group = [net, shuffle_masks(net, 0), net, shuffle_masks(net, 1), net]
    scores = train_batched(group, cfg, ds, models_per_batch=len(group))
    assert scores[0] == scores[2] == scores[4]
    assert scores[1] != scores[0], "a shuffled mask should not score identically to the real one"


@needs_data
@pytest.mark.slow
def test_batched_and_sequential_agree_to_within_a_fraction_of_a_point(cfg, ds):
    """The two paths are the same computation in a different summation order.

    They are not required to agree bit for bit, and they do not, because training amplifies a
    perturbation of 1e-7. They are required to agree closely enough that the choice of path
    does not change a result. Since they are not bit-identical, the cache key keeps them apart.
    """
    net = build_mask("magnitude", 0.95, cfg, ds)
    nets = [net, shuffle_masks(net, 0), permute_weights(net, 0)]
    sequential = [train_and_score(n, cfg, ds) for n in nets]
    batched = train_batched(nets, cfg, ds, models_per_batch=len(nets))
    for a, b in zip(sequential, batched):
        assert abs(a - b) < 0.005


@needs_data
@pytest.mark.slow
def test_padding_does_not_change_a_score(cfg, ds):
    """A short group is padded to the fixed size, so a resumed run matches the original one."""
    net = build_mask("snip", 0.95, cfg, ds)
    nets = [net, shuffle_masks(net, 0)]
    full = train_batched(nets + [shuffle_masks(net, s) for s in range(1, 8)], cfg, ds, 8)
    short = train_batched(nets, cfg, ds, models_per_batch=8)
    assert short == full[:2]


@needs_data
@pytest.mark.slow
def test_the_scorer_caches_across_processes(cfg, ds, tmp_path):
    cache = tmp_path / "scores.jsonl"
    net = build_mask("random", 0.95, cfg, ds)
    nets = [net, shuffle_masks(net, 0), shuffle_masks(net, 1)]

    first = TrainingScorer(cfg, cache, ds, verbose=False, batched=True, models_per_batch=4)
    a = first.score_many(nets)
    assert first.n_runs == 3

    second = TrainingScorer(cfg, cache, ds, verbose=False, batched=True, models_per_batch=4)
    b = second.score_many(nets)
    assert b == a
    assert second.n_runs == 0 and second.n_hits == 3

    records = [json.loads(line) for line in cache.read_text().splitlines() if line.strip()]
    assert {r["tag"] for r in records} == {"batched4"}
    assert all("accuracy" in r and "loss" in r for r in records)


@needs_data
@pytest.mark.slow
def test_the_loss_readout_comes_off_the_same_runs_for_free(cfg, ds, tmp_path):
    """Both readouts are recorded per run, so decomposing the second must train nothing.

    The second readout is useful because accuracy on a ten-thousand-image test set carries
    about 0.22 percentage points of binomial noise, the same order as the differences the
    ablation measures; a term that also appears under cross-entropy is not an artifact of
    that noise.
    """
    net = build_mask("magnitude", 0.95, cfg, ds)
    nets = [net, shuffle_masks(net, 0), permute_weights(net, 0)]

    scorer = TrainingScorer(
        cfg, tmp_path / "c.jsonl", ds, verbose=False, batched=True, models_per_batch=4
    )
    accuracies = scorer.score_many(nets)
    assert scorer.n_runs == 3

    losses = scorer.values(nets, "loss")
    assert all(0.0 < l < 10.0 for l in losses)
    assert losses != accuracies
    assert scorer.as_score("loss")(net) == losses[0]
    assert scorer.n_runs == 3, "reading the second readout must not have trained anything"

    with pytest.raises(ValueError, match="metric must be one of"):
        scorer.as_score("f1")


@needs_data
@pytest.mark.slow
def test_the_imp_cache_is_keyed_on_its_targets(cfg, ds, tmp_path):
    """A positional archive has to be keyed on what the positions mean.

    Masks are stored as m0, m1, ... in target order, so a cache tag that ignored the targets
    would answer a request for [0.90, 0.99] out of an archive written for
    [0.90, 0.95, 0.98, 0.99] by returning the 0.95 mask as if it were the 0.99 one. That
    error would be silent, whereas in the other direction the same tag fails with a missing
    key. One epoch here, so the masks are meaningless; only the bookkeeping is under test.
    """
    from nullsplit.pruning import build_imp_masks

    four = build_imp_masks([0.90, 0.95, 0.98, 0.99], cfg, ds, cache_dir=tmp_path)
    two = build_imp_masks([0.90, 0.99], cfg, ds, cache_dir=tmp_path)

    assert len(list(tmp_path.glob("*.npz"))) == 2, "the two requests must not share an archive"

    # Every returned mask sits at the sparsity it is labelled with. A cache tag that ignored the
    # targets would return the 0.95 mask here, and the sparsity is the only thing that
    # distinguishes the two.
    for target in (0.90, 0.99):
        assert two[target].sparsity == pytest.approx(target, abs=1e-9)
        assert four[target].sparsity == pytest.approx(target, abs=1e-9)

    # The two 0.99 masks are not required to match, and they do not. Stopping exactly on 0.95
    # and 0.98 changes the sequence of densities the path visits, and IMP prunes from wherever
    # it currently is, so the requested target list is part of the schedule. This is why the
    # archive is keyed on the target list and not only on the config.
    assert any(not np.array_equal(a, b) for a, b in zip(four[0.99].masks, two[0.99].masks))
    assert four[0.90].sparsity == two[0.90].sparsity
    for a, b in zip(four[0.90].masks, two[0.90].masks):
        np.testing.assert_array_equal(a, b), "the first target is reached by the same path"


def test_the_cache_key_separates_execution_paths_and_group_sizes():
    """Scores from different arithmetic must never collide in one cache entry."""
    cfg = TrainConfig(dataset="mnist", epochs=1)
    rng = np.random.default_rng(0)
    from nullsplit.masks import MaskedNet

    w = rng.standard_normal((8, 5))
    net = MaskedNet.build([np.abs(w) > 0.5], [w])
    keys = {structure_key(net, cfg, tag) for tag in ("sequential", "batched64", "batched128")}
    assert len(keys) == 3


@needs_data
@needs_cuda
@pytest.mark.slow
def test_the_decomposition_runs_end_to_end_on_a_real_mask(cfg, ds, tmp_path):
    """The whole pipeline on one cheap cell: structures built, trained, decomposed, identity closed."""
    net = build_mask("magnitude", 0.95, cfg, ds)
    scorer = TrainingScorer(
        cfg, tmp_path / "c.jsonl", ds, verbose=False, batched=True, models_per_batch=16
    )
    nulls = [MASK_SHUFFLE_LITERAL.rewiring(net, i) for i in range(8)]
    matched = [MASK_SHUFFLE_LITERAL.weight_rule(net, 10_000 + j) for j in range(6)]
    scorer.score_many([net] + nulls + matched)

    r = decompose(
        net, scorer, MASK_SHUFFLE_LITERAL,
        n_nulls=8, n_draws=6, n_perm=2000,
        null_scores=scorer.score_many(nulls),
        matched_scores=scorer.score_many(matched),
    )
    assert r.closes()
    assert scorer.n_runs == 15, "decompose should have re-used the pre-scored structures"
    assert np.isfinite(r.z_naive) and np.isfinite(r.z_wiring)


def test_sequential_scorer_persists_each_run_before_the_next(tmp_path, monkeypatch):
    """Kill the third run of a cell; the first two must already be in the cache file."""
    from nullsplit import pruning as pr
    from nullsplit.masks import MaskedNet

    cfg = TrainConfig(dataset="mnist", epochs=1)
    calls = {"n": 0}

    def fake_train(net, cfg_, ds_, return_metrics=False, **kw):
        calls["n"] += 1
        if calls["n"] == 3:
            raise RuntimeError("simulated kill")
        return {"accuracy": 0.9 + 0.001 * calls["n"], "loss": 0.3}

    monkeypatch.setattr(pr, "train_and_score", fake_train)
    rng = np.random.default_rng(0)
    nets = [MaskedNet((np.ones((4, 3), bool),), (rng.standard_normal((4, 3)),)) for _ in range(3)]

    class FakeDS:
        name = "mnist"

    cache = tmp_path / "scores.jsonl"
    scorer = pr.TrainingScorer(cfg, cache_path=cache, ds=FakeDS(), verbose=False, batched=False)
    with pytest.raises(RuntimeError):
        scorer.score_many(nets)
    lines = [l for l in cache.read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(lines) == 2, "two finished runs must be on disk before the third started"

    # and a fresh scorer resumes: only the third structure is trained
    calls["n"] = 10  # past the failing call
    scorer2 = pr.TrainingScorer(cfg, cache_path=cache, ds=FakeDS(), verbose=False, batched=False)
    scorer2.score_many(nets)
    assert scorer2.n_runs == 1 and scorer2.n_hits == 2
