"""Late rewinding and the resumable IMP path.

The first two tests guard the score cache: the ``rewind_steps`` field of ``TrainConfig`` must
not change the fingerprint of any config that does not use it, or every cached MNIST score
becomes unreachable. The golden values are the fingerprints of configs without the field.
"""
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

torch = pytest.importorskip("torch")

from nullsplit import pruning  # noqa: E402
from nullsplit.masks import MaskedNet  # noqa: E402
from nullsplit.pruning import TrainConfig, build_imp_masks, train_and_score  # noqa: E402

GOLDEN_DEFAULT = "057daf019eae16f39e9eddba"
GOLDEN_SEED_ONE = "8abb1bf8aba115f198b1c72b"


def test_default_fingerprint_is_unchanged_by_the_rewind_field():
    """Default configs must hash to the golden values computed without rewind_steps.

    If this fails, the cache is orphaned.
    """
    assert TrainConfig().fingerprint() == GOLDEN_DEFAULT
    assert TrainConfig(init_seed=1, data_seed=1).fingerprint() == GOLDEN_SEED_ONE


def test_a_nonzero_rewind_gets_its_own_fingerprint():
    assert TrainConfig(rewind_steps=1000).fingerprint() != TrainConfig().fingerprint()
    assert TrainConfig(rewind_steps=1000).fingerprint() != TrainConfig(rewind_steps=999).fingerprint()


def test_rewind_state_refuses_a_zero_rewind():
    with pytest.raises(ValueError):
        pruning.rewind_state(TrainConfig(), ds=None)


@pytest.fixture(scope="module")
def mnist():
    cfg = TrainConfig(dataset="mnist", epochs=1)
    try:
        return pruning.load_dataset(cfg.dataset, cfg.resolved_device())
    except Exception as exc:  # pragma: no cover - MNIST not available
        pytest.skip(f"MNIST unavailable: {exc}")


@pytest.mark.slow
def test_rewound_training_is_deterministic_and_reuses_its_checkpoint(mnist, tmp_path):
    cfg = TrainConfig(dataset="mnist", epochs=1, rewind_steps=50)
    pruning._REWIND_MEMO.clear()
    pruning.REWIND_CACHE_DIR = tmp_path
    net = pruning.initial_masked_net(pruning.build_model(cfg, mnist))
    a = train_and_score(net, cfg, mnist)
    files = sorted(tmp_path.glob("rewind_*.pt"))
    assert len(files) == 1, "theta_k should be written once"
    pruning._REWIND_MEMO.clear()
    b = train_and_score(net, cfg, mnist)
    assert a == b
    assert sorted(tmp_path.glob("rewind_*.pt")) == files, "the checkpoint was reused, not rebuilt"
    plain = train_and_score(net, TrainConfig(dataset="mnist", epochs=1), mnist)
    assert plain != a, "rewinding must change the run, or it is not doing anything"


@pytest.mark.slow
def test_every_structure_starts_from_the_same_theta_k(mnist, tmp_path):
    """The non-prunable state is shared: two structures see the same biases and BN buffers."""
    cfg = TrainConfig(dataset="mnist", epochs=1, rewind_steps=30)
    pruning._REWIND_MEMO.clear()
    pruning.REWIND_CACHE_DIR = tmp_path
    state = pruning.rewind_state(cfg, mnist)["state_dict"]
    weights = pruning.rewind_weights(cfg, mnist)
    model = pruning.build_model(cfg, mnist)
    model.load_state_dict(state)
    for (name, p), w in zip(pruning.prunable_parameters(model), weights):
        np.testing.assert_allclose(p.detach().cpu().numpy(), w, rtol=0, atol=1e-6)
    assert any("bias" in k for k in state), "biases travel with theta_k"


@pytest.mark.slow
def test_imp_path_resumes_from_its_progress_file(mnist, tmp_path, monkeypatch):
    """Kill the path after two rounds; the resumed run must produce identical masks."""
    cfg = TrainConfig(dataset="mnist", epochs=1)
    targets = [0.36, 0.6]  # 0.8, 0.64 | 0.512, 0.4096 -> 0.4: four rounds, two per target
    pruning._REWIND_MEMO.clear()
    uninterrupted = build_imp_masks(targets, cfg, mnist, cache_dir=tmp_path / "clean")

    calls = {"n": 0}
    real = pruning.train_and_score

    def dying(*args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 3:
            raise RuntimeError("simulated kill")
        return real(*args, **kwargs)

    monkeypatch.setattr(pruning, "train_and_score", dying)
    with pytest.raises(RuntimeError):
        build_imp_masks(targets, cfg, mnist, cache_dir=tmp_path / "killed")
    assert list((tmp_path / "killed").glob("*_progress.npz")), "progress file after the kill"
    monkeypatch.setattr(pruning, "train_and_score", real)
    resumed = build_imp_masks(targets, cfg, mnist, cache_dir=tmp_path / "killed")
    assert not list((tmp_path / "killed").glob("*_progress.npz")), "progress file removed at the end"
    for t in targets:
        for a, b in zip(uninterrupted[t].masks, resumed[t].masks):
            assert np.array_equal(a, b)
    assert calls["n"] == 3, "the kill happened on the third training run"


# Learning-rate rewinding (Renda, Frankle and Carbin 2020): the survivors keep their trained
# values and only the schedule restarts.


def test_the_rewind_mode_field_leaves_every_existing_fingerprint_alone():
    assert TrainConfig(rewind_mode="weight").fingerprint() == GOLDEN_DEFAULT
    assert TrainConfig(rewind_mode="lr").fingerprint() != GOLDEN_DEFAULT
    with pytest.raises(ValueError):
        TrainConfig(rewind_mode="lr", rewind_steps=1000)
    with pytest.raises(ValueError):
        TrainConfig(rewind_mode="fine-tune")


def test_a_carried_state_is_part_of_the_cache_key_and_a_domain_is_not():
    net = MaskedNet.build([np.ones((3, 2), bool)], [np.arange(6.0).reshape(3, 2)])
    cfg = TrainConfig()
    plain = pruning.structure_key(net, cfg)
    assert pruning.structure_key(MaskedNet(net.masks, net.weights, net.masks), cfg) == plain
    state = {"fc.bias": np.zeros(3, dtype=np.float32)}
    other = {"fc.bias": np.ones(3, dtype=np.float32)}
    keyed = pruning.structure_key(MaskedNet(net.masks, net.weights, None, state), cfg)
    assert keyed != plain
    assert keyed != pruning.structure_key(MaskedNet(net.masks, net.weights, None, other), cfg)


def _same_structure(a: MaskedNet, b: MaskedNet) -> bool:
    return (
        all(np.array_equal(x, y) for x, y in zip(a.masks, b.masks))
        and all(np.array_equal(x, y) for x, y in zip(a.weights, b.weights))
        and all(np.array_equal(x, y) for x, y in zip(a.domain, b.domain))
        and set(a.state) == set(b.state)
        and all(np.array_equal(a.state[k], b.state[k]) for k in a.state)
    )


@pytest.mark.slow
def test_learning_rate_rewinding_carries_the_previous_round_forward(mnist, tmp_path, monkeypatch):
    """Each target carries the trained weights of the round that cut it, on that round's
    support, with the network's state; the archive and the progress file round-trip it; the
    carried state changes the run; and the null family stays inside the domain."""
    cfg = TrainConfig(dataset="mnist", epochs=1, rewind_mode="lr")
    pruning._REWIND_MEMO.clear()
    targets = [0.36, 0.6]  # four rounds, two per target
    out = build_imp_masks(targets, cfg, mnist, cache_dir=tmp_path / "lrr")
    dense = pruning.initial_masked_net(pruning.build_model(cfg, mnist))
    for t in targets:
        net = out[t]
        assert net.domain is not None and net.state is not None
        assert sum(int(m.sum()) for m in net.masks) < sum(int(d.sum()) for d in net.domain)
        for m, d, w, w0 in zip(net.masks, net.domain, net.weights, dense.weights):
            assert not np.any(m & ~d)
            assert np.all(w[~d] == 0), "no weight outside the previous round's support"
            assert not np.allclose(w[d], w0[d]), "trained values, not the initialization"
        assert any("bias" in k for k in net.state)
    assert sum(int(d.sum()) for d in out[0.36].domain) > sum(int(d.sum()) for d in out[0.6].domain)

    # The archive round-trips, carrier included.
    again = build_imp_masks(targets, cfg, mnist, cache_dir=tmp_path / "lrr")
    assert all(_same_structure(out[t], again[t]) for t in targets)

    # A kill after two rounds resumes from the progress file to the same structures.
    calls = {"n": 0}
    real = pruning.train_and_score

    def dying(*args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 3:
            raise RuntimeError("simulated kill")
        return real(*args, **kwargs)

    monkeypatch.setattr(pruning, "train_and_score", dying)
    with pytest.raises(RuntimeError):
        build_imp_masks(targets, cfg, mnist, cache_dir=tmp_path / "killed")
    monkeypatch.setattr(pruning, "train_and_score", real)
    resumed = build_imp_masks(targets, cfg, mnist, cache_dir=tmp_path / "killed")
    assert all(_same_structure(out[t], resumed[t]) for t in targets)

    # Scoring is deterministic, and the carried state is part of what is scored.
    net = out[0.6]
    a = train_and_score(net, cfg, mnist)
    assert train_and_score(net, cfg, mnist) == a
    assert train_and_score(MaskedNet(net.masks, net.weights, net.domain), cfg, mnist) != a

    from nullsplit.masks import MASK_SHUFFLE_EXACT

    rewired = MASK_SHUFFLE_EXACT.rewiring(net, 0)
    matched = MASK_SHUFFLE_EXACT.weight_rule(net, 0)
    MASK_SHUFFLE_EXACT.validate(net, rewired, matched)
    assert rewired.state is net.state and matched.state is net.state
    with pytest.raises(NotImplementedError):
        pruning.train_batched([net], cfg, mnist)


def test_a_masks_only_archive_gives_the_same_masks_and_rebuilt_weights(mnist, tmp_path):
    """An IMP archive stripped of its weights loads the same masks, and the weights the masks carry
    are rebuilt from the configuration, here the initialization."""
    cfg = TrainConfig(dataset="mnist", epochs=1)
    base = pruning.initial_masked_net(pruning.build_model(cfg, mnist))
    rng = np.random.default_rng(0)
    masks = [rng.random(m.shape) < 0.2 for m in base.masks]
    tag = f"imp_{cfg.fingerprint()}_r0.2_t0.8"
    full, slim = tmp_path / "full", tmp_path / "slim"
    full.mkdir()
    slim.mkdir()
    blob = {"n_layers": np.array(len(masks)), "targets": np.array("0.8")}
    for i, (w, m) in enumerate(zip(base.weights, masks)):
        blob[f"w{i}"] = w
        blob[f"m0_{i}"] = m
    np.savez_compressed(full / f"{tag}.npz", **blob)
    pruning.strip_imp_weights(full / f"{tag}.npz", slim / f"{tag}.npz")
    with np.load(slim / f"{tag}.npz") as z:
        assert not [k for k in z.files if k.startswith("w")]
    a = build_imp_masks([0.8], cfg, mnist, cache_dir=full)[0.8]
    b = build_imp_masks([0.8], cfg, mnist, cache_dir=slim)[0.8]
    for x, y in zip(a.masks, b.masks):
        np.testing.assert_array_equal(x, y)
    for x, y in zip(a.weights, b.weights):
        np.testing.assert_array_equal(x, y)


def test_an_archive_from_learning_rate_rewinding_keeps_its_weights(tmp_path):
    """Trained weights are not determined by the configuration, so stripping them is refused."""
    path = tmp_path / "lrr.npz"
    np.savez_compressed(path, n_layers=np.array(1), targets=np.array("0.8"),
                        m0_0=np.ones((2, 2), bool), w0_0=np.ones((2, 2)), d0_0=np.ones((2, 2), bool))
    with pytest.raises(ValueError, match="learning-rate rewinding"):
        pruning.strip_imp_weights(path, tmp_path / "out.npz")
