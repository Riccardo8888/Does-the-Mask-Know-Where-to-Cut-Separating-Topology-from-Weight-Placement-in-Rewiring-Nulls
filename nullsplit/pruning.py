r"""Case study A: the scorer for pruning at initialization.

:mod:`nullsplit.masks` supplies the null families for a pruning mask. This module supplies the
score: train the masked network and read its test accuracy or test loss. Together they make
Frankle et al.'s layerwise-rearranging ablation (ICLR 2021) an instance of the decomposition, so
the accuracy gap it reports splits into

    z_wiring     the wiring term, from where the mask cuts
    delta_omega  the placement term, from which weight values the mask keeps

Everything outside the prunable weights is held fixed. Biases and batch-norm parameters are not
pruned, not permuted, and not re-seeded; they come from one fixed initialization shared by the
real structure, every null and every matched draw. So does the data order. A
:class:`~nullsplit.masks.MaskedNet` therefore determines the run completely. Two runs of the
same structure return the same number, so the score is a deterministic function of the
structure, as the decomposition assumes. Under learning-rate rewinding the fixed state is the
previous pruning round's trained state rather than the initialization, and it travels with the
structure (``MaskedNet.state``); every structure in the comparison carries the same one.

The permutation is within a layer, which makes the matched draws valid. Every initializer used
here draws a layer's weights i.i.d., so permuting values inside a layer preserves their
distribution. The real mask carrying permuted weights is then a draw from "this mask, a typical
magnitude multiset", and the null carrying fixed weights is a draw from "a random mask, a
typical magnitude multiset", because a uniformly shuffled mask also retains a uniformly random
subset. The two sides differ only in the spatial pattern of the mask.

The saliency methods follow the unified implementations of Tanaka et al. (the SynFlow release),
which are the versions commonly benchmarked; SNIP, GraSP and SynFlow are each ambiguous
somewhere in their original statement. Where an implementation here differs from the original
paper, the docstring of that method says so.

Torch is an optional dependency of the package. Importing this module requires it; nothing else
in :mod:`nullsplit` does.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Sequence

# Pin BLAS threads to one before torch is imported, so that parallel workers do not
# oversubscribe the cores. A caller can opt out by setting these variables beforehand.
for _var in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ.setdefault(_var, "1")

import numpy as np

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except ImportError as exc:  # pragma: no cover - exercised only without torch installed
    raise ImportError(
        "nullsplit.pruning needs torch. Install it with `pip install nullsplit[torch]`, or "
        "keep using the rest of the package, which does not."
    ) from exc

from .masks import MaskedNet, magnitude_atypicality, placement_atypicality

__all__ = [
    "DATA_ROOT",
    "TrainConfig",
    "Dataset",
    "load_dataset",
    "build_model",
    "configure_backend",
    "prunable_parameters",
    "initial_masked_net",
    "SALIENCY_METHODS",
    "saliency_scores",
    "global_mask",
    "build_mask",
    "build_imp_masks",
    "strip_imp_weights",
    "layer_density",
    "train_and_score",
    "train_batched",
    "structure_key",
    "TrainingScorer",
]


#: Where the image datasets live, outside the project tree by default (CIFAR-10 alone is about
#: 170 MB). ``NULLSPLIT_DATA`` overrides it.
DATA_ROOT = Path(
    os.environ.get("NULLSPLIT_DATA", Path.home() / ".cache" / "nullsplit" / "data")
)


# --------------------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class TrainConfig:
    """Everything that decides what a score means, in one hashable object.

    The cache key for a score is this object plus the structure, so any field changed here
    invalidates stored results rather than silently mixing two protocols in one table.

    Defaults follow ``open_lth``, the codebase of Frankle et al., so the networks and training
    schedules are the ones used in their experiments.
    """

    dataset: str = "mnist"
    model: str = "lenet_300_100"

    epochs: int = 40
    batch_size: int = 128
    optimizer: str = "sgd"
    lr: float = 0.1
    momentum: float = 0.0
    weight_decay: float = 0.0
    #: Epochs at whose start lr is multiplied by ``gamma``. Empty means a constant lr.
    milestones: tuple[int, ...] = ()
    gamma: float = 0.1

    #: Seeds everything that is not the structure: biases, batch-norm parameters, data order.
    #: Shared by every run so that structures are compared under identical conditions.
    init_seed: int = 0
    data_seed: int = 0

    #: The accelerator. It is part of the fingerprint because scores differ in the third decimal
    #: between device types, so runs on different device types must not be pooled in one
    #: comparison. ``NULLSPLIT_DEVICE`` sets the default for a whole process, tests included. A
    #: machine without CUDA should set it (for example to ``mps`` on Apple silicon, or ``cpu``);
    #: otherwise :meth:`resolved_device` falls back to the CPU while the runs are stored under
    #: the ``cuda`` key. Unset, the default is ``cuda``.
    device: str = field(default_factory=lambda: os.environ.get("NULLSPLIT_DEVICE", "cuda"))
    #: float32 matmul precision. "high" turns on TF32 on Ampere and later, which is roughly a
    #: 2x speedup on the LeNet matmuls and is applied identically to every run in a comparison.
    matmul_precision: str = "high"
    deterministic: bool = True
    augment: bool = True
    eval_batch_size: int = 2000

    #: Late rewinding, in optimizer steps. Zero is the original lottery-ticket procedure and the
    #: MNIST setting: every structure starts from ``theta_0``. A positive ``k`` trains the dense
    #: network for ``k`` steps once, caches that whole state (weights, biases, batch-norm
    #: statistics), and treats ``theta_k`` as the initialization: IMP rewinds to it, the null
    #: shuffles the mask over it, the matched side permutes it, and every scored run starts from
    #: it with the schedule already at step ``k``. Frankle et al. use ``k = 1000`` for ResNet-20,
    #: the iteration at which rewinding accuracy saturates. Under late rewinding the weight
    #: multiset that the decomposition holds fixed is therefore ``theta_k``, not ``theta_0``.
    rewind_steps: int = 0

    #: How one pruning round hands its weights to the next. ``"weight"`` rewinds the survivors to
    #: ``theta_k`` (iteration zero, or ``rewind_steps``), the lottery-ticket procedure, and every
    #: structure carries ``theta_k``. ``"lr"`` is learning-rate rewinding (Renda, Frankle and
    #: Carbin, ICLR 2020): the survivors keep their trained values and only the learning-rate
    #: schedule restarts, so the multiset a structure carries is the previous round's trained
    #: weights on the previous round's support, and the rest of the network (biases, batch-norm
    #: parameters and statistics) is the previous round's too, shared by every structure in the
    #: comparison. Only IMP has rounds, so only IMP cells can use it, and ``rewind_steps`` must be
    #: zero, since the procedure has no ``theta_k``. Su et al. (NeurIPS 2020, Table 3) found the
    #: weight shuffle on a fixed mask hurts these tickets most, so this is where the placement
    #: term is predicted to be largest.
    rewind_mode: str = "weight"

    def __post_init__(self):
        if self.rewind_mode not in ("weight", "lr"):
            raise ValueError(f"rewind_mode must be 'weight' or 'lr', got {self.rewind_mode!r}")
        if self.rewind_mode == "lr" and self.rewind_steps != 0:
            raise ValueError(
                "learning-rate rewinding has no theta_k: rewind_steps must be 0 under rewind_mode='lr'"
            )

    def fingerprint(self) -> str:
        blob = asdict(self)
        # A field that holds its default value is left out of the hash, so configs that do not
        # use it keep the keys of the stored scores. Do not remove a line from this block.
        if blob.get("rewind_steps", 0) == 0:
            blob.pop("rewind_steps", None)
        if blob.get("rewind_mode", "weight") == "weight":
            blob.pop("rewind_mode", None)
        blob = json.dumps(blob, sort_keys=True, default=list).encode()
        return hashlib.blake2b(blob, digest_size=12).hexdigest()

    def resolved_device(self) -> str:
        if self.device == "cuda" and not torch.cuda.is_available():
            return "cpu"
        return self.device


# --------------------------------------------------------------------------------------
# Data, resident on the GPU
# --------------------------------------------------------------------------------------


@dataclass
class Dataset:
    """A whole image dataset held on the accelerator.

    A thousand short training runs spend more time in the input pipeline than in the network if
    the pipeline is a ``DataLoader``. Both datasets here fit in a fraction of a GB, so they are
    uploaded once and indexed directly, which removes the host round trip entirely.
    """

    name: str
    train_x: "torch.Tensor"
    train_y: "torch.Tensor"
    test_x: "torch.Tensor"
    test_y: "torch.Tensor"
    mean: "torch.Tensor"
    std: "torch.Tensor"
    input_shape: tuple[int, ...]
    n_classes: int
    is_image: bool

    def normalize(self, x: "torch.Tensor") -> "torch.Tensor":
        return (x.float() / 255.0 - self.mean) / self.std


_DATASET_CACHE: dict[tuple, Dataset] = {}


def load_dataset(name: str, device: str = "cuda", root: Path | None = None) -> Dataset:
    """Load MNIST, CIFAR-10 or CIFAR-100 onto ``device``, cached per process.

    Pixels are kept as uint8 and normalized per batch. That costs one cheap elementwise pass and
    saves a factor of four in memory over storing normalized floats, which leaves room on a
    small accelerator for the augmentation's index gather.
    """
    key = (name, device, str(root))
    if key in _DATASET_CACHE:
        return _DATASET_CACHE[key]

    import torchvision

    root = Path(root or DATA_ROOT)
    name = name.lower()

    if name == "mnist":
        tr = torchvision.datasets.MNIST(str(root / "mnist"), train=True, download=True)
        te = torchvision.datasets.MNIST(str(root / "mnist"), train=False, download=True)
        train_x = tr.data.clone().unsqueeze(1)  # [N,1,28,28] uint8
        test_x = te.data.clone().unsqueeze(1)
        train_y, test_y = tr.targets.clone(), te.targets.clone()
        mean = torch.tensor([0.1307]).view(1, 1, 1, 1)
        std = torch.tensor([0.3081]).view(1, 1, 1, 1)
        input_shape, n_classes = (1, 28, 28), 10
    elif name in ("cifar10", "cifar-10"):
        tr = torchvision.datasets.CIFAR10(str(root / "cifar10"), train=True, download=True)
        te = torchvision.datasets.CIFAR10(str(root / "cifar10"), train=False, download=True)
        train_x = torch.from_numpy(tr.data).permute(0, 3, 1, 2).contiguous()
        test_x = torch.from_numpy(te.data).permute(0, 3, 1, 2).contiguous()
        train_y = torch.tensor(tr.targets, dtype=torch.long)
        test_y = torch.tensor(te.targets, dtype=torch.long)
        mean = torch.tensor([0.4914, 0.4822, 0.4465]).view(1, 3, 1, 1)
        std = torch.tensor([0.2470, 0.2435, 0.2616]).view(1, 3, 1, 1)
        input_shape, n_classes = (3, 32, 32), 10
    elif name in ("cifar100", "cifar-100"):
        tr = torchvision.datasets.CIFAR100(str(root / "cifar100"), train=True, download=True)
        te = torchvision.datasets.CIFAR100(str(root / "cifar100"), train=False, download=True)
        train_x = torch.from_numpy(tr.data).permute(0, 3, 1, 2).contiguous()
        test_x = torch.from_numpy(te.data).permute(0, 3, 1, 2).contiguous()
        train_y = torch.tensor(tr.targets, dtype=torch.long)
        test_y = torch.tensor(te.targets, dtype=torch.long)
        mean = torch.tensor([0.5071, 0.4865, 0.4409]).view(1, 3, 1, 1)
        std = torch.tensor([0.2673, 0.2564, 0.2762]).view(1, 3, 1, 1)
        input_shape, n_classes = (3, 32, 32), 100
    else:
        raise ValueError(f"unknown dataset {name!r}; expected 'mnist', 'cifar10' or 'cifar100'")

    ds = Dataset(
        name=name,
        train_x=train_x.to(device),
        train_y=train_y.to(device),
        test_x=test_x.to(device),
        test_y=test_y.to(device),
        mean=mean.to(device),
        std=std.to(device),
        input_shape=input_shape,
        n_classes=n_classes,
        is_image=True,
    )
    _DATASET_CACHE[key] = ds
    return ds


def _augment_batch(x: "torch.Tensor", gen: "torch.Generator") -> "torch.Tensor":
    """Random 32x32 crop from a 4-pixel zero pad, plus a random horizontal flip.

    The standard CIFAR augmentation, done on the accelerator for a whole batch at once. The crop
    is an index gather rather than a loop over the batch, which keeps it cheap next to the
    network it feeds.
    """
    b, c, h, w = x.shape
    dev = x.device
    pad = 4
    xp = F.pad(x, (pad, pad, pad, pad))
    off_i = torch.randint(0, 2 * pad + 1, (b,), device=dev, generator=gen)
    off_j = torch.randint(0, 2 * pad + 1, (b,), device=dev, generator=gen)
    rows = off_i[:, None] + torch.arange(h, device=dev)[None, :]
    cols = off_j[:, None] + torch.arange(w, device=dev)[None, :]
    bi = torch.arange(b, device=dev)[:, None, None, None]
    ci = torch.arange(c, device=dev)[None, :, None, None]
    out = xp[bi, ci, rows[:, None, :, None], cols[:, None, None, :]]
    flip = torch.rand(b, device=dev, generator=gen) < 0.5
    return torch.where(flip[:, None, None, None], out.flip(-1), out)


# --------------------------------------------------------------------------------------
# Models
# --------------------------------------------------------------------------------------


class LeNet300100(nn.Module):
    """The 784-300-100-10 MLP, ``open_lth``'s ``mnist_lenet_300_100``."""

    def __init__(self, input_shape=(1, 28, 28), n_classes=10, widths=(300, 100)):
        super().__init__()
        n_in = int(np.prod(input_shape))
        sizes = [n_in, *widths]
        self.hidden = nn.ModuleList(
            nn.Linear(sizes[i], sizes[i + 1]) for i in range(len(widths))
        )
        self.fc = nn.Linear(sizes[-1], n_classes)

    def forward(self, x):
        x = x.flatten(1)
        for layer in self.hidden:
            x = F.relu(layer(x))
        return self.fc(x)


class _BasicBlock(nn.Module):
    """``open_lth``'s CIFAR ResNet block: a 1x1 convolution shortcut when the shape changes.

    He et al.'s CIFAR ResNet uses the parameter-free option-A shortcut. ``open_lth``, the
    codebase of Frankle et al., uses option B, and so does this block.
    """

    def __init__(self, f_in: int, f_out: int, downsample: bool = False):
        super().__init__()
        stride = 2 if downsample else 1
        self.conv1 = nn.Conv2d(f_in, f_out, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(f_out)
        self.conv2 = nn.Conv2d(f_out, f_out, 3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(f_out)
        if downsample or f_in != f_out:
            self.shortcut = nn.Sequential(
                nn.Conv2d(f_in, f_out, 1, stride=2, bias=False), nn.BatchNorm2d(f_out)
            )
        else:
            self.shortcut = nn.Sequential()

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return F.relu(out + self.shortcut(x))


class CifarResNet(nn.Module):
    """ResNet-20 for CIFAR, ``open_lth``'s ``cifar_resnet_20``."""

    def __init__(self, plan=((16, 3), (32, 3), (64, 3)), n_classes=10, in_channels=3):
        super().__init__()
        current = plan[0][0]
        self.conv = nn.Conv2d(in_channels, current, 3, stride=1, padding=1, bias=False)
        self.bn = nn.BatchNorm2d(current)
        blocks = []
        for i, (width, depth) in enumerate(plan):
            for j in range(depth):
                blocks.append(_BasicBlock(current, width, downsample=(i > 0 and j == 0)))
                current = width
        self.blocks = nn.Sequential(*blocks)
        self.fc = nn.Linear(plan[-1][0], n_classes)

    def forward(self, x):
        out = F.relu(self.bn(self.conv(x)))
        out = self.blocks(out)
        out = F.avg_pool2d(out, out.shape[3]).flatten(1)
        return self.fc(out)


#: ``open_lth``'s ``cifar_vgg_16`` plan: output channels of each 3x3 convolution, "M" for a 2x2
#: max pool.
VGG16_PLAN = (64, 64, "M", 128, 128, "M", 256, 256, 256, "M", 512, 512, 512, "M", 512, 512, 512)


class CifarVGG(nn.Module):
    """VGG for CIFAR, ``open_lth``'s ``cifar_vgg``: 3x3 convolutions with biases, each followed
    by batch norm and ReLU, 2x2 max pools between stages, a 2x2 average pool, and one linear
    output layer."""

    def __init__(self, plan=VGG16_PLAN, n_classes=10, in_channels=3):
        super().__init__()
        layers = []
        filters = in_channels
        for spec in plan:
            if spec == "M":
                layers.append(nn.MaxPool2d(kernel_size=2, stride=2))
            else:
                layers.extend([nn.Conv2d(filters, spec, kernel_size=3, padding=1),
                               nn.BatchNorm2d(spec), nn.ReLU()])
                filters = spec
        self.layers = nn.Sequential(*layers)
        self.fc = nn.Linear(filters, n_classes)

    def forward(self, x):
        out = self.layers(x)
        out = F.avg_pool2d(out, 2).flatten(1)
        return self.fc(out)


def _init_weights(module: nn.Module) -> None:
    """``open_lth``'s initializer: Kaiming normal on every conv and linear, unit batch norm."""
    if isinstance(module, (nn.Linear, nn.Conv2d)):
        nn.init.kaiming_normal_(module.weight)
        if module.bias is not None:
            nn.init.zeros_(module.bias)
    elif isinstance(module, nn.BatchNorm2d):
        nn.init.ones_(module.weight)
        nn.init.zeros_(module.bias)


def configure_backend(cfg: TrainConfig) -> None:
    """Put the process into the numerical mode ``cfg`` asks for.

    Call this before anything that does floating-point work on the accelerator, which means
    mask construction as well as training.

    ``torch.set_float32_matmul_precision`` is process-global. If only the trainers set it,
    whether a mask is built under TF32 would depend on whether anything had trained earlier in
    the same process. Saliency scores near the threshold are sensitive to that setting; SNIP
    masks built from the same seed under TF32 and at full precision differ in a handful of
    near-threshold weights. The mask would then depend on call order even with every seed
    fixed, so every entry point that builds or trains a structure calls this first.
    """
    if cfg.matmul_precision:
        torch.set_float32_matmul_precision(cfg.matmul_precision)
    torch.backends.cudnn.deterministic = bool(cfg.deterministic)
    torch.backends.cudnn.benchmark = not bool(cfg.deterministic)


def build_model(cfg: TrainConfig, ds: Dataset) -> nn.Module:
    """Construct the configured architecture with the configured initialization.

    Seeded by ``cfg.init_seed`` alone, so every structure in a comparison inherits the same
    biases and batch-norm parameters. Only the prunable weights are ever overwritten from a
    :class:`~nullsplit.masks.MaskedNet`, which is what keeps the comparison paired.
    """
    torch.manual_seed(cfg.init_seed)
    name = cfg.model.lower()
    if name in ("lenet_300_100", "lenet"):
        model = LeNet300100(ds.input_shape, ds.n_classes)
    elif name in ("resnet20", "resnet_20", "cifar_resnet_20"):
        model = CifarResNet(((16, 3), (32, 3), (64, 3)), ds.n_classes, ds.input_shape[0])
    elif name in ("resnet8", "cifar_resnet_8"):
        model = CifarResNet(((16, 1), (32, 1), (64, 1)), ds.n_classes, ds.input_shape[0])
    elif name in ("vgg16", "vgg_16", "cifar_vgg_16"):
        model = CifarVGG(VGG16_PLAN, ds.n_classes, ds.input_shape[0])
    else:
        raise ValueError(f"unknown model {cfg.model!r}")
    model.apply(_init_weights)
    return model.to(cfg.resolved_device())


def prunable_parameters(model: nn.Module) -> list[tuple[str, "torch.nn.Parameter"]]:
    """The weights a pruning method ranks: every conv and linear weight, in module order.

    Biases and batch-norm parameters are excluded, which is what every method under test does.
    The order is fixed by ``named_modules`` and is the order a
    :class:`~nullsplit.masks.MaskedNet`'s layers are in.
    """
    out = []
    for name, module in model.named_modules():
        if isinstance(module, (nn.Linear, nn.Conv2d)):
            out.append((f"{name}.weight" if name else "weight", module.weight))
    return out


def initial_masked_net(model: nn.Module) -> MaskedNet:
    """A :class:`~nullsplit.masks.MaskedNet` of the model's weights with nothing pruned."""
    params = [p for _, p in prunable_parameters(model)]
    weights = [p.detach().cpu().numpy().astype(np.float64) for p in params]
    masks = [np.ones_like(w, dtype=bool) for w in weights]
    return MaskedNet(tuple(masks), tuple(weights))


def load_into_model(model: nn.Module, net: MaskedNet) -> list["torch.Tensor"]:
    """Write a structure's weights into ``model`` and return its masks as device tensors.

    Only the prunable weights are touched. The returned masks are what the training loop applies
    to gradients and to the parameters after every step.
    """
    params = [p for _, p in prunable_parameters(model)]
    if len(params) != len(net.masks):
        raise ValueError(
            f"{len(net.masks)} masked layers against {len(params)} prunable parameters in "
            f"{type(model).__name__}; the structure was built for a different architecture"
        )
    masks = []
    with torch.no_grad():
        for p, m, w in zip(params, net.masks, net.weights):
            if tuple(p.shape) != w.shape:
                raise ValueError(f"shape {w.shape} does not fit parameter of shape {tuple(p.shape)}")
            mt = torch.from_numpy(np.ascontiguousarray(m)).to(p.device)
            wt = torch.from_numpy(np.ascontiguousarray(w, dtype=np.float32)).to(p.device)
            p.copy_(wt * mt)
            masks.append(mt)
    return masks


# --------------------------------------------------------------------------------------
# Saliency: the methods under test
# --------------------------------------------------------------------------------------


def _prune_batch(ds: Dataset, cfg: TrainConfig, per_class: int = 10):
    """A class-balanced batch for the data-dependent scorers.

    Tanaka et al. score SNIP and GraSP on ``prune_dataset_ratio * n_classes`` examples, ten per
    class by default, rather than on a random minibatch. Following that keeps SNIP and GraSP
    here comparable to the results reported for them elsewhere.
    """
    dev = cfg.resolved_device()
    g = torch.Generator(device="cpu").manual_seed(cfg.init_seed + 7919)
    y = ds.train_y.cpu()
    idx = []
    for c in range(ds.n_classes):
        pool = torch.nonzero(y == c, as_tuple=False).flatten()
        pick = torch.randperm(len(pool), generator=g)[:per_class]
        idx.append(pool[pick])
    idx = torch.cat(idx).to(dev)
    return ds.normalize(ds.train_x[idx]), ds.train_y[idx]


def _scores_random(model, params, ds, cfg, seed: int):
    g = torch.Generator(device="cpu").manual_seed(seed)
    return [torch.rand(p.shape, generator=g).to(p.device) for p in params]


def _scores_magnitude(model, params, ds, cfg, seed: int):
    return [p.detach().abs().clone() for p in params]


def _scores_snip(model, params, ds, cfg, seed: int):
    """``|theta * dL/dtheta|``, the connection-sensitivity score of Lee et al."""
    x, y = _prune_batch(ds, cfg)
    model.zero_grad(set_to_none=True)
    loss = F.cross_entropy(model(x), y)
    grads = torch.autograd.grad(loss, params)
    return [(g * p.detach()).abs().clone() for g, p in zip(grads, params)]


def _scores_grasp(model, params, ds, cfg, seed: int, temperature: float = 200.0):
    """``theta * Hg``, kept largest-first.

    On the sign convention: Wang et al. score a removal by ``-theta * Hg`` and delete the
    largest, which is the same as keeping the largest ``theta * Hg``. Tanaka et al. write the
    same rule directly as a keep-score. The temperature of 200 on the logits is Wang et al.'s
    and changes the ranking.

    Both reference implementations then divide every score by ``|sum(scores)|``. That is a single
    positive scalar and the mask is a pure ranking, so it cannot move a weight across the
    threshold; the division is omitted here.
    """
    x, y = _prune_batch(ds, cfg)

    loss = F.cross_entropy(model(x) / temperature, y)
    stopped = [g.detach() for g in torch.autograd.grad(loss, params, create_graph=False)]

    loss = F.cross_entropy(model(x) / temperature, y)
    grads = torch.autograd.grad(loss, params, create_graph=True)
    gnorm = sum((g * s).sum() for g, s in zip(grads, stopped))
    hg = torch.autograd.grad(gnorm, params)

    return [(h.detach() * p.detach()).clone() for h, p in zip(hg, params)]


def _synflow_pass(model, params, input_shape: tuple[int, ...]) -> list["torch.Tensor"]:
    """One iteration of SynFlow's ``theta * dR/dtheta`` on the linearized network.

    Linearizing replaces every float parameter by its absolute value so the network computes a
    path norm, and a ones input then makes ``dR/dtheta`` the sum of path products through each
    weight. Double precision follows Tanaka et al. and is required, because the path products
    span many orders of magnitude and underflow float32 on anything deeper than a few layers.

    SynFlow is the one method here with no static score, because each of its iterations (100 by
    default) scores the network the previous iteration already pruned. Scoring once at the
    target density is a different and worse algorithm, so SynFlow is driven from
    :func:`build_mask` rather than listed in :data:`SALIENCY_METHODS`.
    """
    signs = {}
    with torch.no_grad():
        for name, p in model.state_dict().items():
            if p.is_floating_point():
                signs[name] = torch.sign(p)
                p.abs_()

    was_training = model.training
    model.eval()
    ref = next(model.parameters())
    ones = torch.ones((1, *input_shape), dtype=ref.dtype, device=ref.device)
    model.zero_grad(set_to_none=True)
    grads = torch.autograd.grad(model(ones).sum(), params)
    scores = [(g * p.detach()).abs().clone() for g, p in zip(grads, params)]

    with torch.no_grad():
        for name, p in model.state_dict().items():
            if name in signs:
                p.mul_(signs[name])
    if was_training:
        model.train()
    return scores


#: Every method that produces a static score. SynFlow is separate because it is iterative.
SALIENCY_METHODS = {
    "random": _scores_random,
    "magnitude": _scores_magnitude,
    "snip": _scores_snip,
    "grasp": _scores_grasp,
}


def saliency_scores(method: str, model, ds, cfg, seed: int = 0) -> list["torch.Tensor"]:
    """Per-weight keep-scores under ``method``. Larger means more worth keeping."""
    params = [p for _, p in prunable_parameters(model)]
    try:
        fn = SALIENCY_METHODS[method]
    except KeyError:
        raise ValueError(
            f"unknown saliency method {method!r}; have {sorted(SALIENCY_METHODS)} plus 'synflow'"
        ) from None
    return fn(model, params, ds, cfg, seed)


def global_mask(
    scores: Sequence["torch.Tensor"], density: float, previous=None
) -> list["torch.Tensor"]:
    """Keep the globally top-scoring ``density`` fraction of weights.

    Global rather than layerwise, which is what all four methods do and what makes layer collapse
    possible at extreme sparsity. Frankle et al.'s ablation then shuffles within a layer, so it
    preserves the layer proportions the method chose and tests the spatial pattern inside each
    layer rather than the allocation of weights across layers.
    """
    flat = torch.cat([s.flatten() for s in scores]).clone()
    k = int(round(density * flat.numel()))
    k = max(1, min(flat.numel(), k))

    if previous is not None:
        # Exclude already-pruned positions from the ranking outright rather than intersecting
        # afterwards. SynFlow zeroes a pruned weight, so its score is exactly zero, and if enough
        # surviving weights also score zero the k-th largest score is zero too and a tie-break by
        # index would hand slots to dead positions. Intersecting afterwards would then silently
        # return fewer than k survivors and the achieved sparsity would drift below the target.
        alive = torch.cat([p.flatten() for p in previous])
        flat = flat.masked_fill(~alive, float("-inf"))
        k = min(k, int(alive.sum()))

    threshold = torch.topk(flat, k, sorted=True).values[-1]
    masks = [(s >= threshold) for s in scores]
    if previous is not None:
        masks = [m & p for m, p in zip(masks, previous)]

    if sum(int(m.sum()) for m in masks) != k:
        # Ties at the threshold overshoot. Break them by score order with a stable index rule so
        # the mask is a deterministic function of the scores rather than of topk's tie handling.
        order = torch.argsort(flat, descending=True, stable=True)
        keep_flat = torch.zeros(flat.numel(), dtype=torch.bool, device=flat.device)
        keep_flat[order[:k]] = True
        masks, off = [], 0
        for s in scores:
            n = s.numel()
            masks.append(keep_flat[off : off + n].reshape(s.shape))
            off += n
    return masks


def build_mask(
    method: str,
    sparsity: float,
    cfg: TrainConfig,
    ds: Dataset | None = None,
    seed: int = 0,
    synflow_iterations: int = 100,
) -> MaskedNet:
    """Run a pruning-at-initialization method and return the structure it produces.

    Parameters
    ----------
    method : str
        One of ``random``, ``magnitude``, ``snip``, ``grasp``, ``synflow``.
    sparsity : float
        Fraction of prunable weights removed, globally. 0.98 means 2% survive.
    seed : int
        Only ``random`` uses it. Kept in the signature so a caller can sweep mask seeds
        uniformly.

    Returns
    -------
    MaskedNet
        Masks and the untouched initialization, ready to score or to hand to a null family.
    """
    if not 0.0 <= sparsity < 1.0:
        raise ValueError(f"sparsity must be in [0, 1), got {sparsity}")
    if method == "imp":
        raise ValueError(
            "IMP masks come off an iterative training path, not a single scoring pass. Use "
            "build_imp_masks, which returns every target sparsity from one path."
        )
    configure_backend(cfg)
    ds = ds if ds is not None else load_dataset(cfg.dataset, cfg.resolved_device())
    model = build_model(cfg, ds)
    # Eval mode throughout scoring. At initialization batch norm's running statistics are still
    # the identity, so this only stops the scoring passes from updating them, which would make
    # the mask depend on how many times the scorer happened to call forward.
    model.eval()
    params = [p for _, p in prunable_parameters(model)]
    density = 1.0 - sparsity

    if method == "synflow":
        model = model.double()
        params = [p for _, p in prunable_parameters(model)]
        original = [p.detach().clone() for p in params]
        masks = [torch.ones_like(p, dtype=torch.bool) for p in params]
        for it in range(synflow_iterations):
            step_density = density ** ((it + 1) / synflow_iterations)
            with torch.no_grad():
                for p, o, m in zip(params, original, masks):
                    p.copy_(o * m)
            scores = _synflow_pass(model, params, ds.input_shape)
            masks = global_mask(scores, step_density, previous=masks)
        with torch.no_grad():
            for p, o in zip(params, original):
                p.copy_(o)
        model = model.float()
        params = [p for _, p in prunable_parameters(model)]
    else:
        scores = saliency_scores(method, model, ds, cfg, seed)
        masks = global_mask(scores, density)

    return MaskedNet(
        tuple(m.detach().cpu().numpy().astype(bool) for m in masks),
        tuple(p.detach().float().cpu().numpy().astype(np.float64) for p in params),
    )


def layer_density(net: MaskedNet) -> tuple[float, ...]:
    """Surviving fraction per layer. A zero means the method collapsed that layer."""
    return tuple(float(m.sum()) / m.size for m in net.masks)


def strip_imp_weights(src: Path | str, dst: Path | str) -> None:
    """Write a copy of an IMP archive without the weights its masks carry.

    Under weight rewinding every mask carries the same weights, the rewinding point, which the
    configuration determines, and :func:`build_imp_masks` rebuilds them when an archive holds
    none. The masks are the part that is expensive to find. An archive written under
    learning-rate rewinding carries each round's trained weights, which the configuration alone
    does not determine, so it is refused.
    """
    with np.load(src) as blob:
        if "w0_0" in blob:
            raise ValueError(f"{Path(src).name} was written under learning-rate rewinding; "
                             "its weights cannot be rebuilt from the configuration")
        keep = {k: blob[k] for k in blob.files if not (k.startswith("w") and k[1:].isdigit())}
    np.savez_compressed(dst, **keep)


def build_imp_masks(
    targets: Sequence[float],
    cfg: TrainConfig,
    ds: Dataset | None = None,
    rate: float = 0.2,
    cache_dir: Path | str | None = None,
) -> dict[float, MaskedNet]:
    """Iterative magnitude pruning with rewinding, returning a mask per target sparsity.

    IMP is not a pruning-at-initialization method. It is included because Frankle et al. find
    that layerwise rearranging leaves the initialization-time methods largely intact but lowers
    the accuracy of masks found by training, so IMP masks are where ``delta_omega`` can be large
    and the split between the two terms matters.

    The procedure is Frankle and Carbin's: train, globally prune the ``rate`` fraction of
    surviving weights with the smallest trained magnitude, rewind the survivors to the original
    initialization, repeat. The rewinding point is ``theta_0`` (``theta_k`` under
    ``cfg.rewind_steps``) for every round, because every structure in a decomposition has to
    carry the same weight multiset.

    Under ``cfg.rewind_mode == "lr"`` the round hands its trained weights to the next one and
    only the schedule restarts. The mask returned for a target then carries the trained weights
    of the round that produced it, on that round's support as its ``domain``, together with the
    network's full state at that point, so that the null shuffles the last cut among the
    survivors, the matched side permutes the trained values among them, and every structure
    trains from the same biases and batch-norm statistics.

    All targets come off one pruning path, since a coarser mask is a stage the finer one passed
    through, so the whole set costs about twenty trainings rather than twenty per target.

    Parameters
    ----------
    targets : sequence of float
        Sparsities to return, for example ``[0.90, 0.95, 0.98, 0.99]``. Each is hit exactly: the
        path takes ``rate``-sized steps and then a partial step onto the target.

        The list is part of the pruning schedule. Stopping exactly on 0.95 and 0.98 on the way
        to 0.99 changes the sequence of densities the path visits, and IMP prunes from wherever
        it currently is, so asking for ``[0.90, 0.99]`` gives a different 0.99 mask from asking
        for ``[0.90, 0.95, 0.98, 0.99]``. The target list is therefore part of the cache key,
        and a grid should request all of its sparsities in one call, as the driver does.
    cache_dir : path, optional
        Masks are stored under the config fingerprint and reloaded, because this is the one
        expensive mask construction here and it is deterministic.

    Returns
    -------
    dict
        ``{target_sparsity: MaskedNet}``.
    """
    configure_backend(cfg)
    ds = ds if ds is not None else load_dataset(cfg.dataset, cfg.resolved_device())
    targets = sorted(float(t) for t in targets)
    cache_dir = Path(cache_dir) if cache_dir else None
    # The targets are part of the cache identity, as well as the config. Masks are stored
    # positionally, so a tag that ignored them would answer a request for [0.90, 0.99] out of an
    # archive written for [0.90, 0.95, 0.98, 0.99] by handing back the 0.95 mask labelled 0.99,
    # without any error.
    target_tag = "-".join(f"{t:g}" for t in targets)
    tag = f"imp_{cfg.fingerprint()}_r{rate:g}_t{target_tag}"
    lr_mode = cfg.rewind_mode == "lr"

    if cache_dir is not None:
        hit = cache_dir / f"{tag}.npz"
        if hit.exists():
            with np.load(hit) as blob:
                stored = str(blob["targets"]) if "targets" in blob else target_tag
                if stored != target_tag:
                    raise ValueError(
                        f"{hit.name} holds masks for targets {stored}, not {target_tag}"
                    )
                n_layers = int(blob["n_layers"])
                if "w0_0" in blob:
                    # Learning-rate rewinding: every target carries its own trained weights,
                    # its own domain and its own network state.
                    return {
                        t: MaskedNet(
                            tuple(blob[f"m{k}_{i}"] for i in range(n_layers)),
                            tuple(blob[f"w{k}_{i}"] for i in range(n_layers)),
                            tuple(blob[f"d{k}_{i}"] for i in range(n_layers)),
                            _unpack_state(blob, f"s{k}__"),
                        )
                        for k, t in enumerate(targets)
                    }
                masks = {t: tuple(blob[f"m{k}_{i}"] for i in range(n_layers))
                         for k, t in enumerate(targets)}
                weights = tuple(blob[f"w{i}"] for i in range(n_layers)) if "w0" in blob else None
            if weights is None:
                # A masks-only archive (see strip_imp_weights): the weights every mask carries are
                # the rewinding point, which the configuration determines, so they are rebuilt.
                base = initial_masked_net(build_model(cfg, ds))
                weights = rewind_weights(cfg, ds, cache_dir) if cfg.rewind_steps > 0 else base.weights
            return {t: MaskedNet(masks[t], weights) for t in targets}

    base = initial_masked_net(build_model(cfg, ds))
    if cfg.rewind_steps > 0:
        global REWIND_CACHE_DIR
        if REWIND_CACHE_DIR is None and cache_dir is not None:
            REWIND_CACHE_DIR = cache_dir
        base = MaskedNet(base.masks, rewind_weights(cfg, ds, cache_dir))
    out: dict[float, MaskedNet] = {}
    total = sum(m.size for m in base.masks)

    # What the next round trains from. Under weight rewinding it is theta_k for every round;
    # under learning-rate rewinding it is the previous round's trained weights, their support
    # and the network's full state at that point, and each target remembers its own.
    carrier_w: tuple[np.ndarray, ...] = base.weights
    carrier_domain: tuple[np.ndarray, ...] | None = None
    carrier_state: dict | None = None
    completed_carrier: dict[float, tuple] = {}

    # Progress is checkpointed after every pruning round, so a killed job resumes at the last
    # completed round instead of at the start. On ResNet-20 a round is a full training run, and
    # the path to 95% sparsity is fourteen of them.
    if cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)
    progress_path = (cache_dir / f"{tag}_progress.npz") if cache_dir is not None else None
    completed: dict[float, list[np.ndarray]] = {}
    if progress_path is not None and progress_path.exists():
        # Read inside a context manager: np.load keeps the archive open, and Windows will not
        # let the next save_progress replace a file that is still open.
        with np.load(progress_path) as blob:
            n_layers = int(blob["n_layers"])
            density = float(blob["density"])
            masks = [np.array(blob[f"cur{i}"]) for i in range(n_layers)]
            done = [float(t) for t in blob["done"]] if blob["done"].size else []
            for k, t in enumerate(done):
                completed[t] = [np.array(blob[f"d{k}_{i}"]) for i in range(n_layers)]
                if lr_mode:
                    completed_carrier[t] = (
                        tuple(np.array(blob[f"dw{k}_{i}"]) for i in range(n_layers)),
                        tuple(np.array(blob[f"dd{k}_{i}"]) for i in range(n_layers)),
                        _unpack_state(blob, f"ds{k}__"),
                    )
            if lr_mode and "curw0" in blob:
                carrier_w = tuple(np.array(blob[f"curw{i}"]) for i in range(n_layers))
                carrier_domain = tuple(np.array(blob[f"curd{i}"]) for i in range(n_layers))
                carrier_state = _unpack_state(blob, "curs__")
        print(
            f"    resuming the IMP path at density {density:.4f} with {len(done)} target(s) done",
            flush=True,
        )
    else:
        masks = [np.ones_like(m, dtype=bool) for m in base.masks]
        density = 1.0

    def save_progress() -> None:
        if progress_path is None:
            return
        done = sorted(completed)
        blob = {
            "n_layers": np.array(len(masks)),
            "density": np.array(density),
            "done": np.array(done, dtype=np.float64),
        }
        for i, m in enumerate(masks):
            blob[f"cur{i}"] = m
        for k, t in enumerate(done):
            for i, m in enumerate(completed[t]):
                blob[f"d{k}_{i}"] = m
        if lr_mode and carrier_domain is not None:
            for i, (w, d) in enumerate(zip(carrier_w, carrier_domain)):
                blob[f"curw{i}"] = w
                blob[f"curd{i}"] = d
            _pack_state(blob, "curs__", carrier_state)
            for k, t in enumerate(done):
                w_t, d_t, s_t = completed_carrier[t]
                for i in range(len(masks)):
                    blob[f"dw{k}_{i}"] = w_t[i]
                    blob[f"dd{k}_{i}"] = d_t[i]
                _pack_state(blob, f"ds{k}__", s_t)
        tmp = progress_path.with_name(progress_path.stem + ".tmp.npz")
        np.savez_compressed(tmp, **blob)
        tmp.replace(progress_path)

    for target in targets:
        if target in completed:
            done_masks = tuple(m.copy() for m in completed[target])
            if lr_mode:
                w_t, d_t, s_t = completed_carrier[target]
                out[target] = MaskedNet(done_masks, w_t, d_t, s_t)
            else:
                out[target] = MaskedNet(done_masks, base.weights)
            continue
        target_density = 1.0 - target
        while density > target_density + 1e-12:
            current = MaskedNet(tuple(masks), carrier_w, state=carrier_state)
            trained = train_and_score(
                current, cfg, ds, return_weights=True, return_state=lr_mode
            )
            support = [m.copy() for m in masks]
            density = max(target_density, density * (1.0 - rate))
            keep = int(round(density * total))
            # Rank the survivors by trained magnitude. Already-pruned positions are trained to
            # exactly zero, so they sort to the bottom on their own; the explicit -inf is there
            # so that a weight which legitimately trained to zero cannot displace one of them.
            scores = []
            for w, m in zip(trained["weights"], masks):
                s = np.abs(w)
                s[~m] = -np.inf
                scores.append(s)
            flat = np.concatenate([s.ravel() for s in scores])
            order = np.argsort(-flat, kind="stable")[:keep]
            keep_flat = np.zeros(flat.size, dtype=bool)
            keep_flat[order] = True
            masks, off = [], 0
            for s in scores:
                masks.append(keep_flat[off : off + s.size].reshape(s.shape))
                off += s.size
            if lr_mode:
                # The next round, and the structure this cut defines, carry what this round
                # trained: the weights on their support, and the whole network's state.
                carrier_w = tuple(w * s for w, s in zip(trained["weights"], support))
                carrier_domain = tuple(support)
                carrier_state = trained["state"]
            print(
                f"    imp level: density {density:.4f} "
                f"(sparsity {1 - density:.4f}), accuracy before pruning "
                f"{trained['accuracy']:.4f}",
                flush=True,
            )
            save_progress()
        final_masks = tuple(m.copy() for m in masks)
        if lr_mode and carrier_domain is not None:
            out[target] = MaskedNet(final_masks, carrier_w, carrier_domain, carrier_state)
            completed_carrier[target] = (carrier_w, carrier_domain, carrier_state)
        elif lr_mode:
            # Nothing was pruned (target 0): the structure is the dense initialization.
            out[target] = MaskedNet(final_masks, base.weights)
            completed_carrier[target] = (base.weights, tuple(final_masks), None)
        else:
            out[target] = MaskedNet(final_masks, base.weights)
        completed[target] = [m.copy() for m in masks]
        save_progress()

    if cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)
        blob = {"n_layers": np.array(len(base.weights)), "targets": np.array(target_tag)}
        if lr_mode:
            for k, t in enumerate(targets):
                net = out[t]
                domain = net.domain if net.domain is not None else tuple(
                    np.ones_like(m, dtype=bool) for m in net.masks
                )
                for i in range(len(net.masks)):
                    blob[f"m{k}_{i}"] = net.masks[i]
                    blob[f"w{k}_{i}"] = net.weights[i]
                    blob[f"d{k}_{i}"] = domain[i]
                _pack_state(blob, f"s{k}__", net.state)
        else:
            for i, w in enumerate(base.weights):
                blob[f"w{i}"] = w
            for k, t in enumerate(targets):
                for i, m in enumerate(out[t].masks):
                    blob[f"m{k}_{i}"] = m
        np.savez_compressed(cache_dir / f"{tag}.npz", **blob)
        if progress_path is not None and progress_path.exists():
            progress_path.unlink()

    return out


def _pack_state(blob: dict, prefix: str, state: dict | None) -> None:
    """Put a network state (name -> array) into an npz blob under ``prefix``."""
    if state is None:
        return
    for name, value in state.items():
        blob[prefix + name] = np.asarray(value)


def _unpack_state(blob, prefix: str) -> dict | None:
    """The inverse of :func:`_pack_state`; None when the blob holds no such state."""
    names = [k for k in blob.files if k.startswith(prefix)]
    if not names:
        return None
    return {k[len(prefix):]: np.array(blob[k]) for k in names}


# --------------------------------------------------------------------------------------
# Training, which is the score
# --------------------------------------------------------------------------------------


def _make_optimizer(cfg: TrainConfig, params):
    """Build the configured optimizer over an iterable of parameters.

    Takes parameters rather than a model because the batched trainer stacks many networks into
    one tensor per layer. Both supported optimizers are elementwise, which is what makes that
    stacking exactly equivalent to running the networks one at a time.
    """
    params = list(params)
    if cfg.optimizer == "sgd":
        return torch.optim.SGD(
            params, lr=cfg.lr, momentum=cfg.momentum, weight_decay=cfg.weight_decay
        )
    if cfg.optimizer == "adam":
        return torch.optim.Adam(params, lr=cfg.lr, weight_decay=cfg.weight_decay)
    raise ValueError(f"unknown optimizer {cfg.optimizer!r}")


@torch.no_grad()
def _evaluate(model: nn.Module, ds: Dataset, cfg: TrainConfig) -> dict:
    """Test accuracy and mean test cross-entropy.

    Both, because accuracy on a ten-thousand-image test set resolves to about 0.22 percentage
    points of binomial noise, which is the same order as the differences between masks that the
    ablation is meant to detect. Cross-entropy uses the whole predictive distribution instead of
    a thresholded decision and separates the same structures an order of magnitude more finely.
    Accuracy is the readout that Frankle et al.'s ablation reports; the loss shows whether a
    term reflects the structures or noise in the test set.
    """
    model.eval()
    correct, loss_sum = 0, 0.0
    for i in range(0, ds.test_x.shape[0], cfg.eval_batch_size):
        xb = ds.normalize(ds.test_x[i : i + cfg.eval_batch_size])
        yb = ds.test_y[i : i + cfg.eval_batch_size]
        logits = model(xb)
        correct += int((logits.argmax(1) == yb).sum())
        loss_sum += float(F.cross_entropy(logits, yb, reduction="sum"))
    model.train()
    n = ds.test_x.shape[0]
    return {"accuracy": correct / n, "loss": loss_sum / n}


#: Where ``rewind_state`` keeps ``theta_k`` on disk. The driver points this at the IMP mask
#: directory so the checkpoint lives next to the masks built from it. ``None`` means memory only.
REWIND_CACHE_DIR: Path | None = None
_REWIND_MEMO: dict[str, dict] = {}


def rewind_state(cfg: TrainConfig, ds: Dataset, cache_dir: Path | str | None = None) -> dict:
    """``theta_k``: the dense network's complete state after ``cfg.rewind_steps`` steps.

    Computed once per config and cached, in memory and, when a directory is known, on disk as
    ``rewind_<fingerprint>.pt``. The state dict is the whole model, biases and batch-norm
    statistics included, because every structure in a comparison has to start from the same
    non-prunable state or the null ensemble's spread would absorb that difference.

    Returns ``{"state_dict": {...cpu tensors...}, "steps": k}``.
    """
    if cfg.rewind_steps <= 0:
        raise ValueError("rewind_state is only meaningful when cfg.rewind_steps > 0")
    key = cfg.fingerprint()
    if key in _REWIND_MEMO:
        return _REWIND_MEMO[key]
    cache_dir = Path(cache_dir) if cache_dir is not None else REWIND_CACHE_DIR
    path = (cache_dir / f"rewind_{key}.pt") if cache_dir is not None else None
    if path is not None and path.exists():
        blob = torch.load(path, map_location="cpu")
        _REWIND_MEMO[key] = blob
        return blob

    dev = cfg.resolved_device()
    configure_backend(cfg)
    model = build_model(cfg, ds)
    opt = _make_optimizer(cfg, model.parameters())
    n = ds.train_x.shape[0]
    steps_per_epoch = n // cfg.batch_size
    if cfg.rewind_steps > steps_per_epoch * cfg.epochs:
        raise ValueError(
            f"rewind_steps={cfg.rewind_steps} exceeds the schedule of "
            f"{steps_per_epoch * cfg.epochs} steps"
        )
    milestones = {int(m) for m in cfg.milestones}
    order_gen = torch.Generator(device="cpu").manual_seed(cfg.data_seed)
    aug_gen = torch.Generator(device=dev).manual_seed(cfg.data_seed + 1)
    model.train()
    step = 0
    for epoch in range(cfg.epochs):
        if epoch in milestones:
            for group in opt.param_groups:
                group["lr"] *= cfg.gamma
        perm = torch.randperm(n, generator=order_gen).to(dev)
        for b in range(steps_per_epoch):
            if step >= cfg.rewind_steps:
                break
            idx = perm[b * cfg.batch_size : (b + 1) * cfg.batch_size]
            xb = ds.train_x[idx]
            if cfg.augment and ds.name.startswith("cifar"):
                xb = _augment_batch(xb, aug_gen)
            xb = ds.normalize(xb)
            loss = F.cross_entropy(model(xb), ds.train_y[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            step += 1
        if step >= cfg.rewind_steps:
            break
    blob = {
        "state_dict": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
        "steps": step,
    }
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(blob, path)
    _REWIND_MEMO[key] = blob
    return blob


def rewind_weights(cfg: TrainConfig, ds: Dataset, cache_dir: Path | str | None = None):
    """The prunable weights of ``theta_k`` as float64 arrays, in ``prunable_parameters`` order."""
    model = build_model(cfg, ds)
    model.load_state_dict(rewind_state(cfg, ds, cache_dir)["state_dict"])
    return tuple(
        p.detach().float().cpu().numpy().astype(np.float64) for _, p in prunable_parameters(model)
    )


def train_and_score(
    net: MaskedNet,
    cfg: TrainConfig,
    ds: Dataset | None = None,
    return_history: bool = False,
    return_weights: bool = False,
    return_metrics: bool = False,
    return_state: bool = False,
) -> float | dict:
    """Train the masked network and return final test accuracy.

    The mask is enforced twice per step, once on the gradient and once on the parameters after
    the update. Masking only the gradient leaks through weight decay and through momentum;
    masking only the parameters leaves optimizer state accumulating on dead weights. Doing both
    keeps a removed weight at zero with no optimizer state.

    Everything not in ``net`` is fixed by ``cfg``: the biases, the batch-norm parameters and the
    data order all come from ``cfg.init_seed`` and ``cfg.data_seed``, or, when the structure
    carries a ``state``, from that state, which every structure in a comparison shares. Two
    calls with the same structure return the same number, which the decomposition needs and
    which ``test_training_is_reproducible`` checks. ``return_state`` adds the trained network's
    full state to the returned record, which is what the next round of learning-rate rewinding
    trains from.
    """
    dev = cfg.resolved_device()
    configure_backend(cfg)

    ds = ds if ds is not None else load_dataset(cfg.dataset, dev)
    model = build_model(cfg, ds)
    if cfg.rewind_steps > 0:
        # theta_k for everything that is not the structure: biases, batch-norm parameters and
        # running statistics. The structure's own weights are written over it next.
        model.load_state_dict(rewind_state(cfg, ds)["state_dict"])
    if net.state is not None:
        # Learning-rate rewinding: the whole network resumes from the previous round's trained
        # state, and the structure's own prunable weights are written over it next.
        model.load_state_dict(
            {k: torch.as_tensor(np.asarray(v)) for k, v in net.state.items()}
        )
    masks = load_into_model(model, net)
    params = [p for _, p in prunable_parameters(model)]
    opt = _make_optimizer(cfg, model.parameters())

    n = ds.train_x.shape[0]
    steps_per_epoch = n // cfg.batch_size
    milestones = {int(m) for m in cfg.milestones}

    order_gen = torch.Generator(device="cpu").manual_seed(cfg.data_seed)
    aug_gen = torch.Generator(device=dev).manual_seed(cfg.data_seed + 1)

    history = []
    model.train()
    step = 0
    for epoch in range(cfg.epochs):
        if epoch in milestones:
            for group in opt.param_groups:
                group["lr"] *= cfg.gamma
        perm = torch.randperm(n, generator=order_gen).to(dev)
        for b in range(steps_per_epoch):
            # Under late rewinding the first k steps belong to the dense run that produced
            # theta_k. They are skipped here, but the data order is still consumed epoch by
            # epoch and the milestones still fire, so the remaining schedule is the one a full
            # run would have seen from step k onwards.
            if step < cfg.rewind_steps:
                step += 1
                continue
            step += 1
            idx = perm[b * cfg.batch_size : (b + 1) * cfg.batch_size]
            xb = ds.train_x[idx]
            if cfg.augment and ds.name.startswith("cifar"):
                xb = _augment_batch(xb, aug_gen)
            xb = ds.normalize(xb)
            loss = F.cross_entropy(model(xb), ds.train_y[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            with torch.no_grad():
                for p, m in zip(params, masks):
                    if p.grad is not None:
                        p.grad.mul_(m)
            opt.step()
            with torch.no_grad():
                for p, m in zip(params, masks):
                    p.mul_(m)
        if return_history:
            history.append(_evaluate(model, ds, cfg)["accuracy"])

    metrics = _evaluate(model, ds, cfg)
    if not (return_history or return_weights or return_metrics or return_state):
        return float(metrics["accuracy"])

    out = {
        **metrics,
        "steps": steps_per_epoch * cfg.epochs,
        "layer_density": layer_density(net),
    }
    if return_history:
        out["history"] = history
    if return_weights:
        out["weights"] = tuple(
            p.detach().float().cpu().numpy().astype(np.float64) for p in params
        )
    if return_state:
        out["state"] = {
            k: v.detach().cpu().numpy().copy() for k, v in model.state_dict().items()
        }
    return out


# --------------------------------------------------------------------------------------
# Training many structures at once
# --------------------------------------------------------------------------------------


def _mlp_layers(model: nn.Module) -> list[nn.Linear]:
    """The Linear layers of a plain MLP, in forward order, or raise."""
    if not isinstance(model, LeNet300100):
        raise TypeError(
            f"batched training is implemented for the MLP only, not {type(model).__name__}. "
            "Use train_and_score, which handles every architecture here."
        )
    return [*model.hidden, model.fc]


def train_batched(
    nets: Sequence[MaskedNet],
    cfg: TrainConfig,
    ds: Dataset | None = None,
    models_per_batch: int = 256,
    return_metrics: bool = False,
) -> list[float] | list[dict]:
    """Train many structures simultaneously and return their test accuracies.

    A decomposition cell is one real structure, ``n`` nulls and ``K`` matched draws, all of them
    the same architecture on the same data in the same order. Trained one at a time on a modern
    accelerator, the run time is almost entirely kernel-launch overhead; a LeNet step needs
    about six microseconds of arithmetic and takes 1.2 milliseconds. Stacking the structures
    into one tensor per layer and running a batched matrix multiply amortises the overhead
    across all of them and makes training about thirty times faster, which makes cells of
    ``n = 200`` nulls and ``K = 50`` matched draws affordable.

    The batched computation is exact up to summation order. Every structure gets its own slice
    of the stacked weight tensor and its own slice of the gradient, the loss is a sum over
    structures so no gradient crosses between them, and both supported optimizers are
    elementwise. The batched run is therefore the same computation as the sequential one,
    differing only in the order floating-point sums are accumulated inside the GEMM.

    Reduction order does perturb a run, and forty epochs of training amplify a perturbation, so
    a batched score and a sequential score for one structure differ by a few tenths of a
    percent. The decomposition needs every structure in a comparison to be treated identically
    rather than agreement with the sequential path, and a batched GEMM applies one algorithm to
    every slice. ``test_batched_positions_are_symmetric`` checks this by placing one structure
    at two positions in the same call and requiring bit-identical accuracy. Do not mix scores
    from the two paths inside one decomposition; :class:`TrainingScorer` passes the path to
    :func:`structure_key` as ``tag``, so the cache keeps the two apart.

    Parameters
    ----------
    models_per_batch : int
        Structures per stacked group. Groups are padded to this size by repeating the last
        structure, and the padding is discarded, so every structure is scored under the same
        arithmetic whichever group it lands in. Lower it if the accelerator runs out of memory.

    Returns
    -------
    list
        Test accuracy per structure in the order given, or with ``return_metrics`` the full
        ``{"accuracy", "loss"}`` record per structure.
    """
    if not nets:
        return []
    dev = cfg.resolved_device()
    configure_backend(cfg)
    ds = ds if ds is not None else load_dataset(cfg.dataset, dev)

    if cfg.augment and ds.name.startswith("cifar"):
        raise NotImplementedError(
            "the batched trainer does not augment, and the sequential one does, so running an "
            "augmented dataset through it would put two protocols in one comparison. Pass "
            "augment=False or use train_and_score."
        )
    if any(net.state is not None for net in nets):
        raise NotImplementedError(
            "the batched trainer shares one network state (biases, batch norm) across a group; "
            "structures that carry their own, as under learning-rate rewinding, go through "
            "train_and_score."
        )

    shapes = [w.shape for w in nets[0].weights]
    for i, net in enumerate(nets):
        if [w.shape for w in net.weights] != shapes:
            raise ValueError(f"structure {i} has layer shapes {[w.shape for w in net.weights]}, "
                             f"expected {shapes}; one call trains one architecture")

    out: list = []
    for start in range(0, len(nets), models_per_batch):
        group = list(nets[start : start + models_per_batch])
        n_real = len(group)
        while len(group) < models_per_batch:
            group.append(group[-1])
        out.extend(_train_group(group, cfg, ds)[:n_real])
    if return_metrics:
        return out
    return [m["accuracy"] for m in out]


def _train_group(nets: Sequence[MaskedNet], cfg: TrainConfig, ds: Dataset) -> list[float]:
    dev = cfg.resolved_device()
    r = len(nets)

    reference = build_model(cfg, ds)
    layers = _mlp_layers(reference)

    # Weights come from the structures; biases are the shared fixed initialization, replicated,
    # exactly as the sequential path gives every run the same starting biases.
    weights, biases, masks = [], [], []
    for li, layer in enumerate(layers):
        w = np.stack([net.weights[li] for net in nets]).astype(np.float32)
        m = np.stack([net.masks[li] for net in nets])
        weights.append(nn.Parameter(torch.from_numpy(w).to(dev)))
        masks.append(torch.from_numpy(m).to(dev))
        biases.append(
            nn.Parameter(layer.bias.detach().to(dev).unsqueeze(0).repeat(r, 1).contiguous())
        )
    with torch.no_grad():
        for w, m in zip(weights, masks):
            w.mul_(m)

    params = [*weights, *biases]
    opt = _make_optimizer(cfg, params)

    n = ds.train_x.shape[0]
    steps_per_epoch = n // cfg.batch_size
    milestones = {int(m) for m in cfg.milestones}
    order_gen = torch.Generator(device="cpu").manual_seed(cfg.data_seed)

    def forward(x):
        h = x.flatten(1)
        for i, (w, b) in enumerate(zip(weights, biases)):
            h = torch.matmul(h, w.transpose(-1, -2)) + b.unsqueeze(-2)
            if i < len(weights) - 1:
                h = F.relu(h)
        return h  # [r, batch, classes]

    for epoch in range(cfg.epochs):
        if epoch in milestones:
            for group in opt.param_groups:
                group["lr"] *= cfg.gamma
        perm = torch.randperm(n, generator=order_gen).to(dev)
        for b in range(steps_per_epoch):
            idx = perm[b * cfg.batch_size : (b + 1) * cfg.batch_size]
            xb = ds.normalize(ds.train_x[idx])
            yb = ds.train_y[idx]
            logits = forward(xb)
            # Sum over structures, mean over the batch: dividing by the batch size and not by
            # r * batch_size is what makes each structure's gradient identical to the one it
            # would get on its own.
            loss = F.cross_entropy(
                logits.reshape(-1, logits.shape[-1]), yb.repeat(r), reduction="sum"
            ) / xb.shape[0]
            opt.zero_grad(set_to_none=True)
            loss.backward()
            with torch.no_grad():
                for w, m in zip(weights, masks):
                    w.grad.mul_(m)
            opt.step()
            with torch.no_grad():
                for w, m in zip(weights, masks):
                    w.mul_(m)

    # The float64 accumulators live on the CPU because the MPS backend (Metal) has no float64.
    # Accuracy is integer arithmetic and exact on any device. The per-batch loss sum is float32
    # on the device and only its float64 accumulation runs on the CPU. On CUDA this can round the
    # last bit differently from accumulating on the device, by one unit in the last place for
    # one epoch of LeNet on MNIST. At a relative 1e-16 against losses of
    # order 0.3 and null standard deviations of order 0.008, no z-score changes at any printed
    # precision. The cache fingerprint covers the config and the structure but not this code,
    # so a change to the accumulation does not invalidate cached runs.
    correct = torch.zeros(r, dtype=torch.long)
    loss_sum = torch.zeros(r, dtype=torch.double)
    with torch.no_grad():
        for i in range(0, ds.test_x.shape[0], cfg.eval_batch_size):
            xb = ds.normalize(ds.test_x[i : i + cfg.eval_batch_size])
            yb = ds.test_y[i : i + cfg.eval_batch_size]
            logits = forward(xb)
            correct += (logits.argmax(-1) == yb.unsqueeze(0)).sum(dim=1).cpu()
            loss_sum += F.cross_entropy(
                logits.reshape(-1, logits.shape[-1]), yb.repeat(r), reduction="none"
            ).reshape(r, -1).sum(dim=1).cpu().double()
    n = ds.test_x.shape[0]
    acc = (correct.double() / n).tolist()
    loss = (loss_sum / n).tolist()
    return [{"accuracy": a, "loss": l} for a, l in zip(acc, loss)]


# --------------------------------------------------------------------------------------
# The scorer the decomposition sees
# --------------------------------------------------------------------------------------


def structure_key(net: MaskedNet, cfg: TrainConfig, tag: str = "") -> str:
    """Content address for one training run.

    The decomposition calls ``score(structure)`` with no other handle, so the cache has to be
    keyed on the structure's contents. Hashing the masks and the weight bytes together with the
    config fingerprint means a resumed run reuses exactly the runs it already completed and
    nothing else, and that two structures which happen to coincide are scored once.

    ``tag`` identifies the execution path. The sequential and batched trainers compute the same
    function but accumulate their sums in different orders, so their scores differ in the third
    decimal, and a decomposition that mixed them would read that difference as signal. Putting
    the path in the key keeps the two apart.
    """
    h = hashlib.blake2b(digest_size=16)
    h.update(cfg.fingerprint().encode())
    h.update(tag.encode())
    for m, w in zip(net.masks, net.weights):
        h.update(np.ascontiguousarray(m).tobytes())
        h.update(np.ascontiguousarray(w, dtype=np.float64).tobytes())
    if net.state is not None:
        # The carried network state is part of the trained function; the domain is not (it only
        # says where the null may move the mask), so it stays out of the key.
        for name in sorted(net.state):
            h.update(name.encode())
            h.update(np.ascontiguousarray(net.state[name]).tobytes())
    return h.hexdigest()


class TrainingScorer:
    """``MaskedNet -> test accuracy``, with a durable cache.

    A small cell is a few dozen training runs and a grid is a few thousand, so a crash halfway
    through must not cost the runs already done. Results are appended to a JSONL file as they
    are produced and reloaded on construction. The cache is content-addressed, so it stays
    valid across changes to the experiment script; the same structure under the same config is
    the same run whichever script requested it.

    Call :meth:`score_many` with a whole cell at once. The batched trainer gets its speedup from
    training the cell together, and that also gives every structure in one comparison the same
    arithmetic. :meth:`__call__` exists because :func:`nullsplit.core.decompose` scores the real
    structure itself, and it is expected to hit the cache that :meth:`score_many` already
    filled.

    Parameters
    ----------
    batched : bool
        Train whole groups at once. Requires an MLP and raises an error otherwise.
    models_per_batch : int
        Group size for the batched path. Part of the cache tag, since it is part of the
        arithmetic.
    score : str
        Which readout to return, ``"accuracy"`` or ``"loss"``. Both are recorded on every run,
        so switching between them re-reads the cache instead of retraining. Remember to pass
        ``higher_is_better=False`` to :func:`nullsplit.core.decompose` for the loss.
    """

    METRICS = ("accuracy", "loss")

    def __init__(
        self,
        cfg: TrainConfig,
        cache_path: Path | str | None = None,
        ds: Dataset | None = None,
        verbose: bool = True,
        on_score: Callable[[dict], None] | None = None,
        batched: bool = False,
        models_per_batch: int = 256,
        score: str = "accuracy",
    ):
        if score not in self.METRICS:
            raise ValueError(f"score must be one of {self.METRICS}, got {score!r}")
        self.score = score
        self.cfg = cfg
        self.ds = ds if ds is not None else load_dataset(cfg.dataset, cfg.resolved_device())
        self.cache_path = Path(cache_path) if cache_path else None
        self.verbose = verbose
        self.on_score = on_score
        self.batched = bool(batched)
        self.models_per_batch = int(models_per_batch)
        self.tag = f"batched{self.models_per_batch}" if batched else "sequential"
        self.records: dict[str, dict] = {}
        self.n_hits = 0
        self.n_runs = 0
        self.seconds = 0.0
        if self.cache_path and self.cache_path.exists():
            with self.cache_path.open("r", encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    rec = json.loads(line)
                    if (
                        rec.get("fingerprint") == cfg.fingerprint()
                        and rec.get("tag") == self.tag
                        and all(m in rec for m in self.METRICS)
                    ):
                        self.records[rec["key"]] = rec

    def _record(self, key: str, net: MaskedNet, metrics: dict, seconds: float) -> dict:
        rec = {
            "key": key,
            "fingerprint": self.cfg.fingerprint(),
            "tag": self.tag,
            **{m: float(metrics[m]) for m in self.METRICS},
            "seconds": round(seconds, 3),
            "sparsity": round(net.sparsity, 6),
            "atypicality": round(magnitude_atypicality(net), 6),
            "placement_z": round(placement_atypicality(net), 6),
        }
        self.records[key] = rec
        if self.cache_path:
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            with self.cache_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec) + "\n")
        if self.on_score:
            self.on_score(rec)
        return rec

    def score_many(self, nets: Sequence[MaskedNet]) -> list[float]:
        """Score a whole cell, training only what the cache does not already hold."""
        keys = [structure_key(net, self.cfg, self.tag) for net in nets]
        todo = [i for i, k in enumerate(keys) if k not in self.records]
        self.n_hits += len(nets) - len(todo)

        if todo:
            t0 = time.perf_counter()
            pending = [nets[i] for i in todo]
            if self.batched:
                metrics = train_batched(
                    pending, self.cfg, self.ds, self.models_per_batch, return_metrics=True
                )
                dt = time.perf_counter() - t0
                per = dt / len(todo)
                for i, m in zip(todo, metrics):
                    self._record(keys[i], nets[i], m, per)
            else:
                # One structure at a time, each written to the cache as soon as it finishes, so
                # a killed job loses at most the run in progress. A CIFAR cell is dozens of full
                # ResNet-20 trainings.
                for j, i in enumerate(todo, 1):
                    t1 = time.perf_counter()
                    m = train_and_score(nets[i], self.cfg, self.ds, return_metrics=True)
                    d1 = time.perf_counter() - t1
                    self._record(keys[i], nets[i], m, d1)
                    if self.verbose:
                        print(
                            f"    run {j}/{len(todo)} done in {d1:6.1f}s: "
                            f"accuracy {m['accuracy']:.4f}  loss {m['loss']:.4f}",
                            flush=True,
                        )
                dt = time.perf_counter() - t0
                per = dt / len(todo)
            self.n_runs += len(todo)
            self.seconds += dt
            if self.verbose:
                print(
                    f"    trained {len(todo):4d} structures in {dt:6.1f}s "
                    f"({per:.2f}s each), {len(nets) - len(todo)} cached",
                    flush=True,
                )
        return [self.records[k][self.score] for k in keys]

    def values(self, nets: Sequence[MaskedNet], metric: str | None = None) -> list[float]:
        """Read a readout for structures already scored, without training anything."""
        metric = metric or self.score
        return [
            float(self.records[structure_key(net, self.cfg, self.tag)][metric]) for net in nets
        ]

    def as_score(self, metric: str) -> Callable[[MaskedNet], float]:
        """A ``structure -> float`` callable reading ``metric`` off the same training runs.

        Every run records accuracy and test loss together, so decomposing the second readout
        costs no training at all. Pass ``higher_is_better=False`` when that readout is the loss.
        """
        if metric not in self.METRICS:
            raise ValueError(f"metric must be one of {self.METRICS}, got {metric!r}")

        def score(net: MaskedNet) -> float:
            self.score_many([net])
            return float(self.records[structure_key(net, self.cfg, self.tag)][metric])

        return score

    def __call__(self, net: MaskedNet) -> float:
        return self.score_many([net])[0]

    def stats(self) -> dict:
        return {
            "runs": self.n_runs,
            "cache_hits": self.n_hits,
            "seconds": round(self.seconds, 1),
            "seconds_per_run": round(self.seconds / self.n_runs, 3) if self.n_runs else None,
            "path": self.tag,
            "score": self.score,
        }
