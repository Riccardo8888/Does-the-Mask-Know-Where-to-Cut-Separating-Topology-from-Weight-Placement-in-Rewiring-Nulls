"""Time ResNet-20 training steps on CIFAR-sized batches on one GPU, to estimate the run time of a cell.

Standalone: needs only PyTorch, no data and no repository. It builds a CIFAR ResNet-20, applies a fixed 95%
mask after every step as the masked training does, uses the same backend settings (deterministic cuDNN, float32
matmul precision "high", SGD with momentum 0.9 and weight decay 1e-4, batch 128), and reports the time per step
and the estimated time of one 160-epoch run and of one cell (about 135 runs: the IMP path, 81 scored runs and 40
for the sign split).

Usage:  python gpu_speed_test.py              (first GPU)
        python gpu_speed_test.py --device 1   (another GPU)
"""
import argparse
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

STEPS_PER_RUN = 160 * 391          # 160 epochs of 50,000 images at batch 128
RUNS_PER_CELL = 135


class Block(nn.Module):
    def __init__(self, cin, cout, stride):
        super().__init__()
        self.c1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False)
        self.b1 = nn.BatchNorm2d(cout)
        self.c2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False)
        self.b2 = nn.BatchNorm2d(cout)
        self.short = None
        if stride != 1 or cin != cout:
            self.short = nn.Sequential(nn.Conv2d(cin, cout, 1, stride, bias=False), nn.BatchNorm2d(cout))

    def forward(self, x):
        y = F.relu(self.b1(self.c1(x)))
        y = self.b2(self.c2(y))
        return F.relu(y + (x if self.short is None else self.short(x)))


class ResNet20(nn.Module):
    def __init__(self):
        super().__init__()
        self.c = nn.Conv2d(3, 16, 3, 1, 1, bias=False)
        self.b = nn.BatchNorm2d(16)
        layers, cin = [], 16
        for cout, stride in ((16, 1), (32, 2), (64, 2)):
            for k in range(3):
                layers.append(Block(cin, cout, stride if k == 0 else 1))
                cin = cout
        self.layers = nn.Sequential(*layers)
        self.fc = nn.Linear(64, 10)

    def forward(self, x):
        x = F.relu(self.b(self.c(x)))
        x = self.layers(x)
        return self.fc(F.adaptive_avg_pool2d(x, 1).flatten(1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", type=int, default=0)
    ap.add_argument("--steps", type=int, default=400)
    args = ap.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("PyTorch sees no CUDA GPU")
    dev = torch.device(f"cuda:{args.device}")
    name = torch.cuda.get_device_name(dev)
    cap = torch.cuda.get_device_capability(dev)
    arch = f"sm_{cap[0]}{cap[1]}"
    print(f"GPU {args.device}: {name}, compute capability {cap[0]}.{cap[1]}; torch {torch.__version__}, "
          f"CUDA {torch.version.cuda}")
    if arch not in torch.cuda.get_arch_list():
        print(f"WARNING: this PyTorch build has no kernels for {arch} (it has {torch.cuda.get_arch_list()}); "
              "install a build that supports this GPU before timing it")
    torch.set_float32_matmul_precision("high")
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.manual_seed(0)
    model = ResNet20().to(dev)
    prunable = [m.weight for m in model.modules() if isinstance(m, (nn.Conv2d, nn.Linear))]
    masks = [(torch.rand_like(w) > 0.95).float() for w in prunable]
    opt = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9, weight_decay=1e-4)
    x = torch.randn(128, 3, 32, 32, device=dev)
    y = torch.randint(0, 10, (128,), device=dev)

    def step():
        opt.zero_grad(set_to_none=True)
        loss = F.cross_entropy(model(x), y)
        loss.backward()
        opt.step()
        with torch.no_grad():
            for w, m in zip(prunable, masks):
                w.mul_(m)

    for _ in range(40):
        step()
    torch.cuda.synchronize(dev)
    t0 = time.perf_counter()
    for _ in range(args.steps):
        step()
    torch.cuda.synchronize(dev)
    ms = (time.perf_counter() - t0) / args.steps * 1000
    run_s = ms * STEPS_PER_RUN / 1000
    print(f"{ms:.2f} ms per step; about {run_s / 60:.0f} min per 160-epoch run; about "
          f"{run_s * RUNS_PER_CELL / 3600:.0f} hours per cell")


if __name__ == "__main__":
    main()
