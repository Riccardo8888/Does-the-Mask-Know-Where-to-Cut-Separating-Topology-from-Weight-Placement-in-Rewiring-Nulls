"""Signs and magnitudes at iteration 1000: why the magnitude component differs between ResNet-20 and VGG-16.

At 95% sparsity rewound to iteration 1000, the magnitude component carries most of ResNet-20's placement term
and a small part of VGG-16's. Two measurements, both on the IMP masks of seeds 0 to 2:

``weights``
    Compares the weights each mask keeps at the rewinding point (theta_1000) with their initial values
    (theta_0), on both networks: the change ||theta_1000 - theta_0|| / ||theta_0|| over the kept positions;
    the share of kept positions whose sign changed; the correlation of |theta_1000| with |theta_0| over the
    kept positions, per layer, weighted by the number kept; and the mean magnitude of the kept weights over
    the mean magnitude of their layer and sign class, the pool the sign rule re-deals them from, at t = 0 and
    t = 1000. Per layer as well, with each layer's fan-in. theta_0 is rebuilt from the configuration;
    theta_1000 comes from the IMP archive when it holds the weights and is otherwise rebuilt by
    ``rewind_state`` (archives that hold masks only).

``transplant``
    Trains ResNet-20's real masks with each kept weight's sign from theta_1000 and its magnitude from theta_0,
    everything else as in the cell, and records test accuracy and loss next to the stored real score and the
    stored means of the sign-rule and matched draws. If the magnitude component comes from what the first
    1000 iterations wrote into the magnitudes, these structures score near the sign-rule mean. ``--check``
    also retrains the unmodified seed-0 mask, which must reproduce its stored score.

Both write into ``results/sign_mechanism.json`` (``weights`` replaces its part, ``transplant`` replaces the
records it reruns). Usage:

    python scripts/sign_mechanism.py weights [--cache DIR]
    python scripts/sign_mechanism.py transplant [--seeds 0 1 2] [--check] [--cache DIR]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
from nullsplit import pruning as P  # noqa: E402
from nullsplit.masks import MaskedNet  # noqa: E402

OUT = REPO / "results" / "sign_mechanism.json"
CELLS = {
    "ResNet-20": {0: "pruning_cifar_imp95.json", 1: "pruning_cifar_imp95_seed1.json",
                  2: "pruning_cifar_imp95_seed2.json"},
    "VGG-16": {0: "pruning_vgg16_imp95_rewind1000_seed0.json", 1: "pruning_vgg16_imp95_rewind1000_seed1.json",
               2: "pruning_vgg16_imp95_rewind1000_seed2.json"},
}
SPARSITY = 0.95


def config_of(name: str) -> P.TrainConfig:
    raw = json.loads((REPO / "results" / name).read_text(encoding="utf-8"))["config"]
    fp = raw.pop("fingerprint")
    if raw.get("rewind_mode") is None:
        raw.pop("rewind_mode", None)
    cfg = P.TrainConfig(**{k: tuple(v) if isinstance(v, list) else v for k, v in raw.items()})
    if cfg.fingerprint() != fp:
        raise SystemExit(f"{name}: rebuilt configuration has fingerprint {cfg.fingerprint()}, not {fp}")
    return cfg


def load_cell(cfg: P.TrainConfig, ds, cache: Path):
    arch = REPO / "results" / "imp_masks" / f"imp_{cfg.fingerprint()}_r0.2_t{SPARSITY:g}.npz"
    with np.load(arch) as blob:
        n = int(blob["n_layers"])
        masks = tuple(np.array(blob[f"m0_{i}"]) for i in range(n))
        stored = tuple(np.array(blob[f"w{i}"]) for i in range(n)) if "w0" in blob else None
    w0 = P.initial_masked_net(P.build_model(cfg, ds)).weights
    w1000 = stored if stored is not None else P.rewind_weights(cfg, ds, cache)
    return masks, w0, w1000, ("archive" if stored is not None else "rebuilt from the configuration")


def _sign_pool_mean(w: np.ndarray) -> np.ndarray:
    """Per position, the mean magnitude of the layer's weights with the same sign."""
    pos = np.abs(w[w > 0]).mean() if (w > 0).any() else 0.0
    neg = np.abs(w[w < 0]).mean() if (w < 0).any() else 0.0
    return np.where(w > 0, pos, neg)


def weight_summary(masks, w0, w1000) -> dict:
    move_num = move_den = 0.0
    flips = kept = 0
    corr_sum = corr_n = 0.0
    ratio = {0: [0.0, 0.0], 1000: [0.0, 0.0]}
    layers = []
    for m, a, b in zip(masks, w0, w1000):
        k = m.astype(bool)
        n_k = int(k.sum())
        d = float(np.sum((b[k] - a[k]) ** 2))
        n0 = float(np.sum(a[k] ** 2))
        move_num, move_den = move_num + d, move_den + n0
        fl = int(np.sum(np.sign(b[k]) != np.sign(a[k])))
        flips, kept = flips + fl, kept + n_k
        c = float(np.corrcoef(np.abs(a[k]), np.abs(b[k]))[0, 1]) if n_k > 2 else float("nan")
        if np.isfinite(c):
            corr_sum, corr_n = corr_sum + c * n_k, corr_n + n_k
        layer = {"shape": list(a.shape), "fan_in": int(np.prod(a.shape[1:])), "kept": n_k,
                 "change": (d / n0) ** 0.5 if n0 else None, "signs_changed": fl / n_k if n_k else None,
                 "magnitude_correlation": c}
        for t, w in ((0, a), (1000, b)):
            pool = _sign_pool_mean(w)
            ratio[t][0] += float(np.abs(w[k]).sum())
            ratio[t][1] += float(pool[k].sum())
            layer[f"magnitude_over_pool_{t}"] = float(np.abs(w[k]).sum() / pool[k].sum()) if n_k else None
        layers.append(layer)
    return {"kept": kept, "change": (move_num / move_den) ** 0.5, "signs_changed": flips / kept,
            "magnitude_correlation": corr_sum / corr_n,
            "magnitude_over_pool_0": ratio[0][0] / ratio[0][1],
            "magnitude_over_pool_1000": ratio[1000][0] / ratio[1000][1], "layers": layers}


def stored_scores(name: str, seed: int) -> dict:
    rows = json.loads((REPO / "results" / "sign_retention.json").read_text(encoding="utf-8"))["rows"]
    hit = [r for r in rows if r["setting"] == "ResNet-20, rewind to iteration 1000"
           and abs(r["sparsity"] - SPARSITY) < 1e-9 and r["seed"] == seed]
    if len(hit) != 1:
        raise SystemExit(f"sign_retention.json has {len(hit)} rows for ResNet-20 seed {seed}")
    return {k: hit[0][k] for k in ("real", "sign_rule_mean", "matched_mean")}


def load_out() -> dict:
    return json.loads(OUT.read_text(encoding="utf-8")) if OUT.exists() else {}


def device_name(cfg: P.TrainConfig) -> str:
    dev = cfg.resolved_device()
    return P.torch.cuda.get_device_name(0) if dev == "cuda" else dev


def run_weights(cache: Path) -> None:
    out = load_out()
    part, ds = {}, None
    for net, files in CELLS.items():
        for seed, name in files.items():
            cfg = config_of(name)
            P.configure_backend(cfg)
            ds = ds or P.load_dataset(cfg.dataset, cfg.resolved_device())
            masks, w0, w1000, source = load_cell(cfg, ds, cache)
            s = weight_summary(masks, w0, w1000)
            s.update({"results_file": name, "theta_1000": source, "device": device_name(cfg)})
            part[f"{net} seed {seed}"] = s
            print(f"{net:9s} seed {seed}: change {s['change']:.3f}, signs changed {s['signs_changed']:.3f}, "
                  f"magnitude correlation {s['magnitude_correlation']:.3f}, magnitude over pool "
                  f"{s['magnitude_over_pool_0']:.3f} -> {s['magnitude_over_pool_1000']:.3f}", flush=True)
    out["weights"] = part
    OUT.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print("wrote", OUT)


def run_transplant(seeds, check: bool, cache: Path) -> None:
    try:  # High priority affects speed only. Without it, Windows can run the dispatch threads on efficiency cores.
        import psutil
        psutil.Process().nice(psutil.HIGH_PRIORITY_CLASS)
    except Exception:
        pass
    P.REWIND_CACHE_DIR = cache
    jobs = [("transplant", s) for s in seeds] + ([("real", 0)] if check else [])
    ds = None
    for mode, seed in jobs:
        name = CELLS["ResNet-20"][seed]
        cfg = config_of(name)
        P.configure_backend(cfg)
        ds = ds or P.load_dataset(cfg.dataset, cfg.resolved_device())
        masks, w0, w1000, _ = load_cell(cfg, ds, cache)
        weights = tuple(np.sign(b) * np.abs(a) for a, b in zip(w0, w1000)) if mode == "transplant" else w1000
        t = time.time()
        res = P.train_and_score(MaskedNet(masks, weights), cfg, ds, return_metrics=True)
        rec = {"mode": mode, "seed": seed, "accuracy": float(res["accuracy"]), "loss": float(res["loss"]),
               "seconds": round(time.time() - t), "device": device_name(cfg), "results_file": name,
               "stored": stored_scores(name, seed)}
        out = load_out()
        out["transplant"] = [r for r in out.get("transplant", [])
                             if (r["mode"], r["seed"]) != (mode, seed)] + [rec]
        OUT.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
        print(f"{mode} seed {seed}: accuracy {rec['accuracy']:.4f} (stored real {rec['stored']['real']:.4f}, "
              f"sign-rule mean {rec['stored']['sign_rule_mean']:.4f})", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("part", choices=("weights", "transplant"))
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--check", action="store_true", help="also retrain the unmodified seed-0 mask")
    ap.add_argument("--cache", default=str(Path.home() / ".cache" / "nullsplit" / "rewind"),
                    help="where rebuilt rewinding points are cached (rewind_<fingerprint>.pt)")
    args = ap.parse_args()
    cache = Path(args.cache)
    if args.part == "weights":
        run_weights(cache)
    else:
        run_transplant(args.seeds, args.check, cache)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
