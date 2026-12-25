"""Case study A: decompose the layerwise-rearranging ablation over a method x sparsity grid.

Frankle, Dziugaite, Roy and Carbin (2021) sanity-check pruning at initialization by shuffling
each mask within its layers and asking whether the method's advantage survives. The shuffle
moves the mask while the weights stay in place, so it also changes which weight values survive,
and the accuracy gap it reports is the sum of two terms:

    z_naive = z_wiring + delta_omega
              (where to cut) + (which weights to keep)

This script measures both. For every (method, sparsity) cell it builds the real mask, draws
``n`` shuffled masks and ``K`` weight permutations of the real mask, trains all of them, and
runs the decomposition. It also reports two closed-form placement diagnostics of each mask
(``placement_z`` and the pooled magnitude atypicality), which need no training.

Staging. Every score is content-addressed in a JSONL cache, and the null and matched draws use
seed prefixes, so a later run at larger ``n`` and ``K`` reuses an earlier run's scores exactly.
A grid can therefore be started with small counts and extended later without repeating any
training.

Usage
-----
    # small first pass, about 25 minutes on one consumer GPU
    python scripts/run_pruning_case.py --n-nulls 40 --n-draws 20 --families literal

    # 200 nulls and 50 matched draws under both families, plus the denominator correction
    python scripts/run_pruning_case.py --n-nulls 200 --n-draws 50 \
        --families literal exact --variance-cells magnitude@0.98 synflow@0.98
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from nullsplit import decompose, decompose_variance  # noqa: E402
from nullsplit.masks import (  # noqa: E402
    MASK_SHUFFLE_EXACT,
    MASK_SHUFFLE_LITERAL,
    magnitude_atypicality,
    permute_within_sign,
    placement_atypicality,
)
from nullsplit.stats import ensemble_p  # noqa: E402
from nullsplit.variance import variance_draws  # noqa: E402
from nullsplit.pruning import (  # noqa: E402
    TrainConfig,
    TrainingScorer,
    build_imp_masks,
    build_mask,
    layer_density,
    load_dataset,
)

FAMILIES = {"literal": MASK_SHUFFLE_LITERAL, "exact": MASK_SHUFFLE_EXACT}
#: ``imp`` is not a pruning-at-initialization method and is handled separately, because its
#: masks come off one iterative training path rather than from a single scoring pass. It is in
#: the grid because it is the method for which Frankle et al. found that the rearranging
#: ablation lowers accuracy.
METHODS = ["random", "magnitude", "snip", "grasp", "synflow", "imp"]

# decompose()'s own defaults. Reproduced here because the driver has to build exactly the
# structures decompose would have built, so that the scores it precomputes are cache hits.
NULL_SEED_OFFSET = 0
DRAW_SEED_OFFSET = 10_000
#: Draws of the sign-preserving weight rule. A separate seed stream, so that adding --sign-split
#: to an existing run reuses every cached score and only adds its own.
from nullsplit.provenance import portable  # noqa: E402

SIGN_SEED_OFFSET = 20_000


def provenance(args) -> dict:
    """argv and versions on every results file, so a number can always be traced to a run."""
    import torch

    return {
        "argv": portable(sys.argv, REPO),
        "args": portable(vars(args), REPO),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "numpy": np.__version__,
        "torch": torch.__version__,
        "device": (f"{args.device}: " + torch.cuda.get_device_name(0)) if args.device == "cuda"
                  else args.device,
        "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }


def parse_cell(text: str) -> tuple[str, float]:
    method, _, sparsity = text.partition("@")
    if method not in METHODS or not sparsity:
        raise argparse.ArgumentTypeError(f"expected method@sparsity, got {text!r}")
    return method, float(sparsity)


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--dataset", default="mnist")
    ap.add_argument("--model", default="lenet_300_100")
    ap.add_argument("--methods", nargs="+", default=[m for m in METHODS if m != "imp"],
                    choices=METHODS)
    ap.add_argument("--imp-rate", type=float, default=0.2,
                    help="fraction of surviving weights removed per IMP level")
    ap.add_argument("--sparsities", nargs="+", type=float, default=[0.90, 0.95, 0.98, 0.99])
    ap.add_argument("--families", nargs="+", default=["literal"], choices=sorted(FAMILIES))
    ap.add_argument("--n-nulls", type=int, default=40)
    ap.add_argument("--n-draws", type=int, default=20)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--optimizer", default="sgd", choices=["sgd", "adam"])
    ap.add_argument("--lr", type=float, default=0.1)
    ap.add_argument("--momentum", type=float, default=0.0)
    ap.add_argument("--weight-decay", type=float, default=0.0)
    ap.add_argument("--milestones", nargs="*", type=int, default=[],
                    help="epochs at which lr is multiplied by --gamma. A decayed schedule "
                         "stabilises the final accuracy and so reduces the null SD, which "
                         "measures noise. Choose the schedule by the null SD, not by the z")
    ap.add_argument("--gamma", type=float, default=0.1)
    ap.add_argument("--rewind-steps", type=int, default=0,
                    help="late rewinding, in optimizer steps. 0 is rewind-to-init, the MNIST "
                         "setting. Frankle et al. use 1000 for ResNet-20. Under late rewinding "
                         "theta_k is the initialization every structure carries")
    ap.add_argument("--rewind-mode", default="weight", choices=["weight", "lr"],
                    help="how one IMP round hands its weights to the next. 'weight' rewinds "
                         "the survivors to theta_k (the lottery-ticket procedure; every "
                         "structure carries theta_k). 'lr' is learning-rate rewinding: the "
                         "survivors keep their trained values and only the schedule restarts, "
                         "so every structure carries the previous round's trained weights on "
                         "that round's support, the null shuffles the last cut among the "
                         "survivors and the matched side permutes the trained values among "
                         "them. IMP only; --rewind-steps must be 0")
    ap.add_argument("--seed", type=int, default=0,
                    help="replicate seed. Sets the initialization and the data order together, "
                         "so a different value redraws theta_0, and therefore every method's "
                         "mask, as well as the training run. It changes the config "
                         "fingerprint, so replicates never share cache entries")
    ap.add_argument("--group", type=int, default=64,
                    help="structures trained simultaneously; part of the cache identity")
    ap.add_argument("--sequential", action="store_true",
                    help="train one at a time. Slower by about 20x, and the reference path")
    ap.add_argument("--variance-cells", nargs="*", type=parse_cell, default=[],
                    help="cells to also run the denominator correction on, as method@sparsity")
    ap.add_argument("--variance-topologies", type=int, default=30)
    ap.add_argument("--variance-draws", type=int, default=40,
                    help="weight-rule draws per fixed topology. The estimator subtracts "
                         "var_placement / K, so where placement dominates the ensemble "
                         "variance a small K leaves sigma_rewiring at its floor whatever "
                         "--variance-topologies is set to")
    ap.add_argument("--scores", nargs="+", default=["accuracy", "loss"],
                    choices=["accuracy", "loss"],
                    help="readouts to decompose. Accuracy is the readout the ablation reports; "
                         "on a 10k test set it carries about 0.22pp of binomial noise, the "
                         "same order as the effects. Cross-entropy shows whether a term "
                         "reflects the structures or test-set noise. Both are recorded on the "
                         "same runs, so the second readout needs no extra training")
    ap.add_argument("--sign-split", action="store_true",
                    help="split delta_omega into a sign part and a magnitude part, by scoring "
                         "K draws of a weight rule that permutes within sign classes. Costs K "
                         "extra runs per cell and needs no second null ensemble, since both "
                         "expectations are taken on the real topology and divided by the same "
                         "sigma. Tests the argument of Zhou et al. (2019) that a lottery "
                         "ticket carries mainly its initialization's signs")
    ap.add_argument("--diagnostics-only", action="store_true",
                    help="print the atypicality table and stop, training nothing")
    ap.add_argument("--cache", default=str(REPO / "results" / "pruning_scores.jsonl"))
    ap.add_argument("--out", default=str(REPO / "results" / "pruning_case_a.json"))
    ap.add_argument("--device", default=os.environ.get("NULLSPLIT_DEVICE", "cuda"),
                    choices=["cuda", "mps", "cpu"],
                    help="accelerator; part of the cache fingerprint, so runs on different "
                         "device types never share a cell. Default: $NULLSPLIT_DEVICE or cuda. "
                         "A device that is not available is an error, never a silent fallback")
    args = ap.parse_args()

    import torch
    available = {"cuda": torch.cuda.is_available(),
                 "mps": getattr(torch.backends, "mps", None) is not None
                        and torch.backends.mps.is_available(),
                 "cpu": True}
    if not available[args.device]:
        sys.exit(f"--device {args.device} requested but not available on this machine. Pass the "
                 f"device you have (mps on Apple silicon, cpu otherwise); it becomes part of the "
                 f"cache key, so nothing is mixed with runs from other hardware.")

    if args.rewind_mode == "lr":
        if args.methods != ["imp"]:
            sys.exit("--rewind-mode lr is a property of the IMP path; pass --methods imp alone "
                     "(the initialization-time methods have no rounds to rewind between)")
        if args.rewind_steps != 0:
            sys.exit("--rewind-mode lr has no theta_k; leave --rewind-steps at 0")
        if not args.sequential:
            sys.exit("--rewind-mode lr needs --sequential: every structure carries the previous "
                     "round's network state, which the batched trainer cannot hold per structure")

    cfg = TrainConfig(
        device=args.device,
        dataset=args.dataset,
        model=args.model,
        epochs=args.epochs,
        batch_size=args.batch_size,
        optimizer=args.optimizer,
        lr=args.lr,
        momentum=args.momentum,
        weight_decay=args.weight_decay,
        milestones=tuple(args.milestones),
        gamma=args.gamma,
        init_seed=args.seed,
        data_seed=args.seed,
        rewind_steps=args.rewind_steps,
        rewind_mode=args.rewind_mode,
    )
    ds = load_dataset(cfg.dataset, cfg.resolved_device())
    print(f"{cfg.model} on {cfg.dataset}, {cfg.epochs} epochs, {cfg.optimizer} lr={cfg.lr}")
    print(f"config fingerprint {cfg.fingerprint()}   device {cfg.resolved_device()}\n")

    # ---- closed-form diagnostics, no training: the placement statistics of each mask -----
    cells = {}
    import nullsplit.pruning as _pruning
    _pruning.REWIND_CACHE_DIR = Path(args.cache).parent / "imp_masks"
    if cfg.rewind_steps > 0:
        print(f"late rewinding to step {cfg.rewind_steps}: theta_k is the initialization\n")
    if cfg.rewind_mode == "lr":
        print("learning-rate rewinding: every structure carries the previous round's trained "
              "weights on that round's support, and its network state\n")
    if "imp" in args.methods:
        print("building IMP masks (one pruning path serves every target)", flush=True)
        for sparsity, net in build_imp_masks(
            args.sparsities, cfg, ds, rate=args.imp_rate,
            cache_dir=Path(args.cache).parent / "imp_masks",
        ).items():
            cells[("imp", sparsity)] = net
        print()

    print(f"{'method':10s} {'sparsity':>8s} {'placement_z':>12s} {'pooled':>8s}  layer density")
    print("-" * 78)
    for method in args.methods:
        for sparsity in args.sparsities:
            net = cells.get((method, sparsity))
            if net is None:
                net = build_mask(method, sparsity, cfg, ds)
                cells[(method, sparsity)] = net
            print(f"{method:10s} {sparsity:8.2f} {placement_atypicality(net):12.1f} "
                  f"{magnitude_atypicality(net):8.3f}  "
                  f"{', '.join(f'{d:.3f}' for d in layer_density(net))}")
    print()

    report = {
        "provenance": provenance(args),
        "config": {"fingerprint": cfg.fingerprint(), **{k: v for k, v in vars(cfg).items()}},
        "diagnostics": [
            {
                "method": m,
                "sparsity": s,
                "placement_z": placement_atypicality(net),
                "magnitude_atypicality": magnitude_atypicality(net),
                "layer_density": list(layer_density(net)),
                "achieved_sparsity": net.sparsity,
            }
            for (m, s), net in cells.items()
        ],
        "cells": [],
        "variance": [],
    }

    if args.diagnostics_only:
        write(report, args.out)
        return

    scorer = TrainingScorer(
        cfg,
        cache_path=args.cache,
        ds=ds,
        verbose=True,
        batched=not args.sequential,
        models_per_batch=args.group,
        score=args.scores[0],
    )

    t_start = time.time()
    for (method, sparsity), net in cells.items():
        print(f"== {method} @ {sparsity:.0%} "
              f"(placement_z {placement_atypicality(net):+.1f}) ==", flush=True)

        # Build every structure this cell needs, then train them in one batched pass so the
        # real structure, the nulls and the matched draws all get identical arithmetic.
        matched = [
            MASK_SHUFFLE_LITERAL.weight_rule(net, DRAW_SEED_OFFSET + j)
            for j in range(args.n_draws)
        ]
        nulls = {
            name: [FAMILIES[name].rewiring(net, NULL_SEED_OFFSET + i)
                   for i in range(args.n_nulls)]
            for name in args.families
        }
        sign_draws = (
            [permute_within_sign(net, SIGN_SEED_OFFSET + j) for j in range(args.n_draws)]
            if args.sign_split else []
        )
        pool = ([net] + matched + sign_draws
                + [s for name in args.families for s in nulls[name]])
        scorer.score_many(pool)

        for metric in args.scores:
            # Accuracy is higher-is-better, test loss is not. decompose orients internally, so
            # a positive z always means the real mask did better whichever readout is in play.
            higher = metric == "accuracy"
            for name in args.families:
                family = FAMILIES[name]
                r = decompose(
                    net,
                    scorer.as_score(metric),
                    family,
                    n_nulls=args.n_nulls,
                    n_draws=args.n_draws,
                    higher_is_better=higher,
                    null_scores=scorer.values(nulls[name], metric),
                    matched_scores=scorer.values(matched, metric),
                )
                share = "n/a" if r.share_placement is None else f"{r.share_placement:+.1%}"
                print(f"   [{metric[:4]}/{name}] real {r.real_score:.4f} "
                      f" null {r.null_mean:.4f} +/-{r.null_sd:.4f} "
                      f" matched {r.matched_mean:.4f}")
                print(f"   [{metric[:4]}/{name}] naive {r.z_naive:+.2f} = wiring "
                      f"{r.z_wiring:+.2f} +/-{r.z_mc_se:.2f} MC  +  delta_omega "
                      f"{r.delta_omega:+.2f} (p {r.p_placement:.3g}"
                      f"{'*' if r.p_placement_at_floor else ''})"
                      f"   placement share {share}", flush=True)

                # Split delta_omega, if asked. Both expectations live on the real topology and
                # are divided by the same sigma the decomposition already used, so the two parts
                # add back to delta_omega exactly and no second null ensemble is involved.
                split = {}
                if sign_draws:
                    orient = 1.0 if higher else -1.0
                    signed = orient * np.asarray(scorer.values(sign_draws, metric), dtype=float)
                    real_o = orient * r.real_score
                    matched_o = orient * r.matched_mean
                    sigma = r.null_sd
                    p_mag = ensemble_p(real_o, signed, n_null=len(signed))
                    split = {
                        "delta_magnitude": float((real_o - signed.mean()) / sigma),
                        "delta_sign": float((signed.mean() - matched_o) / sigma),
                        "sign_rule_mean": float(signed.mean() * orient),
                        "p_magnitude": p_mag["p_value"],
                        "p_magnitude_at_floor": p_mag["p_at_floor"],
                        "n_sign_draws": int(len(signed)),
                    }
                    print(f"   [{metric[:4]}/{name}] delta_omega {r.delta_omega:+.2f}"
                          f" = magnitude {split['delta_magnitude']:+.2f}"
                          f" (p {split['p_magnitude']:.3g}) + sign "
                          f"{split['delta_sign']:+.2f}", flush=True)

                report["cells"].append({
                    "method": method,
                    "sparsity": sparsity,
                    "family": name,
                    "score": metric,
                    "higher_is_better": higher,
                    **split,
                    "placement_z": placement_atypicality(net),
                    "z_naive": r.z_naive,
                    "z_wiring": r.z_wiring,
                    "delta_omega": r.delta_omega,
                    "z_mc_se": r.z_mc_se,
                    "z_draw_sd": r.z_draw_sd,
                    "share_placement": r.share_placement,
                    "real_score": r.real_score,
                    "matched_mean": r.matched_mean,
                    "null_mean": r.null_mean,
                    "null_sd": r.null_sd,
                    "p_naive": r.p_naive,
                    "p_naive_at_floor": r.p_naive_at_floor,
                    "p_wiring": r.p_wiring,
                    "p_placement": r.p_placement,
                    "p_placement_floor": r.p_placement_floor,
                    "p_placement_at_floor": r.p_placement_at_floor,
                    "n_nulls": r.n_nulls,
                    "n_draws": r.n_draws,
                    "null_scores": r.null_scores,
                    "matched_scores": r.matched_scores,
                })
        print(f"   {scorer.stats()}\n", flush=True)
        write(report, args.out)

    # ---- the denominator, which the numerator's correction leaves untouched --------------
    #
    # Always the exactly-paired family, whatever --families asked for. The literal family
    # (the ablation as Frankle et al. define it) has no weight rule separate from its rewiring,
    # so conditioning on one of its shuffled masks leaves nothing random and its conditional
    # variance is zero by construction; decompose_variance refuses it for that reason. The two
    # families agree on the numerator, which is why the inflation factor measured here is also
    # applied to the literal family.
    for method, sparsity in args.variance_cells:
        net = cells.get((method, sparsity)) or build_mask(method, sparsity, cfg, ds)
        family = MASK_SHUFFLE_EXACT
        print(f"== variance split: {method} @ {sparsity:.0%} [{family.name}] ==", flush=True)
        # Scored in chunks rather than all at once. A cell here is n_topologies * n_draws
        # structures, each with its own copy of the initialization, so holding all of them in
        # memory at once (1200 at the defaults) takes about 2.5 GB of host memory. The chunk is
        # a whole number of batched groups, so the arithmetic is unchanged.
        chunk = max(args.group * 5, args.group)
        pending = []
        for _, _, d in variance_draws(
            net, family,
            n_topologies=args.variance_topologies, n_draws=args.variance_draws,
        ):
            pending.append(d)
            if len(pending) >= chunk:
                scorer.score_many(pending)
                pending = []
        if pending:
            scorer.score_many(pending)
        for metric in args.scores:
            v = decompose_variance(
                net, scorer.as_score(metric), family,
                n_topologies=args.variance_topologies, n_draws=args.variance_draws,
                higher_is_better=(metric == "accuracy"),
            )
            print(f"   [{metric}] " + v.summary().replace("\n", "\n   "), flush=True)
            for name in args.families:
                wiring = next(
                    (c["z_wiring"] for c in report["cells"]
                     if c["method"] == method and c["sparsity"] == sparsity
                     and c["family"] == name and c["score"] == metric),
                    None,
                )
                report["variance"].append({
                    "method": method,
                    "sparsity": sparsity,
                    "family": name,
                    "score": metric,
                    "variance_measured_on": family.name,
                    "sigma_total": v.sigma_total,
                    "sigma_rewiring": v.sigma_rewiring,
                    "sigma_placement": v.sigma_placement,
                    "placement_share_of_variance": v.placement_share,
                    # An infinite inflation factor means the rewiring variance hit its floor and
                    # could not be distinguished from zero. json.dumps would write the bare token
                    # Infinity, which is not valid JSON, so it is stored as null and hit_floor
                    # records the case.
                    "inflation": _finite(v.inflation),
                    "inflation_lower": _finite(v.inflation_lower),
                    "sigma_rewiring_upper": v.sigma_rewiring_upper,
                    "hit_floor": v.placement_variance_underestimated,
                    "n_topologies": v.n_topologies,
                    "n_draws": v.n_draws,
                    "z_wiring": wiring,
                    "z_star": None if wiring is None else _finite(v.corrected_z(wiring)),
                    "z_star_conservative": (
                        None if wiring is None
                        else _finite(v.corrected_z_conservative(wiring))
                    ),
                    "topology_means": v.topology_means,
                    "topology_sds": v.topology_sds,
                })
        write(report, args.out)

    report["scorer"] = scorer.stats()
    report["wall_seconds"] = round(time.time() - t_start, 1)
    write(report, args.out)
    print(f"\n{scorer.stats()}   total {report['wall_seconds']:.0f}s")
    summarise(report)


def _finite(x):
    """None for anything JSON cannot hold, so a floored variance never becomes bad JSON."""
    return None if x is None or not np.isfinite(x) else float(x)


def write(report: dict, out: str) -> None:
    path = Path(out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2))


def summarise(report: dict) -> None:
    rows = report["cells"]
    if not rows:
        return
    print(f"\n{'method':10s} {'spars':>6s} {'score':>9s} {'fam':>8s} {'plc_z':>7s} "
          f"{'naive':>8s} {'wiring':>8s} {'+/-MC':>6s} {'delta':>8s} {'p_plc':>7s} "
          f"{'share':>7s}")
    print("-" * 92)
    for c in sorted(rows, key=lambda c: (c["score"], c["method"], c["sparsity"], c["family"])):
        share = "n/a" if c["share_placement"] is None else f"{c['share_placement']:+.0%}"
        p = c.get("p_placement")
        ptxt = "n/a" if p is None else (f"<{c['p_placement_floor']:.3f}"
                                        if c.get("p_placement_at_floor") else f"{p:.3f}")
        print(f"{c['method']:10s} {c['sparsity']:6.2f} {c['score']:>9s} {c['family']:>8s} "
              f"{c['placement_z']:7.0f} {c['z_naive']:+8.2f} {c['z_wiring']:+8.2f} "
              f"{c['z_mc_se']:6.2f} {c['delta_omega']:+8.2f} {ptxt:>7s} {share:>7s}")

    # The random arm is the calibration for delta_omega. A mask with no placement structure
    # still lands somewhere off its matched mean, because the real structure is a single draw,
    # and this says how far. A placement term inside that band cannot be told apart from this
    # scatter, whatever its sign.
    control = [abs(c["delta_omega"]) for c in rows if c["method"] == "random"]
    if control:
        print(f"\nrandom-mask control: |delta_omega| reaches {max(control):.2f} with no "
              f"placement structure present at all.")
        strong = [c for c in rows
                  if c["method"] != "random" and c.get("p_placement", 1.0) < 0.05]
        cells = sorted({(c["method"], c["sparsity"]) for c in strong})
        print(f"cells whose placement term survives its own permutation test at p<0.05: "
              f"{len(strong)}/{len([c for c in rows if c['method'] != 'random'])} rows, "
              f"over {len(cells)} distinct cells")
        for m, s in cells:
            print(f"    {m} @ {s:.0%}")


if __name__ == "__main__":
    main()
