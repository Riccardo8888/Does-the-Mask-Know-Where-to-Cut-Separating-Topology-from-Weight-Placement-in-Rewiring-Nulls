"""Case study B, denominator: the connectome decomposition with the null variance split as well.

Splitting the null variance (Section 3.2) needs matched draws scored on fixed rewired
supports as well as on the observed topology. For each graph and null family this script
scores the numerator ensemble (n null draws, K matched draws) and T rewired supports with K
placements each, then reports the wiring term, the variance split, and the bound on z_star:

    sigma^2 = sigma^2_rewiring + sigma^2_placement
    z_star  = [ s_bar_w(A) - mu ] / sigma_rewiring

The cost is ``n_topologies * variance_draws`` scores per graph and family on top of the
numerator, so the scores are computed in a process pool. The scorer runs on the CPU. The null
structures are built once each, in the same pool. The annealed family places weights by
simulated annealing in pure Python, and built serially this step would take longer than the
scoring. ``decompose`` and ``decompose_variance`` then receive a copy of the family whose
operations look the prebuilt structures up by seed, so they see exactly what the family itself
would return.

The output is rewritten after every graph. A rerun with the same ``--out`` keeps the graphs
already in it and computes only the rest; ``--fresh`` starts over.

The score is ``reservoirs.tasks.score_narma_adjacency`` (NARMA-10) or ``score_mc_adjacency``
(memory capacity, ``--task mc``); the ``reservoirs`` package is at the
root of this repository, so ``--supplement .`` finds it. The per-support means and standard
deviations are stored in ``results/connectome_variance.json``, so the variance split and the
bound on z_star can also be recomputed from that file without rescoring
(``scripts/recompute_variance_bounds.py --check``).

Usage
-----
    python scripts/connectome_variance.py --supplement . \\
        --families degree_preserving annealed --n-nulls 200 --n-draws 50 \\
        --n-topologies 40 --variance-draws 50 --workers 6 --out results/connectome_variance.json
"""
from __future__ import annotations

# Pin BLAS threads before numpy is imported, in this process and in every spawned worker, which
# re-executes this module. Without it the workers oversubscribe the cores and a single score
# becomes about a hundred times slower.
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import dataclasses
import hashlib
import json
import platform
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import networkx as nx
import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from nullsplit import decompose, decompose_variance  # noqa: E402
from nullsplit.graphs import ANNEALED, DEGREE_PRESERVING, RANK_MATCHED_RS  # noqa: E402

FAMILIES = {
    "degree_preserving": DEGREE_PRESERVING,
    "annealed": ANNEALED,
    "rank_matched_rs": RANK_MATCHED_RS,
}

_SCORE = None


#: Scores the reservoir package provides, by task name. Both are oriented higher-is-better:
#: NARMA-10 returns the negative NRMSE, memory capacity the total capacity.
TASKS = {"narma": "score_narma_adjacency", "mc": "score_mc_adjacency"}


def _init_worker(supplement: str, task: str = "narma") -> None:
    global _SCORE
    sys.path.insert(0, supplement)
    import reservoirs.tasks

    _SCORE = getattr(reservoirs.tasks, TASKS[task])


def _score_one(A: np.ndarray) -> float:
    return float(_SCORE(A))


#: Seeds, as ``decompose`` and ``variance_draws`` use them by default.
NULL_SEED0, DRAW_SEED0, VARIANCE_DRAW_SEED0 = 0, 10_000, 500_000

#: Variance draws per build job. Each job rebuilds its rewired support once, so smaller chunks
#: spread the work over more cores at the price of more rewirings.
DRAWS_PER_JOB = 10


def _build(job):
    """Build null structures in a worker, exactly as the family's own operations would.

    ``("rewire", family, A, seed)`` is one null draw, ``("weight", family, A, seed)`` one matched
    draw, and ``("variance", family, A, (t, js))`` the weight-rule draws ``js`` on rewired support
    ``t``, built as :func:`nullsplit.variance.variance_draws` builds them.
    """
    kind, fam_name, A, arg = job
    family = FAMILIES[fam_name]
    if kind == "rewire":
        return family.rewiring(A, NULL_SEED0 + arg)
    if kind == "weight":
        return family.weight_rule(A, DRAW_SEED0 + arg)
    t, js = arg
    rewired = family.rewiring(A, NULL_SEED0 + t)
    return [family.reweight(rewired, A, VARIANCE_DRAW_SEED0 + 1000 * t + j) for j in js]


def prebuilt_family(pool, family, A, *, n_nulls, n_draws, n_topologies, variance_draws_):
    """Build every structure the numerator and the variance split need, in the pool, once.

    Returns the family with its three operations replaced by lookups of those structures, which
    raise if asked for a seed or a structure that was not built, and the list of all structures.
    """
    fam_name = next(k for k, v in FAMILIES.items() if v is family)
    n_rewire = max(n_nulls, n_topologies)
    jobs = [("rewire", fam_name, A, i) for i in range(n_rewire)]
    jobs += [("weight", fam_name, A, j) for j in range(n_draws)]
    chunks = [(t, list(range(j0, min(j0 + DRAWS_PER_JOB, variance_draws_))))
              for t in range(n_topologies) for j0 in range(0, variance_draws_, DRAWS_PER_JOB)]
    jobs += [("variance", fam_name, A, c) for c in chunks]
    built = list(pool.map(_build, jobs, chunksize=1))

    rewired = {NULL_SEED0 + i: built[i] for i in range(n_rewire)}
    matched = {DRAW_SEED0 + j: built[n_rewire + j] for j in range(n_draws)}
    variance = {}
    for (t, js), draws in zip(chunks, built[n_rewire + n_draws:]):
        for j, d in zip(js, draws):
            variance[VARIANCE_DRAW_SEED0 + 1000 * t + j] = (t, d)

    def rewiring(S, seed):
        if S is not A:
            raise KeyError("prebuilt family asked to rewire a structure it was not built for")
        return rewired[seed]

    def weight_rule(S, seed):
        if S is not A:
            raise KeyError("prebuilt family asked to reweight a structure it was not built for")
        return matched[seed]

    def reweight(topology, reference, seed):
        t, d = variance[seed]
        if reference is not A or topology is not rewired[NULL_SEED0 + t]:
            raise KeyError("prebuilt family asked for a variance draw it was not built for")
        return d

    lookup = dataclasses.replace(family, rewiring=rewiring, weight_rule=weight_rule,
                                 reweight=reweight)
    structures = ([A] + [rewired[NULL_SEED0 + i] for i in range(n_nulls)]
                  + list(matched.values()) + [d for _, d in variance.values()])
    return lookup, structures


def finite(x):
    """None for anything JSON cannot hold.

    ``z_star`` is infinite exactly when the rewiring variance hit its floor, which means the run
    could not separate it from zero. ``json.dumps`` writes that as the bare token ``Infinity``,
    which is not JSON and which most parsers reject or mangle, so it is stored as null and the
    accompanying ``hit_floor`` flag carries the meaning.
    """
    return None if x is None or not np.isfinite(x) else float(x)


def key_of(A: np.ndarray) -> str:
    """Content address for a weighted adjacency, so a pooled score can be looked back up."""
    return hashlib.blake2b(
        np.ascontiguousarray(A, dtype=np.float64).tobytes(), digest_size=16
    ).hexdigest()


def load_adults(graph_dir: Path, max_graphs: int = 0):
    paths = sorted(Path(graph_dir).glob("*.graphml"))
    if max_graphs:
        paths = paths[:max_graphs]
    if not paths:
        raise SystemExit(f"no connectome graphs under {graph_dir}; "
                         "put them in place with scripts/fetch_connectomes.py")
    out = []
    for p in paths:
        G = nx.read_graphml(p)
        A = nx.to_numpy_array(G, weight="number_of_fibers")
        A = 0.5 * (A + A.T)
        np.fill_diagonal(A, 0.0)
        w = A[np.triu_indices(A.shape[0], 1)]
        if len(np.unique(w[w != 0])) < 100:
            raise SystemExit(
                f"{p.name} looks unweighted. networkx returns all-ones when the edge attribute "
                "is missing, and a constant weight multiset makes every re-placement the "
                "identity, so every number below would be meaningless."
            )
        out.append((p.stem, A))
    return out


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--supplement", required=True,
                    help="directory containing the reservoir scorer package reservoirs.tasks")
    ap.add_argument("--families", nargs="+", default=["degree_preserving", "annealed"],
                    choices=sorted(FAMILIES))
    ap.add_argument("--n-nulls", type=int, default=200)
    ap.add_argument("--n-draws", type=int, default=50)
    ap.add_argument("--n-topologies", type=int, default=40)
    ap.add_argument("--variance-draws", type=int, default=50,
                    help="weight-rule draws per fixed topology. Higher than the library "
                         "default because the quantity subtracted off is var_placement / K, "
                         "and where placement dominates the ensemble variance, as it does "
                         "here, a small K leaves sigma_rewiring unresolvable at any number of "
                         "topologies")
    ap.add_argument("--workers", type=int, default=6,
                    help="process pool size (a positive integer; there is no -1 for all cores)")
    ap.add_argument("--graph-dir", default=str(REPO / "data" / "connectomes" / "scale83"),
                    help="folder of GraphML connectomes (edge weight number_of_fibers)")
    ap.add_argument("--max-graphs", type=int, default=0,
                    help="use only the first N graphs in name order (0 means all)")
    ap.add_argument("--task", choices=sorted(TASKS), default="narma",
                    help="narma: NARMA-10 goodness (-NRMSE); mc: total memory capacity")
    ap.add_argument("--out", default=str(REPO / "results" / "connectome_variance.json"))
    ap.add_argument("--fresh", action="store_true",
                    help="ignore graphs already in --out and compute every graph again")
    args = ap.parse_args()

    sup = Path(args.supplement).expanduser().resolve()
    if not (sup / "reservoirs" / "tasks.py").exists():
        raise SystemExit(f"no reservoirs/tasks.py under {sup}")

    graphs = load_adults(Path(args.graph_dir), args.max_graphs)
    print(f"{len(graphs)} adult graphs, N={graphs[0][1].shape[0]}")
    print(f"n_nulls={args.n_nulls} n_draws={args.n_draws} "
          f"n_topologies={args.n_topologies} variance_draws={args.variance_draws} "
          f"workers={args.workers}\n", flush=True)

    from nullsplit.provenance import portable

    provenance = {
        "argv": portable(sys.argv, REPO),
        "args": portable(vars(args), REPO),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "numpy": np.__version__,
        "networkx": nx.__version__,
        "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    report = {"provenance": provenance, "graphs": []}
    out_path = Path(args.out)
    if out_path.exists() and not args.fresh:
        try:
            previous = json.loads(out_path.read_text())
        except json.JSONDecodeError as exc:
            raise SystemExit(f"{out_path} is not valid JSON ({exc}); move it aside or pass "
                             "--fresh") from None
        report["graphs"] = previous.get("graphs", [])
        report["earlier_runs"] = previous.get("earlier_runs", []) + [previous.get("provenance")]
        print(f"resuming: {len(report['graphs'])} graph rows already in {out_path}\n",
              flush=True)
    done = {(r["graph"], r["family"]) for r in report["graphs"]}
    t_start = time.time()

    with ProcessPoolExecutor(args.workers, initializer=_init_worker, initargs=(str(sup), args.task)) as pool:
        cache: dict[str, float] = {}

        def score(A):
            return cache[key_of(A)]

        def fill(structures):
            """Score everything not already held, in one pooled pass."""
            todo, seen = [], set()
            for s in structures:
                k = key_of(s)
                if k not in cache and k not in seen:
                    seen.add(k)
                    todo.append(s)
            if todo:
                for s, val in zip(todo, pool.map(_score_one, todo, chunksize=4)):
                    cache[key_of(s)] = val
            return len(todo)

        for fam_name in args.families:
            for name, A in graphs:
                if (name, fam_name) in done:
                    continue
                t0 = time.time()
                cache.clear()

                # Every structure, built once in the pool; the lookup family hands them to
                # decompose and decompose_variance in the order they ask for them.
                family, structures = prebuilt_family(
                    pool, FAMILIES[fam_name], A, n_nulls=args.n_nulls, n_draws=args.n_draws,
                    n_topologies=args.n_topologies, variance_draws_=args.variance_draws)
                n_new = fill(structures)
                r = decompose(A, score, family, n_nulls=args.n_nulls, n_draws=args.n_draws,
                              higher_is_better=True, n_perm=20_000)
                v = decompose_variance(A, score, family, n_topologies=args.n_topologies,
                                       n_draws=args.variance_draws, higher_is_better=True)
                z_star = v.corrected_z(r.z_wiring)
                z_star_cons = v.corrected_z_conservative(r.z_wiring)

                print(f"  {name:34s} naive {r.z_naive:+6.2f}  wiring {r.z_wiring:+6.2f}"
                      f" +/-{r.z_mc_se:.2f}  z_star >= {z_star_cons:+6.2f}"
                      f"   placement {v.placement_share:5.1%} of var"
                      f"{'  [floored]' if v.placement_variance_underestimated else '          '}"
                      f"   ({n_new} scores, {time.time() - t0:.0f}s)", flush=True)

                report["graphs"].append({
                    "graph": name,
                    "family": fam_name,
                    "z_naive": r.z_naive,
                    "z_wiring": r.z_wiring,
                    "delta_omega": r.delta_omega,
                    "z_mc_se": r.z_mc_se,
                    "z_draw_sd": r.z_draw_sd,
                    "share_placement": r.share_placement,
                    "p_naive": r.p_naive,
                    "p_wiring": r.p_wiring,
                    # The exact placement test for this graph.
                    "p_placement": r.p_placement,
                    "p_placement_at_floor": r.p_placement_at_floor,
                    "sigma_total": v.sigma_total,
                    "sigma_rewiring": v.sigma_rewiring,
                    "sigma_rewiring_upper": v.sigma_rewiring_upper,
                    "sigma_placement": v.sigma_placement,
                    "placement_share_of_variance": v.placement_share,
                    "inflation": finite(v.inflation),
                    "inflation_lower": finite(v.inflation_lower),
                    "hit_floor": v.placement_variance_underestimated,
                    "z_star": finite(z_star),
                    "z_star_conservative": finite(z_star_cons),
                    "topology_means": v.topology_means,
                    "topology_sds": v.topology_sds,
                })
                out_path.parent.mkdir(parents=True, exist_ok=True)
                out_path.write_text(json.dumps(report, indent=2))

            names = {name for name, _ in graphs}
            rows = [r for r in report["graphs"] if r["family"] == fam_name and r["graph"] in names]
            naive = np.array([r["z_naive"] for r in rows])
            wiring = np.array([r["z_wiring"] for r in rows])
            share = np.array([r["placement_share_of_variance"] for r in rows])
            # The conservative z_star is finite whenever the upper limit on sigma_rewiring is
            # positive; graphs where that limit is zero are counted and left out of the mean.
            # The point estimate is reported alongside only over the graphs where it resolved,
            # and the floored count is stated rather than absorbed.
            bounded = [r for r in rows if r["z_star_conservative"] is not None]
            cons = np.array([r["z_star_conservative"] for r in bounded])
            infl_lo = np.array([r["inflation_lower"] for r in bounded])
            unbounded = len(rows) - len(bounded)
            resolved = [r for r in rows if r["z_star"] is not None]
            floored = len(rows) - len(resolved)
            star = np.array([r["z_star"] for r in resolved])

            print(f"\n  {fam_name}")
            print(f"    mean naive        {naive.mean():+.2f}")
            print(f"    mean wiring       {wiring.mean():+.2f}   (numerator corrected)")
            if len(cons):
                print(f"    mean z_star >=    {cons.mean():+.2f}   (denominator corrected too, "
                      f"conservative)")
                print(f"    the full null SD shrank the wiring term by at least "
                      f"{infl_lo.mean():.2f}x")
            if unbounded:
                print(f"    {unbounded}/{len(rows)} graphs have a zero upper limit on "
                      f"sigma_rewiring, so no finite bound; left out of the mean above")
            print(f"    weight placement is {share.mean():.1%} of the null ensemble variance")
            if floored:
                print(f"    {floored}/{len(rows)} graphs cannot tell sigma_rewiring from zero "
                      f"even at K={args.variance_draws}, so their point estimate is unbounded; "
                      f"the conservative figure above is the one to quote")
            elif len(resolved):
                print(f"    point-estimate mean z_star {star.mean():+.2f}")
            print(flush=True)
            report[fam_name] = {
                "mean_z_naive": float(naive.mean()),
                "mean_z_wiring": float(wiring.mean()),
                "mean_z_star_conservative": float(cons.mean()) if len(cons) else None,
                "sd_z_star_conservative": float(cons.std(ddof=1)) if len(cons) > 1 else None,
                "mean_inflation_lower": float(infl_lo.mean()) if len(infl_lo) else None,
                "n_bound_undefined": unbounded,
                "mean_z_star_point": float(star.mean()) if len(resolved) else None,
                "n_resolved": len(resolved),
                "n_hit_floor": floored,
                "mean_placement_share_of_variance": float(share.mean()),
            }
            Path(args.out).write_text(json.dumps(report, indent=2))

    report["wall_seconds"] = round(time.time() - t_start, 1)
    Path(args.out).write_text(json.dumps(report, indent=2))
    print(f"wrote {args.out}   total {report['wall_seconds']:.0f}s")


if __name__ == "__main__":
    main()
