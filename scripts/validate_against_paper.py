"""Case study B, numerator: the decomposition of the reported statistic on the five connectomes.

For each null family, runs ``decompose`` with the NARMA-10 reservoir score on each of the five
83-node adult connectomes in ``data/connectomes/scale83`` and reports, per graph and as cohort
means, the reported statistic, the wiring term with its Monte Carlo error, the placement term
and the exact placement test. The paper uses n = 200 null draws and K = 50 matched draws
(``--full``); the defaults are smaller so that a check finishes in a few minutes.

The score is ``reservoirs.tasks.score_narma_adjacency``, the negative NRMSE of an echo-state
reservoir built on the weighted graph; the ``reservoirs`` package is at the root of this
repository, so ``--supplement .`` finds it. The per-graph results behind the reported numbers are
stored in ``results/validate_full_degree.json``.

Usage
-----
    python scripts/validate_against_paper.py --supplement . --full \\
        --families degree_preserving annealed --out results/validate_full_degree.json
"""
from __future__ import annotations

# Pin BLAS threads before numpy is imported. Without this, process-pool workers oversubscribe
# the cores and a single reservoir score becomes about a hundred times slower.
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import networkx as nx

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from nullsplit import decompose  # noqa: E402
from nullsplit.graphs import DEGREE_PRESERVING, ANNEALED, RANK_MATCHED_STATIC  # noqa: E402

FAMILIES = {
    "degree_preserving": DEGREE_PRESERVING,
    "annealed": ANNEALED,
    "rank_matched_static": RANK_MATCHED_STATIC,
}


def load_adults(root: Path):
    paths = sorted((root / "data" / "connectomes" / "scale83").glob("*.graphml"))
    if not paths:
        raise SystemExit(f"no connectome graphs under {root}; "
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
                f"{p.name} looks unweighted. networkx returns all-ones when the edge "
                "attribute is missing, and a constant weight multiset makes every "
                "re-placement the identity, so every number below would be meaningless."
            )
        out.append((p.stem, A))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--supplement", required=True,
                    help="directory containing the reservoir scorer package reservoirs.tasks")
    ap.add_argument("--n-nulls", type=int, default=50)
    ap.add_argument("--n-draws", type=int, default=15)
    ap.add_argument("--families", nargs="+", default=["degree_preserving"],
                    choices=sorted(FAMILIES))
    ap.add_argument("--full", action="store_true",
                    help="use the paper's n=200, K=50 instead of the fast defaults")
    ap.add_argument("--out", default=str(REPO / "results" / "validate_against_paper.json"))
    args = ap.parse_args()

    if args.full:
        args.n_nulls, args.n_draws = 200, 50

    sup = Path(args.supplement).expanduser().resolve()
    if not (sup / "reservoirs" / "tasks.py").exists():
        raise SystemExit(f"no reservoirs/tasks.py under {sup}")
    sys.path.insert(0, str(sup))
    from reservoirs.tasks import score_narma_adjacency

    # Returns goodness (= -NRMSE), so it is already oriented higher-is-better.
    def score(A):
        return score_narma_adjacency(A)

    graphs = load_adults(REPO)
    print(f"{len(graphs)} adult graphs, N={graphs[0][1].shape[0]}, "
          f"n_nulls={args.n_nulls}, n_draws={args.n_draws}\n")

    from nullsplit.provenance import portable
    report = {"config": portable(vars(args), Path(__file__).resolve().parent.parent),
              "families": {}}

    for fam_name in args.families:
        family = FAMILIES[fam_name]
        rows = []
        t0 = time.time()
        for name, A in graphs:
            r = decompose(A, score, family,
                          n_nulls=args.n_nulls, n_draws=args.n_draws,
                          higher_is_better=True, n_perm=20_000)
            rows.append(r)
            share = "n/a" if r.share_placement is None else f"{r.share_placement:6.1%}"
            ptxt = (f"<{r.p_placement_floor:.3f}" if r.p_placement_at_floor
                    else f"{r.p_placement:.3f}")
            # Flushed so that progress is visible when the output is redirected to a log.
            print(f"  {name:34s} naive {r.z_naive:+6.2f}  wiring {r.z_wiring:+6.2f} "
                  f"+/-{r.z_mc_se:.2f}  delta {r.delta_omega:+6.2f}  share {share}"
                  f"  p_plc {ptxt:>6s}", flush=True)

        naive = np.array([r.z_naive for r in rows])
        wiring = np.array([r.z_wiring for r in rows])
        delta = np.array([r.delta_omega for r in rows])
        share = float(delta.mean() / naive.mean()) if abs(naive.mean()) > 0.5 else float("nan")

        print(f"\n  {fam_name}   ({time.time() - t0:.0f}s)")
        print(f"    mean naive   {naive.mean():+.2f}")
        print(f"    mean wiring  {wiring.mean():+.2f}")
        print(f"    share        {share:.1%}")
        print(f"    mean MC error on the wiring term  {np.mean([r.z_mc_se for r in rows]):.3f}")
        print("    SD of the wiring term from a single matched draw "
              f"+/-{np.mean([r.z_draw_sd for r in rows]):.2f}")
        # delta_omega compares one fixed structure with a mean, so a large value can arise from
        # the variability of that one structure; the exact placement test decides per graph.
        n_sig = sum(r.p_placement < 0.05 for r in rows)
        print(f"    graphs with a significant placement term: {n_sig}/{len(rows)}\n")

        report["families"][fam_name] = {
            "per_graph": [
                {"graph": n, "z_naive": r.z_naive, "z_wiring": r.z_wiring,
                 "delta_omega": r.delta_omega, "z_mc_se": r.z_mc_se,
                 "z_draw_sd": r.z_draw_sd, "p_naive": r.p_naive, "p_wiring": r.p_wiring,
                 "p_placement": r.p_placement,
                 "p_placement_at_floor": r.p_placement_at_floor}
                for (n, _), r in zip(graphs, rows)
            ],
            "mean_z_naive": float(naive.mean()),
            "mean_z_wiring": float(wiring.mean()),
            "sd_z_naive": float(naive.std(ddof=1)),
            "sd_z_wiring": float(wiring.std(ddof=1)),
            "share_placement": share,
            "n_graphs_placement_significant": int(sum(r.p_placement < 0.05 for r in rows)),
        }

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
