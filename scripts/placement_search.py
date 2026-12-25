"""Case study B, design: does a search over weight placement or a search over wiring improve a
connectome reservoir more?

For each graph, two hill-climbing searches start from the observed connectome and spend the same
number of score evaluations. The placement search keeps the wiring and swaps the weights of two
edges per move, which is the move of the degree-preserving family's weight rule. The wiring
search applies one degree-preserving double-edge swap per move, the null's own rewiring move,
and each new edge takes the weight of the edge it replaced. Both keep the degree sequence and the
weight multiset. A move is kept when it raises the score. The best structure of each search, and
the observed connectome, are then scored again on reservoir seeds and input draws the search
never saw, so a gain that only fits the search's own seeds does not count.

The variance split gives a prediction. Where placement accounts for most of the null
variance, scores spread more across placements of the same wiring than across wirings, so the
placement search should gain more for the same budget.

Usage
-----
    python scripts/placement_search.py --supplement . --task narma \\
        --graph-dir data/connectomes/scale83 --budget 300 --search-seeds 0 1 \\
        --workers 6 --out results/placement_search_scale83_narma.json

The output is rewritten after every finished search, and a rerun with the same ``--out`` skips
the searches already in it.
"""
from __future__ import annotations

# Pin BLAS threads before numpy is imported, in this process and in every spawned worker.
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import json
import platform
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

from connectome_variance import TASKS, load_adults  # noqa: E402

LEVERS = ("placement", "wiring")

#: Held-out reservoir seeds and input draws start here. The search scores with the task's own
#: grid (reservoir seeds 0 to 4, input draws 0 to 2), so these never overlap it.
HELD_OUT_OFFSET = 100

_TASK = None
_SCORE = None


# Moves. Each acts in place on a symmetric adjacency ``B`` and on the edge arrays ``eu, ev, ew``
# that list its upper-triangle edges, and returns an undo closure, or None when the drawn move
# is not valid (it is then redrawn without spending a score).

def edge_arrays(A):
    iu, ju = np.triu_indices(A.shape[0], 1)
    keep = A[iu, ju] != 0
    return iu[keep].copy(), ju[keep].copy(), A[iu, ju][keep].copy()


def placement_move(B, eu, ev, ew, rng):
    """Swap the weights of two edges; the wiring does not change."""
    i, j = rng.choice(len(ew), size=2, replace=False)
    if ew[i] == ew[j]:
        return None
    a, b, c, d = eu[i], ev[i], eu[j], ev[j]
    wi, wj = ew[i], ew[j]
    B[a, b] = B[b, a] = wj
    B[c, d] = B[d, c] = wi
    ew[i], ew[j] = wj, wi

    def undo():
        B[a, b] = B[b, a] = wi
        B[c, d] = B[d, c] = wj
        ew[i], ew[j] = wi, wj

    return undo


def wiring_move(B, eu, ev, ew, rng):
    """Degree-preserving double-edge swap: (a, b), (c, d) become (a, d), (c, b).

    Each new edge carries the weight of the edge it replaced, so the weight multiset is kept.
    """
    i, j = rng.choice(len(ew), size=2, replace=False)
    a, b = eu[i], ev[i]
    c, d = eu[j], ev[j]
    if rng.random() < 0.5:
        c, d = d, c
    if len({a, b, c, d}) < 4 or B[a, d] != 0 or B[c, b] != 0:
        return None
    wi, wj = ew[i], ew[j]
    old = (eu[i], ev[i], eu[j], ev[j])
    B[a, b] = B[b, a] = 0.0
    B[c, d] = B[d, c] = 0.0
    B[a, d] = B[d, a] = wi
    B[c, b] = B[b, c] = wj
    eu[i], ev[i] = a, d
    eu[j], ev[j] = c, b

    def undo():
        B[a, d] = B[d, a] = 0.0
        B[c, b] = B[b, c] = 0.0
        B[a, b] = B[b, a] = wi
        B[c, d] = B[d, c] = wj
        eu[i], ev[i], eu[j], ev[j] = old

    return undo


MOVES = {"placement": placement_move, "wiring": wiring_move}


def hill_climb(A, score, lever, budget, seed, checkpoint=25, max_redraws=10_000):
    """Greedy search from ``A``: ``budget`` scored proposals, a proposal kept if it scores higher.

    Returns the best adjacency, its score, the observed score, the number of kept moves and the
    best score after every ``checkpoint`` proposals.
    """
    rng = np.random.default_rng(seed)
    B = np.array(A, dtype=float, copy=True)
    eu, ev, ew = edge_arrays(B)
    move = MOVES[lever]
    s_obs = current = float(score(B))
    kept, trace = 0, [current]
    for k in range(1, budget + 1):
        for _ in range(max_redraws):
            undo = move(B, eu, ev, ew, rng)
            if undo is not None:
                break
        else:
            raise RuntimeError(f"no valid {lever} move in {max_redraws} draws")
        s = float(score(B))
        if s > current:
            current, kept = s, kept + 1
        else:
            undo()
        if k % checkpoint == 0:
            trace.append(current)
    return B, current, s_obs, kept, trace


def changed_fraction(A, B, lever):
    """Share of edges that differ from ``A``: in weight for placement, in position for wiring."""
    on_a, on_b = A != 0, B != 0
    n_edges = int(np.triu(on_a, 1).sum())
    if lever == "wiring":
        moved = int(np.triu(on_a & ~on_b, 1).sum())
    else:
        moved = int(np.triu(on_a & (A != B), 1).sum())
    return moved / n_edges


# Scores, in the worker processes.

def _init_worker(supplement: str, task: str) -> None:
    global _TASK, _SCORE
    sys.path.insert(0, supplement)
    import reservoirs.tasks

    _TASK = task
    _SCORE = getattr(reservoirs.tasks, TASKS[task])


def held_out_score(A, offset=HELD_OUT_OFFSET, n_seeds=5, n_input_draws=3, n_samples=2000):
    """The task's score on reservoir seeds and input draws shifted by ``offset``.

    With ``offset=0`` this is the task's own score; ``main`` checks that equality before any
    search runs, so the held-out number is the same quantity on unseen seeds.
    """
    import reservoirs.tasks as t

    w = t.DEFAULT_WASHOUT
    vals = []
    for s in range(offset, offset + n_seeds):
        res = t._build_connectome(A, seed=s)
        for d in range(offset, offset + n_input_draws):
            if _TASK == "narma":
                u, y = t.narma10(n_samples, seed=t._input_seed(d))
                states = t._collect_states(res, u, w)
                vals.append(-t.narma_nrmse(states, y[w:], u=u[w:], readout_design="full"))
            else:
                u = t.memory_capacity_inputs(n_samples, seed=t._input_seed(d))
                states = t._collect_states(res, u, w)
                vals.append(t.memory_capacity(states, u[w:], seed=0,
                                              readout_design="bias")["mc_total"])
    return float(np.mean(vals))


def _self_check(A):
    return float(_SCORE(A)), held_out_score(A, offset=0)


def _run(job):
    name, A, lever, seed, budget = job
    t0 = time.time()
    B, s_best, s_obs, kept, trace = hill_climb(A, _SCORE, lever, budget, seed)
    h_obs = held_out_score(A)
    h_best = held_out_score(B)
    return {
        "graph": name,
        "lever": lever,
        "search_seed": seed,
        "budget": budget,
        "score_observed": s_obs,
        "score_best": s_best,
        "gain": s_best - s_obs,
        "held_out_observed": h_obs,
        "held_out_best": h_best,
        "held_out_gain": h_best - h_obs,
        "kept_moves": kept,
        "changed_fraction": changed_fraction(A, B, lever),
        "trace": trace,
        "seconds": round(time.time() - t0, 1),
    }


def summarize(rows):
    """Per lever: mean gain on the search seeds and on held-out seeds; paired, per graph."""
    out = {}
    for lever in LEVERS:
        r = [x for x in rows if x["lever"] == lever]
        if r:
            out[lever] = {
                "n": len(r),
                "mean_gain": float(np.mean([x["gain"] for x in r])),
                "mean_held_out_gain": float(np.mean([x["held_out_gain"] for x in r])),
                "mean_changed_fraction": float(np.mean([x["changed_fraction"] for x in r])),
            }
    pairs = {}
    for x in rows:
        pairs.setdefault((x["graph"], x["search_seed"]), {})[x["lever"]] = x["held_out_gain"]
    diffs = [p["placement"] - p["wiring"] for p in pairs.values() if len(p) == 2]
    if diffs:
        out["paired"] = {
            "n": len(diffs),
            "mean_placement_minus_wiring_held_out": float(np.mean(diffs)),
            "n_placement_larger": int(sum(d > 0 for d in diffs)),
        }
    return out


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--supplement", required=True,
                    help="directory containing the reservoir scorer package reservoirs.tasks")
    ap.add_argument("--task", choices=sorted(TASKS), default="narma")
    ap.add_argument("--graph-dir", default=str(REPO / "data" / "connectomes" / "scale83"))
    ap.add_argument("--max-graphs", type=int, default=0,
                    help="use only the first N graphs in name order (0 means all)")
    ap.add_argument("--budget", type=int, default=300, help="scored proposals per search")
    ap.add_argument("--search-seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--levers", nargs="+", choices=LEVERS, default=list(LEVERS))
    ap.add_argument("--workers", type=int, default=6,
                    help="process pool size (a positive integer; there is no -1 for all cores)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    sup = Path(args.supplement).expanduser().resolve()
    if not (sup / "reservoirs" / "tasks.py").exists():
        raise SystemExit(f"no reservoirs/tasks.py under {sup}")

    graphs = load_adults(Path(args.graph_dir), args.max_graphs)
    out_path = Path(args.out)
    from nullsplit.provenance import portable

    report = {"provenance": {}, "rows": []}
    if out_path.exists():
        report = json.loads(out_path.read_text())
    done = {(r["graph"], r["lever"], r["search_seed"]) for r in report["rows"]}
    report["provenance"] = {
        "argv": portable(sys.argv, REPO),
        "args": portable(vars(args), REPO),
        "held_out_offset": HELD_OUT_OFFSET,
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "numpy": np.__version__,
        "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }

    jobs = [(name, A, lever, seed, args.budget)
            for seed in args.search_seeds for name, A in graphs for lever in args.levers
            if (name, lever, seed) not in done]
    print(f"{len(graphs)} graphs, task {args.task}, budget {args.budget}, "
          f"{len(jobs)} searches to run ({len(done)} already done), workers {args.workers}",
          flush=True)

    t_start = time.time()
    with ProcessPoolExecutor(args.workers, initializer=_init_worker,
                             initargs=(str(sup), args.task)) as pool:
        own, held = pool.submit(_self_check, graphs[0][1]).result()
        if own != held:
            raise SystemExit(f"held-out scorer does not reproduce the task score at offset 0 "
                             f"({held!r} vs {own!r}); fix it before trusting held-out gains")
        futures = [pool.submit(_run, job) for job in jobs]
        for f in as_completed(futures):
            row = f.result()
            report["rows"].append(row)
            report["summary"] = summarize(report["rows"])
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(json.dumps(report, indent=2))
            print(f"  {row['graph']:34s} {row['lever']:9s} seed {row['search_seed']}"
                  f"  gain {row['gain']:+.4f}  held-out {row['held_out_gain']:+.4f}"
                  f"  kept {row['kept_moves']:4d}  changed {row['changed_fraction']:.1%}"
                  f"  ({row['seconds']:.0f}s)", flush=True)

    report["summary"] = summarize(report["rows"])
    report["wall_seconds"] = round(time.time() - t_start, 1)
    out_path.write_text(json.dumps(report, indent=2))
    print(json.dumps(report["summary"], indent=2))
    print(f"wrote {out_path}   total {report['wall_seconds']:.0f}s")


if __name__ == "__main__":
    main()
