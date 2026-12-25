"""Null families for weighted, undirected graphs.

The three families in common use are here (degree-preserving with shuffled weights, annealed
onto the strength sequence, and the static-sort rank match), plus the Rubinov-Sporns
procedure as its authors describe it. The static sort is a one-pass shortcut that also goes
by their name, and the two behave differently. On the adult connectomes in
``data/connectomes`` the static sort pins the weight-strength coupling near 1, where the data
sit near 0.44, and recovers the strength sequence less well than the annealed null (see
``tests/test_connectome_regression.py``).
"""
from __future__ import annotations

import numpy as np
import networkx as nx

from .core import NullFamily

__all__ = [
    "rewire_degree_preserving",
    "rewire_annealed",
    "rewire_rank_matched_static",
    "rewire_rank_matched_rs",
    "apply_weight_rule",
    "apply_rank_matched_rs",
    "strength_correlation",
    "weight_strength_coupling",
    "validate_graph_pairing",
    "DEGREE_PRESERVING",
    "ANNEALED",
    "RANK_MATCHED_STATIC",
    "RANK_MATCHED_RS",
    "FAMILIES",
]


# Internals. Their arithmetic and their use of the random generator are fixed, so that stored
# results reproduce exactly.

def _check_symmetric_adjacency(A):
    A = np.asarray(A, dtype=float)
    if A.ndim != 2 or A.shape[0] != A.shape[1]:
        raise ValueError(f"adjacency must be square 2-D; got shape {A.shape}.")
    if not np.allclose(A, A.T, rtol=1e-9, atol=1e-12):
        raise ValueError("adjacency must be symmetric; symmetrise with 0.5*(A + A.T) first.")
    if np.any(np.diag(A) != 0.0):
        raise ValueError("adjacency must have a zero diagonal; self-loops are not supported.")
    return A


def _rewired_binary_edges(A, seed, n_swaps_per_edge):
    G = nx.from_numpy_array((A != 0).astype(int))
    G.remove_edges_from(nx.selfloop_edges(G))
    m = G.number_of_edges()
    if m > 1:
        nx.double_edge_swap(
            G, nswap=n_swaps_per_edge * m, max_tries=n_swaps_per_edge * m * 20, seed=seed
        )
    return list(G.edges())


def _upper_weights(A):
    w = A[np.triu_indices(A.shape[0], 1)]
    return w[w != 0]


def _edge_list(A):
    N = A.shape[0]
    iu, ju = np.triu_indices(N, 1)
    mask = A[iu, ju] != 0
    edges = list(zip(iu[mask].tolist(), ju[mask].tolist()))
    return edges, A[iu, ju][mask]


def _build_from(N, edges, weights):
    if len(edges) != len(weights):
        raise ValueError(
            f"edge count ({len(edges)}) != weight count ({len(weights)}); "
            "input must be a symmetric adjacency with zero diagonal."
        )
    B = np.zeros((N, N), dtype=float)
    for (u, v), w in zip(edges, weights):
        B[u, v] = w
        B[v, u] = w
    return B


def _anneal_weights(edges, weights, target_strength, N, seed,
                    n_iter=None, temp_frac=0.02, cooling=0.998):
    """Simulated-annealing assignment of `weights` to `edges` targeting `target_strength`.

    A move swaps two edges' weights, touching at most four nodes, so the energy delta is
    O(1). Plain Python scalars in the hot loop are 5 to 10x faster than numpy scalars here.
    """
    rng = np.random.default_rng(seed)
    m = len(edges)
    if m < 2:
        return np.asarray(weights, dtype=float)

    w = np.asarray(weights, dtype=float).copy()
    rng.shuffle(w)

    eu = [int(e[0]) for e in edges]
    ev = [int(e[1]) for e in edges]
    wl = [float(x) for x in w]
    tgt = [float(x) for x in target_strength]

    s = [0.0] * N
    for i in range(m):
        s[eu[i]] += wl[i]
        s[ev[i]] += wl[i]

    d = [s[i] - tgt[i] for i in range(N)]
    energy = sum(x * x for x in d)

    if n_iter is None:
        n_iter = max(20000, 200 * m)

    temp = max(energy * temp_frac, 1e-12)
    i_choices = rng.integers(0, m, size=n_iter)
    j_choices = rng.integers(0, m, size=n_iter)
    accept_draws = rng.random(n_iter)

    for k in range(n_iter):
        i = int(i_choices[k])
        j = int(j_choices[k])
        if i == j:
            continue
        wi, wj = wl[i], wl[j]
        if wi == wj:
            continue
        delta = wj - wi

        a, b = eu[i], ev[i]
        c, e = eu[j], ev[j]

        touched = {}
        for node, change in ((a, delta), (b, delta), (c, -delta), (e, -delta)):
            touched[node] = touched.get(node, 0.0) + change

        old = new = 0.0
        for node, change in touched.items():
            dn = d[node]
            old += dn * dn
            nd = dn + change
            new += nd * nd
        de = new - old

        if de <= 0.0 or accept_draws[k] < np.exp(-de / temp):
            wl[i], wl[j] = wj, wi
            for node, change in touched.items():
                d[node] += change
            energy += de

        temp *= cooling
        if temp < 1e-14:
            temp = 1e-14

    return np.asarray(wl, dtype=float)


def _rank_matched_static(edges, weights, strengths, seed):
    """One-pass sort against the product of the ORIGINAL endpoint strengths.

    Deterministic up to tie-breaking, and forces the weight to strength-product coupling to
    1 by construction. This is the common shortcut, not the procedure Rubinov and Sporns
    describe.
    """
    scores = np.array([strengths[u] * strengths[v] for (u, v) in edges])
    rng = np.random.default_rng(seed)
    scale = scores.max() if len(scores) else 1.0
    jitter = rng.uniform(0.0, 1e-9, size=len(scores)) * scale
    order = np.argsort(-(scores + jitter))
    sorted_w = np.sort(np.asarray(weights, dtype=float))[::-1]
    out = np.empty_like(sorted_w)
    out[order] = sorted_w
    return out


def _rank_matched_rs(edges, weights, target_strengths, seed):
    """The procedure Rubinov and Sporns describe: residual strengths, iterative, stochastic.

    The expected weight of an edge is proportional to the product of its endpoints'
    *residual* strengths, what each node has left to allocate after the weights already
    placed are subtracted, recomputed after every placement, with weights consumed in
    pseudorandom rank order. Follows the Brain Connectivity Toolbox's weight stage.
    """
    edges = list(edges)
    m = len(edges)
    w_sorted = np.sort(np.asarray(weights, dtype=float))
    if len(w_sorted) != m:
        raise ValueError(f"edge count ({m}) != weight count ({len(w_sorted)})")

    rng = np.random.default_rng(seed)
    S = np.asarray(target_strengths, dtype=float).copy()
    ui = np.array([e[0] for e in edges], dtype=int)
    vi = np.array([e[1] for e in edges], dtype=int)

    out = np.zeros(m, dtype=float)
    remaining = np.arange(m)
    avail = w_sorted.copy()

    while remaining.size:
        k = remaining.size
        e = np.clip(S[ui[remaining]], 0.0, None) * np.clip(S[vi[remaining]], 0.0, None)
        order = np.argsort(e, kind="stable")
        r = int(rng.integers(k))
        pick = order[r]
        idx = remaining[pick]
        w = avail[r]
        out[idx] = w
        S[ui[idx]] -= w
        S[vi[idx]] -= w
        remaining = np.delete(remaining, pick)
        avail = np.delete(avail, r)

    return out


# Reweighting: place a reference graph's weights onto some connectivity under one rule.
#
# Everything below is derived from these four. A rewiring is "reweight onto a rewired edge
# list" and a weight rule is "reweight onto the original edge list". Because both come from
# one function they apply the same rule, which is the pairing the decomposition assumes.

def _edges_of(topology):
    """Edge list of a topology, which may already be an edge list.

    A rewiring hands back networkx's edge ordering, and the shuffle rule consumes that
    ordering, so passing the list through rather than re-deriving it from a matrix keeps the
    assignment of weights to edges, and hence stored results, bit-identical.
    """
    if isinstance(topology, list):
        return topology
    return _edge_list(np.asarray(topology, dtype=float))[0]


def _reweight_shuffle(topology, reference, seed):
    rng = np.random.default_rng(seed)
    w = _upper_weights(reference).copy()
    rng.shuffle(w)
    return _build_from(reference.shape[0], _edges_of(topology), w)


def _reweight_anneal(topology, reference, seed, n_iter=None):
    edges = _edges_of(topology)
    N = reference.shape[0]
    w = _anneal_weights(edges, _upper_weights(reference), reference.sum(axis=1), N, seed,
                        n_iter=n_iter)
    return _build_from(N, edges, w)


def _reweight_rank_static(topology, reference, seed):
    edges = _edges_of(topology)
    w = _rank_matched_static(edges, _upper_weights(reference), reference.sum(axis=1), seed)
    return _build_from(reference.shape[0], edges, w)


def _reweight_rank_rs(topology, reference, seed):
    edges = _edges_of(topology)
    w = _rank_matched_rs(edges, _upper_weights(reference), reference.sum(axis=1), seed)
    return _build_from(reference.shape[0], edges, w)


_REWEIGHT = {
    "shuffle": _reweight_shuffle,
    "anneal": _reweight_anneal,
    "rank": _reweight_rank_static,
    "rank_rs": _reweight_rank_rs,
}


# Rewirings: a rewired topology carrying the family's weight rule.

def rewire_degree_preserving(A, seed: int = 0, n_swaps_per_edge: int = 10) -> np.ndarray:
    """Maslov-Sneppen swap on the binary topology, weight multiset reshuffled onto it."""
    A = _check_symmetric_adjacency(A)
    return _reweight_shuffle(_rewired_binary_edges(A, seed, n_swaps_per_edge), A, seed)


def rewire_annealed(A, seed: int = 0, n_swaps_per_edge: int = 10, n_iter=None) -> np.ndarray:
    """Same rewiring, then simulated annealing onto the original strength sequence."""
    A = _check_symmetric_adjacency(A)
    return _reweight_anneal(_rewired_binary_edges(A, seed, n_swaps_per_edge), A, seed,
                            n_iter=n_iter)


def rewire_rank_matched_static(A, seed: int = 0, n_swaps_per_edge: int = 10) -> np.ndarray:
    """Same rewiring, then the static-sort rank match. Biased; included for comparison."""
    A = _check_symmetric_adjacency(A)
    return _reweight_rank_static(_rewired_binary_edges(A, seed, n_swaps_per_edge), A, seed)


def rewire_rank_matched_rs(A, seed: int = 0, n_swaps_per_edge: int = 10) -> np.ndarray:
    """Same rewiring, then the Rubinov-Sporns residual-strength assignment."""
    A = _check_symmetric_adjacency(A)
    return _reweight_rank_rs(_rewired_binary_edges(A, seed, n_swaps_per_edge), A, seed)


# Weight rules: the same logic on the ORIGINAL topology.

def apply_weight_rule(A, rule: str = "shuffle", seed: int = 0) -> np.ndarray:
    """Re-place `A`'s weight multiset on `A`'s own wiring under `rule`.

    Rules: ``keep`` (identity), ``shuffle`` (matches the degree-preserving family),
    ``rank`` (matches the static-sort family), ``anneal`` (matches the annealed family),
    ``rank_rs`` (matches the Rubinov-Sporns family).

    ``anneal`` tends toward identity on `A`'s own wiring, because `A`'s own weights already
    reproduce `A`'s strengths exactly, so the identity is always available to the annealer.
    How close it gets depends on the graph. Starting from a random shuffle, it reaches
    strength r = 1.0000 on the 83-node connectomes and about 0.98 on a 30-node, 103-edge graph,
    which has far fewer edges to swap. The annealed family's placement term is therefore small
    on the effect scale, while its z can still change because the denominator differs.
    """
    A = _check_symmetric_adjacency(A)
    if rule == "keep":
        return A.copy()
    if rule not in _REWEIGHT:
        raise ValueError(
            f"unknown weight rule {rule!r}; expected one of "
            "{'keep', 'shuffle', 'rank', 'anneal', 'rank_rs'}"
        )
    return _REWEIGHT[rule](A, A, seed)


def apply_rank_matched_rs(A, seed: int = 0) -> np.ndarray:
    """The Rubinov-Sporns rule on `A`'s own wiring: the matched side of the decomposition."""
    return apply_weight_rule(A, "rank_rs", seed=seed)


# Diagnostics. Cheap checks of whether a null preserves what it claims to preserve.

def strength_correlation(A, B) -> float:
    """Pearson correlation between the node-strength sequences of `A` and `B`."""
    a = np.asarray(A, dtype=float).sum(axis=1)
    b = np.asarray(B, dtype=float).sum(axis=1)
    if a.std() == 0.0 or b.std() == 0.0:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def weight_strength_coupling(A) -> float:
    """Spearman correlation between edge weight and endpoint-strength product.

    The static-sort rank match pins this to 1 by construction. Real connectomes sit near
    0.44. Comparing a graph with its nulls on this number shows whether a null introduces a
    coupling the data do not have. It also predicts delta_omega without scoring any structure.
    """
    A = _check_symmetric_adjacency(A)
    strengths = A.sum(axis=1)
    N = A.shape[0]
    iu, ju = np.triu_indices(N, 1)
    mask = A[iu, ju] != 0
    if mask.sum() < 2:
        return 0.0
    w = A[iu, ju][mask]
    prod = strengths[iu[mask]] * strengths[ju[mask]]
    rw = np.argsort(np.argsort(w)).astype(float)
    rp = np.argsort(np.argsort(prod)).astype(float)
    if rw.std() == 0.0 or rp.std() == 0.0:
        return 0.0
    return float(np.corrcoef(rw, rp)[0, 1])


def validate_graph_pairing(A, rewired, matched) -> None:
    """Check that the matched side carries the null's weight rule on the original wiring.

    The identity of the decomposition holds by construction; what can fail is the pairing of
    the rewiring with the weight rule. Raises ValueError unless the weight rule keeps the
    binary topology and the weight multiset, and the rewiring keeps the weight multiset and the
    degree sequence while changing the topology.
    """
    A = np.asarray(A, dtype=float)
    rewired = np.asarray(rewired, dtype=float)
    matched = np.asarray(matched, dtype=float)

    if not np.array_equal(A != 0, matched != 0):
        raise ValueError(
            "matched side changed the wiring. The weight rule must leave the binary "
            "topology untouched, otherwise it is a second rewiring and the split is void."
        )

    wa = np.sort(_upper_weights(A))
    wm = np.sort(_upper_weights(matched))
    if wa.shape != wm.shape or not np.allclose(wa, wm, rtol=1e-9, atol=1e-12):
        raise ValueError("matched side changed the weight multiset; it must only re-place it.")

    wr = np.sort(_upper_weights(rewired))
    if wa.shape != wr.shape or not np.allclose(wa, wr, rtol=1e-9, atol=1e-12):
        raise ValueError("rewiring changed the weight multiset; it must only re-place it.")

    da = np.sort((A != 0).sum(axis=1))
    dr = np.sort((rewired != 0).sum(axis=1))
    if not np.array_equal(da, dr):
        raise ValueError("rewiring changed the degree sequence; this family claims to preserve it.")

    if np.array_equal(A != 0, rewired != 0):
        raise ValueError(
            "rewiring returned the original topology, so the null ensemble is degenerate. "
            "Check n_swaps_per_edge and that the graph has enough edges to swap."
        )


def _graph_family(name, rule, rewiring, deterministic=False):
    """Build a family whose three operations all come from one reweighting rule."""
    return NullFamily(
        name=name,
        rewiring=rewiring,
        weight_rule=lambda A, seed, _r=rule: _REWEIGHT[_r](
            _check_symmetric_adjacency(A), _check_symmetric_adjacency(A), seed),
        deterministic=deterministic,
        validate=validate_graph_pairing,
        reweight=lambda topology, reference, seed, _r=rule: _REWEIGHT[_r](
            topology, _check_symmetric_adjacency(reference), seed),
    )


DEGREE_PRESERVING = _graph_family(
    "degree_preserving", "shuffle", rewire_degree_preserving)

ANNEALED = _graph_family(
    "annealed", "anneal", rewire_annealed)

# Deterministic up to tie-break jitter, so K > 1 is collapsed to 1 automatically.
RANK_MATCHED_STATIC = _graph_family(
    "rank_matched_static", "rank", rewire_rank_matched_static, deterministic=True)

RANK_MATCHED_RS = _graph_family(
    "rank_matched_rs", "rank_rs", rewire_rank_matched_rs)

FAMILIES = {
    f.name: f
    for f in (DEGREE_PRESERVING, ANNEALED, RANK_MATCHED_STATIC, RANK_MATCHED_RS)
}
