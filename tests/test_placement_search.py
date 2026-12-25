"""The two search moves of ``scripts/placement_search.py``: what each keeps and what it changes.

A placement move must keep the wiring; a wiring move must change it. Both must keep the degree
sequence, the weight multiset and symmetry, and undoing a rejected move must restore the
structure exactly, or the search would drift away from the space it claims to search.
"""
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "scripts"))

from placement_search import (  # noqa: E402
    MOVES,
    changed_fraction,
    edge_arrays,
    hill_climb,
)


def _graph(n=30, p=0.25, seed=3):
    rng = np.random.default_rng(seed)
    U = np.triu(rng.random((n, n)) < p, 1)
    W = np.triu(rng.lognormal(size=(n, n)), 1) * U
    return W + W.T


def _weights(A):
    return np.sort(A[np.triu_indices(A.shape[0], 1)][A[np.triu_indices(A.shape[0], 1)] != 0])


@pytest.mark.parametrize("lever", ["placement", "wiring"])
def test_moves_keep_degrees_weights_and_symmetry(lever):
    A = _graph()
    B = A.copy()
    eu, ev, ew = edge_arrays(B)
    rng = np.random.default_rng(0)
    applied = 0
    while applied < 200:
        if MOVES[lever](B, eu, ev, ew, rng) is not None:
            applied += 1
    assert np.array_equal(B, B.T)
    assert np.all(np.diag(B) == 0)
    assert np.array_equal(np.sort((A != 0).sum(1)), np.sort((B != 0).sum(1)))
    assert np.array_equal((A != 0).sum(1), (B != 0).sum(1))
    assert np.allclose(_weights(A), _weights(B))
    # the edge arrays still describe the matrix
    assert np.allclose(B[eu, ev], ew)
    assert len(ew) == int(np.triu(B != 0, 1).sum())
    if lever == "placement":
        assert np.array_equal(A != 0, B != 0)
        assert changed_fraction(A, B, lever) > 0
    else:
        assert not np.array_equal(A != 0, B != 0)
        assert changed_fraction(A, B, lever) > 0


@pytest.mark.parametrize("lever", ["placement", "wiring"])
def test_undo_restores_exactly(lever):
    A = _graph()
    B = A.copy()
    eu, ev, ew = edge_arrays(B)
    eu0, ev0, ew0 = eu.copy(), ev.copy(), ew.copy()
    rng = np.random.default_rng(1)
    for _ in range(100):
        undo = MOVES[lever](B, eu, ev, ew, rng)
        if undo is not None:
            undo()
    assert np.array_equal(A, B)
    assert np.array_equal(eu, eu0) and np.array_equal(ev, ev0) and np.array_equal(ew, ew0)


@pytest.mark.parametrize("lever", ["placement", "wiring"])
def test_hill_climb_never_loses_and_is_reproducible(lever):
    A = _graph()
    target = np.random.default_rng(9).random(A.shape)
    target = target + target.T

    def score(M):
        return float((M * target).sum())

    B1, best1, obs, kept, trace = hill_climb(A, score, lever, budget=150, seed=4, checkpoint=10)
    B2, best2, *_ = hill_climb(A, score, lever, budget=150, seed=4, checkpoint=10)
    assert best1 == best2 and np.array_equal(B1, B2)
    assert best1 >= obs and kept > 0
    assert trace == sorted(trace) and len(trace) == 16
    assert best1 == pytest.approx(score(B1))
