"""Vectorized leaky-integrator state collection across a batch of windows.

The time loop is sequential (x(t) depends on x(t-1)), but the B windows are independent, so
each step is one matrix product over the whole batch instead of B separate matrix-vector
products. The dynamics are identical to the per-window loop up to floating-point
associativity; the speedup depends on the batch and reservoir size. Used by
``ConnectomeReservoir.collect_states_batch``, which the NARMA-10 score does not call.
"""
import numpy as np


def leaky_collect_batch(drive: np.ndarray, W: np.ndarray, leak: np.ndarray) -> np.ndarray:
    """Run the leaky-integrator reservoir for a batch.

    Parameters
    drive : [B, T, N]  precomputed input contribution per step (Win @ u + bias).
    W : [N, N]  recurrent weights.   leak : [N]  per-neuron leak.

    Returns states [B, T, N] (state recorded after each update, matching forward()).
    """
    B, T, N = drive.shape
    WT = W.T
    x = np.zeros((B, N), dtype=drive.dtype)
    out = np.empty((B, T, N), dtype=drive.dtype)
    for t in range(T):
        cand = np.tanh(drive[:, t, :] + x @ WT)
        x = (1.0 - leak) * x + leak * cand
        out[:, t, :] = x
    return out
