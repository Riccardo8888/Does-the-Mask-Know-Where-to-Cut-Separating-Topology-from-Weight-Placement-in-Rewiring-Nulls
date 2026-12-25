"""reservoirs.tasks: the NARMA-10 and memory-capacity scores of a connectome reservoir, used in
case study B. Memory capacity drives the reservoir with i.i.d. noise and sums, over delays, how
well a linear readout reconstructs past inputs (``score_mc_adjacency``). The NARMA-10 score is
described below.

NARMA-10 is a 10th-order non-linear auto-regressive moving-average system whose next output
depends on the last 10 outputs and inputs, so predicting it one step ahead needs short-term
memory and non-linearity. A reservoir is built on the weighted adjacency, driven with the
NARMA-10 input, and a ridge readout predicts the target from the reservoir states; the score is
the normalized RMSE of that prediction on held-out time steps (about 1.0 means no better than
predicting the mean; lower is better).

The reservoir runs in a near-linear, memory-preserving regime (spectral radius 0.95, leak rates
in [0.85, 1.0], small input scale), contractive enough for the echo-state property and slow
enough to store the recent past (``TASK_RESERVOIR_KW``). Every score is a mean over several
reservoir seeds and several input draws, and the input seeds are the same for every adjacency,
so two adjacencies are compared on the same inputs.

Everything is computed in float64.
"""
from __future__ import annotations

import numpy as np

__all__ = [
    "TASK_RESERVOIR_KW",
    "DEFAULT_WASHOUT",
    "READOUT_DESIGNS",
    "narma10",
    "narma_nrmse",
    "score_narma_adjacency",
    "memory_capacity_inputs",
    "memory_capacity",
    "score_mc_adjacency",
]

# Near-linear, memory-preserving regime: contractive (the echo-state property holds) but
# slow-fading, so the reservoir stores the recent past.
TASK_RESERVOIR_KW = dict(spectral_radius=0.95, leak_range=(0.85, 1.0), input_scale=0.1)
DEFAULT_WASHOUT = 100


# 1. Task generator
def narma10(n_samples, *, seed=0, discard=200, max_resample=50):
    """Generate a NARMA-10 input/target pair.

    s(t) ~ Uniform(0, 0.5); the target obeys the standard 10th-order recurrence

        y[t+1] = 0.3*y[t] + 0.05*y[t]*sum_{i=0..9} y[t-i]
                 + 1.5*s[t-9]*s[t] + 0.1

    NARMA-10 with a uniform(0, 0.5) drive occasionally diverges for an unlucky input
    sequence. The target is not clipped, since clipping would change it; instead the input is
    redrawn with a fresh seed (``seed + attempt``), up to ``max_resample`` attempts, and a
    ``RuntimeError`` is raised if it still diverges.

    Parameters:
        n_samples : int, number of returned timesteps.
        seed : int, base RNG seed for the input sequence.
        discard : int, leading transient timesteps dropped before returning.
        max_resample : int, max divergence-driven resample attempts.

    Returns ``(u, y)``, each ``[n_samples, 1]`` float64, where u is the input and y
    the target.
    """
    n_samples = int(n_samples)
    discard = int(discard)
    L = n_samples + discard

    s = None
    y = None
    for attempt in range(int(max_resample)):
        rng = np.random.default_rng(seed + attempt)
        s_try = rng.uniform(0.0, 0.5, size=L).astype(np.float64)
        y_try = np.zeros(L, dtype=np.float64)
        # y[:10] = 0 by construction; recurrence fills y[10:].
        for t in range(9, L - 1):
            y_try[t + 1] = (
                0.3 * y_try[t]
                + 0.05 * y_try[t] * np.sum(y_try[t - 9:t + 1])
                + 1.5 * s_try[t - 9] * s_try[t]
                + 0.1
            )
        if np.all(np.isfinite(y_try)) and np.max(np.abs(y_try)) <= 1e3:
            s, y = s_try, y_try
            break
    else:
        raise RuntimeError(
            f"narma10 diverged for all {max_resample} resample attempts "
            f"(base seed={seed}); cannot produce a bounded NARMA-10 target."
        )

    u = s[discard:][:, None]
    y = y[discard:][:, None]
    assert u.shape[0] == n_samples, (u.shape, n_samples)
    assert y.shape[0] == n_samples, (y.shape, n_samples)
    return u, y


# 2. Readout and metric
def _ridge_readout(Xtr, Ytr, ridge):
    """Closed-form ridge readout in float64:  W = (X^T X + ridge*I)^-1 X^T Y."""
    Xtr = np.asarray(Xtr, dtype=np.float64)
    Ytr = np.asarray(Ytr, dtype=np.float64)
    G = Xtr.T @ Xtr
    G[np.diag_indices_from(G)] += ridge
    return np.linalg.solve(G, Xtr.T @ Ytr)


#: Readout design matrices. "full" is the standard echo-state readout y = Wout [1; u(t); x(t)]
#: and is the one used for every score. "states" (no intercept) and "bias" are alternatives.
READOUT_DESIGNS = ("states", "bias", "full")


def _design_matrix(states, u=None, design="full"):
    """Assemble the readout design matrix from reservoir states.

    ``"states"`` : x(t) alone, with no intercept, so it cannot represent a target with a
                   nonzero mean unless the states span the constant function.
    ``"bias"``   : [1; x(t)].
    ``"full"``   : [1; u(t); x(t)]. Requires ``u``.
    """
    if design not in READOUT_DESIGNS:
        raise ValueError(f"readout_design must be one of {READOUT_DESIGNS}; got {design!r}")
    X = np.asarray(states, dtype=np.float64)
    if X.ndim == 1:
        X = X[:, None]
    if design == "states":
        return X
    cols = [np.ones((X.shape[0], 1), dtype=np.float64)]
    if design == "full":
        if u is None:
            raise ValueError("readout_design='full' needs the input u; pass u= or use 'bias'.")
        U = np.asarray(u, dtype=np.float64)
        if U.ndim == 1:
            U = U[:, None]
        if U.shape[0] != X.shape[0]:
            raise ValueError(
                f"u (len {U.shape[0]}) must be time-aligned to states (T={X.shape[0]})."
            )
        cols.append(U)
    cols.append(X)
    return np.hstack(cols)


def narma_nrmse(states, y, *, u=None, train_frac=0.5, ridge=1e-6, readout_design="full"):
    """Normalized RMSE of a ridge readout predicting ``y`` from ``states``.

    Contiguous train/test split; lower is better. ~1.0 means no better than
    predicting the mean. ``var(y_test) == 0`` returns 0.0 (degenerate target).

    ``readout_design`` selects the design matrix (see ``_design_matrix``). The default
    ``"full"`` is y = Wout[1; u; x] and needs ``u``; it falls back to ``"bias"`` when ``u`` is
    not supplied.
    """
    states = np.asarray(states, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if y.ndim == 1:
        y = y[:, None]
    T = states.shape[0]
    if y.shape[0] != T:
        raise ValueError(f"y (len {y.shape[0]}) must be aligned to states (T={T}).")
    if readout_design == "full" and u is None:
        readout_design = "bias"
    X = _design_matrix(states, u, readout_design)
    c = int(train_frac * T)
    W = _ridge_readout(X[:c], y[:c], ridge)
    pred = (X[c:] @ W).ravel()
    yte = y[c:].ravel()
    denom = float(np.var(yte))
    if denom <= 0.0:
        return 0.0
    return float(np.sqrt(np.mean((pred - yte) ** 2) / denom))


# 3. State collection and the reservoir builder
def _collect_states(reservoir, u, washout):
    """Return post-washout reservoir states ``[T-washout, N]`` for input ``u``."""
    if hasattr(reservoir, "transform"):
        return np.asarray(reservoir.transform(u, washout=washout))
    X = np.asarray(reservoir.forward(u, collect_states=True))
    return X[washout:]


def _build_connectome(adjacency, *, seed, symmetric=True, n_inputs=1, **kw):
    """Build a ConnectomeReservoir from an adjacency in the near-linear regime.

    The observed connectome and every null structure go through this same symmetric path, so
    only the weighted adjacency differs between them.
    """
    from reservoirs.connectome import ConnectomeReservoir

    regime = {**TASK_RESERVOIR_KW, **kw}
    return ConnectomeReservoir(
        n_inputs=n_inputs, adjacency=adjacency, symmetric=symmetric, seed=seed, **regime
    )


# 4. The averaged score
def _input_seed(d):
    """Per-input-draw seed, reused across adjacencies so that they are compared on the same inputs."""
    return 1000 * d + 7


def score_narma_adjacency(A, *, n_seeds=5, n_input_draws=3, n_samples=2000,
                          washout=DEFAULT_WASHOUT, seed=0, readout_design="full",
                          reservoir_kw=None):
    """Mean NARMA-10 goodness (= -NRMSE; higher is better) of a weighted adjacency.

    Averaged over reservoir seeds 0..n_seeds-1 and input draws 0..n_input_draws-1.
    ``reservoir_kw`` overrides ``TASK_RESERVOIR_KW``.
    """
    reservoir_kw = reservoir_kw or {}
    vals = []
    for s in range(n_seeds):
        res = _build_connectome(A, seed=s, **reservoir_kw)
        for d in range(n_input_draws):
            u, y = narma10(n_samples, seed=_input_seed(d))
            states = _collect_states(res, u, washout)
            vals.append(-narma_nrmse(states, y[washout:], u=u[washout:],
                                     readout_design=readout_design))
    return float(np.mean(vals))


# 5. Memory capacity
def memory_capacity_inputs(n_samples, *, seed=0, low=-1.0, high=1.0):
    """i.i.d. uniform input drive for the memory-capacity task.

    Returns ``u`` of shape ``[n_samples, 1]`` (float64), drawn from
    Uniform(low, high) with ``np.random.default_rng(seed)``.
    """
    rng = np.random.default_rng(seed)
    u = rng.uniform(low, high, size=int(n_samples)).astype(np.float64)
    return u[:, None]


def _r2(a, b):
    """Squared Pearson correlation between two 1-D arrays; 0.0 on zero variance."""
    a = np.asarray(a, dtype=np.float64).ravel()
    b = np.asarray(b, dtype=np.float64).ravel()
    if a.size < 2 or b.size < 2 or a.std() == 0.0 or b.std() == 0.0:
        return 0.0
    r = np.corrcoef(a, b)[0, 1]
    if not np.isfinite(r):
        return 0.0
    return float(r * r)


def memory_capacity(states, u, *, max_delay=None, train_frac=0.5, ridge=1e-6,
                    subtract_chance=True, seed=0, readout_design="bias"):
    """Linear memory capacity of a reservoir's state trajectory.

    For each delay k >= 1 a ridge readout reconstructs u(t-k) from the state at time t
    (``X = states[k:]``, ``target = u[:-k]``), trained on the first ``train_frac`` of the
    sequence. MC_k is the squared correlation between prediction and target on the rest; the
    total memory capacity is the sum over k.

    Parameters:
        states : [T, N], reservoir states, time-aligned to ``u``.
        u : [T] or [T, 1], the input drive (same time index as ``states``).
        max_delay : int or None, max reconstruction delay; default min(2*N, T-10),
            clamped to >= 1.
        train_frac : float, contiguous train fraction (first ``train_frac*len``).
        ridge : float, ridge penalty for the per-delay linear readout.
        subtract_chance : bool, subtract the squared correlation against a seeded
            permutation of the test target (a chance floor), clipped at 0.
        seed : int, base seed for the per-delay chance permutation.

    Returns a dict with 'mc_total', 'mc_curve', 'max_delay', 'n_neurons',
    'mc_fraction'.
    """
    states = np.asarray(states, dtype=np.float64)
    if states.ndim != 2:
        raise ValueError("states must be 2-D [T, N].")
    u_flat = np.asarray(u, dtype=np.float64).ravel()
    T, N = states.shape
    if u_flat.shape[0] != T:
        raise ValueError(
            f"u (len {u_flat.shape[0]}) must be time-aligned to states (T={T})."
        )
    if max_delay is None:
        max_delay = min(2 * N, T - 10)
    max_delay = max(1, int(max_delay))

    design = _design_matrix(states, u_flat, readout_design)

    mc_curve = []
    for k in range(1, max_delay + 1):
        X = design[k:]
        target = u_flat[:-k]
        c = int(train_frac * len(X))
        Xtr, ttr = X[:c], target[:c]
        Xte, tte = X[c:], target[c:]
        if Xtr.shape[0] < 1 or Xte.shape[0] < 2:
            mc_curve.append(0.0)
            continue
        W = _ridge_readout(Xtr, ttr[:, None], ridge)
        pred = (Xte @ W).ravel()
        mc_k = _r2(pred, tte)
        if subtract_chance:
            rng = np.random.default_rng(seed + k)
            chance_k = _r2(pred, rng.permutation(tte))
            mc_k = max(0.0, mc_k - chance_k)
        mc_curve.append(float(mc_k))

    mc_total = float(sum(mc_curve))
    return {
        "mc_total": mc_total,
        "mc_curve": mc_curve,
        "max_delay": int(max_delay),
        "n_neurons": int(N),
        "mc_fraction": float(mc_total / N),
    }


def score_mc_adjacency(A, *, n_seeds=5, n_input_draws=3, n_samples=2000,
                       washout=DEFAULT_WASHOUT, seed=0, readout_design="bias",
                       reservoir_kw=None):
    """Mean total memory capacity of a weighted adjacency (higher is better).

    Averaged over the same reservoir-seed and input-draw grid as ``score_narma_adjacency``;
    the input seeds are reused across adjacencies. ``reservoir_kw`` overrides
    ``TASK_RESERVOIR_KW``.
    """
    reservoir_kw = reservoir_kw or {}
    vals = []
    for s in range(n_seeds):
        res = _build_connectome(A, seed=s, **reservoir_kw)
        for d in range(n_input_draws):
            u = memory_capacity_inputs(n_samples, seed=_input_seed(d))
            states = _collect_states(res, u, washout)
            vals.append(memory_capacity(states, u[washout:], seed=seed,
                                        readout_design=readout_design)["mc_total"])
    return float(np.mean(vals))
