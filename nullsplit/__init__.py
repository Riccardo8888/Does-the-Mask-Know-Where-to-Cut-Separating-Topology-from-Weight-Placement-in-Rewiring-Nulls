"""nullsplit: separate topology from weight placement in rewiring-null comparisons.

A rewiring null changes which node pairs are joined and which edge carries which weight. The
z-score of an empirical weighted structure against its rewired null therefore sums a wiring
term and a weight-placement term.

    from nullsplit import decompose
    from nullsplit.graphs import DEGREE_PRESERVING

    r = decompose(A, my_score, DEGREE_PRESERVING, n_nulls=200, n_draws=50)
    print(r.summary())

The score can be any function of the structure, for example a reservoir's NARMA error, a
trained network's test accuracy or a GNN's node-classification score. The structure can be
any object the null family accepts.

Design choices:

1. The matched side is averaged over draws of the weight rule. On connectome-scale problems a
   single draw carries about one z unit of noise, enough to flip the sign of the wiring term.
2. The rewiring and its weight rule are paired in a :class:`NullFamily` and validated, since
   the decomposition assumes that the matched side carries the null's own weight rule.
3. The denominator can be split as well, with :func:`nullsplit.variance.decompose_variance`.
"""
from .core import Decomposition, NullFamily, decompose
from .stats import ensemble_p, required_draws, two_sample_perm_p
from .variance import VarianceSplit, decompose_variance

__version__ = "0.1.0"

__all__ = [
    "decompose",
    "Decomposition",
    "NullFamily",
    "decompose_variance",
    "VarianceSplit",
    "required_draws",
    "ensemble_p",
    "two_sample_perm_p",
]
