"""reservoirs: the echo-state reservoir built on a weighted connectome, and its two scores.

  - connectome.py : ConnectomeReservoir, a leaky echo-state reservoir whose recurrent weights
                    are a (symmetrised, rescaled) weighted adjacency; only the readout is trained
  - tasks.py      : score_narma_adjacency (NARMA-10) and score_mc_adjacency (memory capacity),
                    the scores of case study B
"""
from .connectome import ConnectomeReservoir

__all__ = ["ConnectomeReservoir"]
