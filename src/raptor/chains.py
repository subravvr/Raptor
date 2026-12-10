# =============================================================================
# Copyright (c) 2025 Oak Ridge National Laboratory
#
# All rights reserved.
#
# This file is part of Raptor.
#
# For details, see the top-level LICENSE file at:
# https://github.com/ORNL-MDF/Raptor/LICENSE
# =============================================================================
"""Chains of spatially contiguous path vectors.

A chain is a maximal run of consecutive path vectors in which each vector
starts where the previous one ends. This allows for polyline approximations
to curved paths. A time gap at a joint (a dwell) does not
break a chain. ``chain_dwell_offsets`` computes the total dwell time
before each vector within its chain, summed over all earlier joints. The
phases of each vector are shifted to ensure continuity in fluctuations
along a chain.
"""

from typing import List

import numpy as np

from .structures import PathVector


# Largest end-to-start separation (m) that still joins two path vectors.
DEFAULT_CHAIN_TOLERANCE = 1.0e-9


def chain_indices(
    path_vectors: List[PathVector],
    tolerance: float = DEFAULT_CHAIN_TOLERANCE,
) -> np.ndarray:
    """Return each vector's chain index, nondecreasing in path order."""
    chains = np.zeros(len(path_vectors), dtype=np.int64)
    if len(path_vectors) < 2:
        return chains
    end_points = np.array([p.end_point for p in path_vectors[:-1]])
    start_points = np.array([p.start_point for p in path_vectors[1:]])
    separations = np.linalg.norm(start_points - end_points, axis=1)
    chains[1:] = np.cumsum(separations > tolerance)
    return chains


def chain_dwell_offsets(
    path_vectors: List[PathVector], chains: np.ndarray
) -> np.ndarray:
    """Return the dwell time (s) before each vector within its chain."""
    offsets = np.zeros(len(path_vectors), dtype=np.float64)
    for i in range(1, len(path_vectors)):
        if chains[i] != chains[i - 1]:
            continue
        dwell = path_vectors[i].start_time - path_vectors[i - 1].end_time
        offsets[i] = offsets[i - 1] + max(dwell, 0.0)
    return offsets
