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
"""Tests for chain detection in raptor.chains."""

import numpy as np

from raptor.chains import chain_dwell_offsets, chain_indices
from raptor.structures import PathVector


def make_vector(start, end, start_time, end_time):
    return PathVector(
        np.array(start, dtype=np.float64),
        np.array(end, dtype=np.float64),
        start_time,
        end_time,
    )


class TestChainIndices:
    def test_contiguous_vectors_form_one_chain(self):
        vectors = [
            make_vector([0, 0, 0], [1e-3, 0, 0], 0.0, 1e-3),
            make_vector([1e-3, 0, 0], [1e-3, 1e-3, 0], 1e-3, 2e-3),
            make_vector([1e-3, 1e-3, 0], [0, 1e-3, 0], 2e-3, 3e-3),
        ]
        np.testing.assert_array_equal(chain_indices(vectors), [0, 0, 0])

    def test_jump_in_space_breaks_chain(self):
        vectors = [
            make_vector([0, 0, 0], [1e-3, 0, 0], 0.0, 1e-3),
            make_vector([1e-3, 1e-6, 0], [2e-3, 1e-6, 0], 1e-3, 2e-3),
        ]
        np.testing.assert_array_equal(chain_indices(vectors), [0, 1])

    def test_dwell_at_joint_keeps_chain(self):
        vectors = [
            make_vector([0, 0, 0], [1e-3, 0, 0], 0.0, 1e-3),
            make_vector([1e-3, 0, 0], [1e-3, 1e-3, 0], 2e-3, 3e-3),
        ]
        chains = chain_indices(vectors)
        np.testing.assert_array_equal(chains, [0, 0])
        np.testing.assert_allclose(
            chain_dwell_offsets(vectors, chains), [0.0, 1e-3]
        )

    def test_layer_step_breaks_chain(self):
        vectors = [
            make_vector([0, 0, 0], [1e-3, 0, 0], 0.0, 1e-3),
            make_vector([1e-3, 0, 30e-6], [0, 0, 30e-6], 1e-3, 2e-3),
        ]
        np.testing.assert_array_equal(chain_indices(vectors), [0, 1])

    def test_single_and_empty(self):
        single = [make_vector([0, 0, 0], [1e-3, 0, 0], 0.0, 1e-3)]
        np.testing.assert_array_equal(chain_indices(single), [0])
        chains = chain_indices([])
        assert chains.dtype == np.int64
        assert chains.size == 0
        assert chain_dwell_offsets([], chains).size == 0


class TestChainDwellOffsets:
    def test_offsets_accumulate(self):
        vectors = [
            make_vector([0, 0, 0], [1e-3, 0, 0], 0.0, 1e-3),
            make_vector([1e-3, 0, 0], [2e-3, 0, 0], 2e-3, 3e-3),
            make_vector([2e-3, 0, 0], [3e-3, 0, 0], 5e-3, 6e-3),
        ]
        chains = chain_indices(vectors)
        np.testing.assert_array_equal(chains, [0, 0, 0])
        np.testing.assert_allclose(
            chain_dwell_offsets(vectors, chains), [0.0, 1e-3, 3e-3]
        )

    def test_offsets_reset_at_chain_start(self):
        vectors = [
            make_vector([0, 0, 0], [1e-3, 0, 0], 0.0, 1e-3),
            make_vector([1e-3, 0, 0], [2e-3, 0, 0], 2e-3, 3e-3),
            make_vector([5e-3, 0, 0], [6e-3, 0, 0], 4e-3, 5e-3),
            make_vector([6e-3, 0, 0], [7e-3, 0, 0], 7e-3, 8e-3),
        ]
        chains = chain_indices(vectors)
        np.testing.assert_array_equal(chains, [0, 0, 1, 1])
        np.testing.assert_allclose(
            chain_dwell_offsets(vectors, chains), [0.0, 1e-3, 0.0, 2e-3]
        )
