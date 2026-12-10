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
"""Tests for the current melt-mask geometry and compiled core kernel."""

import dataclasses
from pathlib import Path

import numpy as np
import pytest

import raptor.core as core
import raptor.resources as resources
from raptor.api import _assign_melt_pool_properties
from raptor.core import (
    classify_horizontal_melt_and_boundary,
    conservative_vertical_interval,
    compute_melt_mask_grid,
)
from raptor.spectral import (
    build_spectral_history_batch,
    build_spectral_tables,
    evaluate_spectra_fast,
    evaluate_spectral_table,
    prepare_spectral_history_plan,
    spectral_approximation_error_bound,
)
from raptor.structures import Grid, MeltPool, PathVector
from raptor.spatial import build_spatial_index


RESOLUTION = 5.0e-6
WIDTH = 200.0e-6
HEIGHT = 100.0e-6
DEPTH = 80.0e-6


@pytest.fixture
def constant_melt_pool():
    width = np.array([[WIDTH, 0.0, 0.0]], dtype=np.float64)
    depth = np.array([[DEPTH, 0.0, 0.0]], dtype=np.float64)
    height = np.array([[HEIGHT, 0.0, 0.0]], dtype=np.float64)
    return MeltPool(
        width,
        depth,
        height,
        WIDTH,
        DEPTH,
        HEIGHT,
        2.0,
        2.0,
        2.0,
        False,
    )


@pytest.fixture
def path_vector():
    vector = PathVector(
        np.array([0.0, 0.0, 0.0], dtype=np.float64),
        np.array([1.0e-3, 0.0, 0.0], dtype=np.float64),
        0.0,
        1.0e-3,
    )
    vector.set_coordinate_frame()
    return vector


def radial_signed_distance(y, z, shape_factor):
    """Independent bisection reference for the radial boundary distance."""
    radius = np.hypot(y, z)
    half_width = WIDTH / 2.0
    if radius < RESOLUTION:
        return -min(half_width, HEIGHT, DEPTH)
    vertical_scale = HEIGHT if z >= 0.0 else DEPTH
    direction_y = y / radius
    direction_z = abs(z) / radius
    lower = 0.0
    upper = max(half_width, vertical_scale)
    while (upper * direction_y / half_width) ** 2 + (
        upper * direction_z / vertical_scale
    ) ** shape_factor < 1.0:
        upper *= 2.0
    for _ in range(80):
        midpoint = 0.5 * (lower + upper)
        value = (midpoint * direction_y / half_width) ** 2 + (
            midpoint * direction_z / vertical_scale
        ) ** shape_factor
        if value < 1.0:
            lower = midpoint
        else:
            upper = midpoint
    return radius - 0.5 * (lower + upper)


def classify_reference(y, z, shape_factor):
    signed_distance = radial_signed_distance(y, z, shape_factor)
    return (
        signed_distance < 1.0e-12,
        abs(signed_distance) - RESOLUTION <= 1.0e-12,
    )


def evaluate_spectra_reference(
    time,
    vector_index,
    width_phases,
    depth_phases,
    height_phases,
    width_amplitudes,
    width_frequencies,
    depth_amplitudes,
    depth_frequencies,
    height_amplitudes,
    height_frequencies,
):
    result = []
    for phases, amplitudes, frequencies in (
        (width_phases, width_amplitudes, width_frequencies),
        (depth_phases, depth_amplitudes, depth_frequencies),
        (height_phases, height_amplitudes, height_frequencies),
    ):
        angles = 2.0 * np.pi * time * frequencies + phases[vector_index]
        result.append(float(np.sum(amplitudes * np.cos(angles))))
    return tuple(result)


class TestOptimizedGeometry:
    @pytest.mark.parametrize(
        ("y", "z"),
        [
            (0.0, 0.0),
            (WIDTH / 2.0, 0.0),
            (-WIDTH / 2.0, 0.0),
            (0.0, HEIGHT),
            (0.0, -DEPTH),
        ],
    )
    def test_axis_and_center_classification(self, y, z):
        expected = classify_reference(y, z, 2.0)
        half_width = WIDTH / 2.0
        actual = classify_horizontal_melt_and_boundary(
            y * y,
            (y / half_width) ** 2,
            half_width,
            z,
            HEIGHT,
            DEPTH,
            2.0,
            2.0,
            RESOLUTION,
        )
        assert actual == expected

    @pytest.mark.parametrize("shape_factor", [0.5, 1.0, 2.0, 10.0])
    def test_classifier_matches_radial_reference(self, shape_factor):
        rng = np.random.default_rng(123)
        for y, z in rng.uniform(-250.0e-6, 250.0e-6, size=(200, 2)):
            expected = classify_reference(y, z, shape_factor)
            a = WIDTH / 2.0
            horizontal = classify_horizontal_melt_and_boundary(
                y * y,
                (y / a) ** 2,
                a,
                z,
                HEIGHT,
                DEPTH,
                shape_factor,
                shape_factor,
                RESOLUTION,
            )
            assert horizontal == expected

    @pytest.mark.parametrize("shape_factor", [0.5, 1.0, 2.0, 10.0])
    def test_conservative_interval_never_excludes_interactions(
        self, shape_factor
    ):
        rng = np.random.default_rng(789)
        for y, z in rng.uniform(-250.0e-6, 250.0e-6, size=(1000, 2)):
            is_melted, is_boundary = classify_reference(y, z, shape_factor)
            status, lower, upper = conservative_vertical_interval(
                y,
                WIDTH,
                HEIGHT,
                DEPTH,
                shape_factor,
                shape_factor,
                RESOLUTION,
            )
            if is_melted or is_boundary:
                assert status == 1
                assert lower <= z <= upper


class TestPathVectorValidation:
    @pytest.mark.parametrize(
        ("start", "end", "start_time", "end_time"),
        [
            (np.zeros(2), np.zeros(3), 0.0, 1.0),
            (np.array([np.nan, 0.0, 0.0]), np.zeros(3), 0.0, 1.0),
            (np.zeros(3), np.zeros(3), 2.0, 1.0),
        ],
    )
    def test_invalid_path_vectors_are_rejected(
        self, start, end, start_time, end_time
    ):
        with pytest.raises(ValueError):
            PathVector(start, end, start_time, end_time)


class TestFastSpectralMath:
    def test_fast_path_respects_error_budget_and_rejects_unsafe_input(self):
        amplitudes = np.array(
            [148.0e-6, 12.0e-6, -4.0e-6, 2.0e-6],
            dtype=np.float64,
        )
        frequencies = np.array([0.0, 3100.0, 6200.0, 9300.0])
        phases = np.array([[0.0, 0.7, 2.1, 5.4]], dtype=np.float64)
        duration = 1.0e-3
        bound = spectral_approximation_error_bound(
            amplitudes, frequencies, duration
        )
        maximum_error = 0.0
        for time in np.linspace(0.0, duration, 201):
            exact, _, _ = evaluate_spectra_reference(
                time,
                0,
                phases,
                phases,
                phases,
                amplitudes,
                frequencies,
                amplitudes,
                frequencies,
                amplitudes,
                frequencies,
            )
            approximate, _, _ = evaluate_spectra_fast(
                time,
                0,
                phases.astype(np.float32),
                phases.astype(np.float32),
                phases.astype(np.float32),
                amplitudes.astype(np.float32),
                frequencies.astype(np.float32),
                amplitudes.astype(np.float32),
                frequencies.astype(np.float32),
                amplitudes.astype(np.float32),
                frequencies.astype(np.float32),
            )
            maximum_error = max(maximum_error, abs(exact - approximate))
        assert maximum_error <= bound
        assert bound <= RESOLUTION * 0.25
        unsafe_bound = spectral_approximation_error_bound(
            np.array([1.0e-3]),
            np.array([1.0e12]),
            1.0,
        )
        assert unsafe_bound > RESOLUTION * 0.25

        remaining_error = RESOLUTION * 0.25 - bound
        curvature = np.sum(
            np.abs(amplitudes) * (2.0 * np.pi * frequencies) ** 2
        )
        time_step = np.sqrt(8.0 * remaining_error / curvature)
        point_count = int(np.ceil(duration / time_step)) + 1
        offsets = np.array([0, point_count], dtype=np.int64)
        phases32 = phases.astype(np.float32)
        amplitudes32 = amplitudes.astype(np.float32)
        frequencies32 = frequencies.astype(np.float32)
        table = build_spectral_tables(
            np.array([duration]),
            offsets,
            np.zeros(1, dtype=np.int64),
            np.array([point_count], dtype=np.int64),
            phases32,
            phases32,
            phases32,
            amplitudes32,
            frequencies32,
            amplitudes32,
            frequencies32,
            amplitudes32,
            frequencies32,
        )
        maximum_table_error = 0.0
        for fraction in np.linspace(0.0, 1.0, 201):
            exact, _, _ = evaluate_spectra_reference(
                fraction * duration,
                0,
                phases,
                phases,
                phases,
                amplitudes,
                frequencies,
                amplitudes,
                frequencies,
                amplitudes,
                frequencies,
            )
            interpolated, _, _ = evaluate_spectral_table(
                fraction,
                0,
                offsets,
                table,
                np.zeros(1, dtype=np.int64),
                np.array([point_count], dtype=np.int64),
            )
            maximum_table_error = max(
                maximum_table_error, abs(exact - interpolated)
            )
        assert maximum_table_error <= RESOLUTION * 0.25

        sample_start = int(np.floor(0.25 * (point_count - 1)))
        sample_stop = int(np.floor(0.75 * (point_count - 1))) + 2
        window_offsets = np.array([0, sample_stop - sample_start])
        window_table = build_spectral_tables(
            np.array([duration]),
            window_offsets,
            np.array([sample_start], dtype=np.int64),
            np.array([point_count], dtype=np.int64),
            phases32,
            phases32,
            phases32,
            amplitudes32,
            frequencies32,
            amplitudes32,
            frequencies32,
            amplitudes32,
            frequencies32,
        )
        for fraction in np.linspace(0.25, 0.75, 101):
            complete_value = evaluate_spectral_table(
                fraction,
                0,
                offsets,
                table,
                np.zeros(1, dtype=np.int64),
                np.array([point_count], dtype=np.int64),
            )
            window_value = evaluate_spectral_table(
                fraction,
                0,
                window_offsets,
                window_table,
                np.array([sample_start], dtype=np.int64),
                np.array([point_count], dtype=np.int64),
            )
            np.testing.assert_array_equal(window_value, complete_value)


def prepare_vector(vector, melt_pool):
    vector.set_melt_pool_properties(melt_pool)
    return vector


class TestComputeMeltMask:
    def test_memory_budget_priority_and_ordered_streaming(
        self,
        constant_melt_pool,
        path_vector,
        monkeypatch,
    ):
        mebibyte = 1024**2
        monkeypatch.setattr(
            resources,
            "read_cgroup_remaining_bytes",
            lambda: None,
        )
        monkeypatch.setattr(
            resources,
            "available_memory_bytes",
            lambda: 100 * mebibyte,
        )
        monkeypatch.setenv("RAPTOR_MEMORY_LIMIT_MB", "40")
        assert resources.resolve_memory_budget(20) == (20 * mebibyte, "api")
        assert resources.resolve_memory_budget(None) == (
            40 * mebibyte,
            "environment",
        )
        monkeypatch.delenv("RAPTOR_MEMORY_LIMIT_MB")
        assert resources.resolve_memory_budget(None) == (
            80 * mebibyte,
            "automatic",
        )

        second_vector = PathVector(
            np.array([0.0, 50.0e-6, 0.0]),
            np.array([1.0e-3, 50.0e-6, 0.0]),
            0.0,
            1.0e-3,
        )
        second_vector.set_coordinate_frame()
        vectors = [
            prepare_vector(path_vector, constant_melt_pool),
            prepare_vector(second_vector, constant_melt_pool),
        ]
        grid = Grid(
            RESOLUTION,
            bound_box=np.array(
                [
                    [0.0, -100.0e-6, -20.0e-6],
                    [50.0e-6, 150.0e-6, 20.0e-6],
                ]
            ),
        )
        active, _, tile_size, offsets, indices = build_spatial_index(
            grid.origin,
            grid.shape,
            grid.resolution,
            vectors,
        )
        spectral_plan = prepare_spectral_history_plan(
            grid.resolution,
            constant_melt_pool,
            active,
        )
        fixed_bytes = 100
        spectral_offsets_bytes = (
            spectral_plan.point_counts.size + 1
        ) * np.dtype(np.int64).itemsize
        largest_vector_bytes = (
            int(np.max(spectral_plan.point_counts))
            * 3
            * np.dtype(np.float32).itemsize
        )
        streaming_minimum = (
            fixed_bytes + spectral_offsets_bytes + largest_vector_bytes
        )
        execution_plan = resources.plan_memory_execution(
            streaming_minimum,
            "test",
            fixed_bytes,
            spectral_plan,
            0,
        )
        assert execution_plan.mode == "streamed"
        assert execution_plan.batches == [(0, 1), (1, 2)]
        with pytest.raises(MemoryError, match="memory_limit_mb"):
            resources.plan_memory_execution(
                streaming_minimum - 1,
                "test",
                fixed_bytes,
                spectral_plan,
                0,
            )

        resident = compute_melt_mask_grid(
            grid.origin,
            grid.shape,
            grid.resolution,
            constant_melt_pool,
            active,
            tile_size=tile_size,
            candidate_offsets=offsets,
            candidate_indices=indices,
        )

        original_planner = core.plan_memory_execution

        def force_two_batches(*args):
            plan = original_planner(*args)
            plan.mode = "streamed"
            plan.batches = [(0, 1), (1, 2)]
            return plan

        monkeypatch.setattr(
            core,
            "plan_memory_execution",
            force_two_batches,
        )
        diagnostics = {}
        streamed = compute_melt_mask_grid(
            grid.origin,
            grid.shape,
            grid.resolution,
            constant_melt_pool,
            active,
            tile_size=tile_size,
            candidate_offsets=offsets,
            candidate_indices=indices,
            diagnostics=diagnostics,
        )
        np.testing.assert_array_equal(streamed, resident)
        assert diagnostics["execution_mode"] == "streamed"
        assert diagnostics["spectral_table_batches"] == 2

        untracked_streamed = compute_melt_mask_grid(
            grid.origin,
            grid.shape,
            grid.resolution,
            constant_melt_pool,
            active,
            tile_size=tile_size,
            candidate_offsets=offsets,
            candidate_indices=indices,
            boundary_tracking=False,
        )
        monkeypatch.setattr(core, "plan_memory_execution", original_planner)
        untracked = compute_melt_mask_grid(
            grid.origin,
            grid.shape,
            grid.resolution,
            constant_melt_pool,
            active,
            tile_size=tile_size,
            candidate_offsets=offsets,
            candidate_indices=indices,
            boundary_tracking=False,
        )
        np.testing.assert_array_equal(untracked_streamed, untracked)
        assert set(np.unique(untracked)) <= {0, 1}
        assert np.any(resident >= 2)
        assert np.all(untracked[resident == 1] == 1)
        assert np.all(untracked[resident == 0] == 0)

    def test_optimized_grid_kernel_and_orientation_contract(
        self, constant_melt_pool, path_vector
    ):
        prepare_vector(path_vector, constant_melt_pool)
        grid = Grid(
            RESOLUTION,
            bound_box=np.array([[0.0, 0.0, 0.0], [20.0e-6, 200.0e-6, 10.0e-6]]),
        )
        active, shape, tile_size, offsets, indices = build_spatial_index(
            grid.origin, grid.shape, grid.resolution, [path_vector]
        )
        actual = compute_melt_mask_grid(
            grid.origin,
            grid.shape,
            grid.resolution,
            constant_melt_pool,
            active,
            tile_size=tile_size,
            candidate_offsets=offsets,
            candidate_indices=indices,
        ).reshape(grid.shape)
        expected = np.zeros(grid.shape, dtype=np.int8)
        half_width = float(np.float32(WIDTH)) / 2.0
        height = float(np.float32(HEIGHT))
        depth = float(np.float32(DEPTH))
        for voxel_y in range(grid.shape[1]):
            y = grid.origin[1] + voxel_y * grid.resolution
            for voxel_z in range(grid.shape[2]):
                z = grid.origin[2] + voxel_z * grid.resolution
                melted, boundary = classify_horizontal_melt_and_boundary(
                    y * y,
                    (y / half_width) ** 2,
                    half_width,
                    z,
                    height,
                    depth,
                    2.0,
                    2.0,
                    RESOLUTION,
                )
                expected[:, voxel_y, voxel_z] = 2 if boundary else int(melted)
        np.testing.assert_array_equal(actual, expected)
        assert actual.dtype == np.int8

        sloped_vector = PathVector(
            np.array([0.0, 0.0, 0.0]),
            np.array([20.0e-6, 0.0, 10.0e-6]),
            0.0,
            1.0e-3,
        )
        sloped_vector.set_coordinate_frame()
        prepare_vector(sloped_vector, constant_melt_pool)
        active, shape, tile_size, offsets, indices = build_spatial_index(
            grid.origin, grid.shape, grid.resolution, [sloped_vector]
        )
        with pytest.raises(ValueError, match="horizontal path vectors"):
            compute_melt_mask_grid(
                grid.origin,
                grid.shape,
                grid.resolution,
                constant_melt_pool,
                active,
                tile_size=tile_size,
                candidate_offsets=offsets,
                candidate_indices=indices,
            )

    def test_tile_size_changes_index_only(
        self,
        constant_melt_pool,
        path_vector,
    ):
        prepare_vector(path_vector, constant_melt_pool)
        grid = Grid(
            RESOLUTION,
            bound_box=np.array(
                [[0.0, -100.0e-6, -10.0e-6], [50.0e-6, 100.0e-6, 10.0e-6]]
            ),
        )
        reference = None
        for requested_tile_size in (1, 7, 128):
            active, _, tile_size, offsets, indices = build_spatial_index(
                grid.origin,
                grid.shape,
                grid.resolution,
                [path_vector],
                tile_size=requested_tile_size,
            )
            actual = compute_melt_mask_grid(
                grid.origin,
                grid.shape,
                grid.resolution,
                constant_melt_pool,
                active,
                tile_size=tile_size,
                candidate_offsets=offsets,
                candidate_indices=indices,
            )
            if reference is None:
                reference = actual
            else:
                np.testing.assert_array_equal(actual, reference)

    def test_exact_spatial_index_is_complete_ordered_and_equivalent(
        self,
        constant_melt_pool,
    ):
        grid = Grid(
            RESOLUTION,
            bound_box=np.array(
                [[0.0, 0.0, -10.0e-6], [1.0e-3, 1.0e-3, 10.0e-6]]
            ),
        )
        vectors = [
            PathVector(
                np.array([-100.0e-6, 0.0, 0.0]),
                np.array([1.1e-3, 1.0e-3, 0.0]),
                0.0,
                1.0e-3,
            ),
            PathVector(
                np.array([-100.0e-6, 1.0e-3, 0.0]),
                np.array([1.1e-3, 0.0, 0.0]),
                0.0,
                1.0e-3,
            ),
            PathVector(
                np.array([-100.0e-6, 0.5e-3, 0.0]),
                np.array([1.1e-3, 0.5e-3, 0.0]),
                0.0,
                1.0e-3,
            ),
            PathVector(
                np.array([0.5e-3, -100.0e-6, 0.0]),
                np.array([0.5e-3, 1.1e-3, 0.0]),
                0.0,
                1.0e-3,
            ),
        ]
        for vector in vectors:
            vector.set_coordinate_frame()
            prepare_vector(vector, constant_melt_pool)

        active, shape, tile_size, offsets, indices = build_spatial_index(
            grid.origin,
            grid.shape,
            grid.resolution,
            vectors,
            tile_size=10,
        )
        for tile_index in range(offsets.size - 1):
            tile_indices = indices[
                offsets[tile_index] : offsets[tile_index + 1]
            ]
            assert np.all(np.diff(tile_indices) > 0)

        tile_count_y = (shape[1] + tile_size - 1) // tile_size
        for voxel_x in range(shape[0]):
            x = grid.origin[0] + voxel_x * grid.resolution
            for voxel_y in range(shape[1]):
                y = grid.origin[1] + voxel_y * grid.resolution
                tile_index = (
                    voxel_x // tile_size
                ) * tile_count_y + voxel_y // tile_size
                tile_indices = indices[
                    offsets[tile_index] : offsets[tile_index + 1]
                ]
                for vector_index, vector in enumerate(active):
                    delta_x = x - vector.centroid[0]
                    delta_y = y - vector.centroid[1]
                    transverse = delta_x * vector.e0[0] + delta_y * vector.e0[1]
                    longitudinal = (
                        delta_x * vector.e1[0] + delta_y * vector.e1[1]
                    )
                    if (
                        transverse * transverse <= vector.L0_sqr
                        and longitudinal * longitudinal <= vector.L1_sqr
                    ):
                        assert vector_index in tile_indices

        exact = compute_melt_mask_grid(
            grid.origin,
            grid.shape,
            grid.resolution,
            constant_melt_pool,
            active,
            tile_size=tile_size,
            candidate_offsets=offsets,
            candidate_indices=indices,
        )
        tile_count = offsets.size - 1
        exhaustive_offsets = np.arange(tile_count + 1, dtype=np.int64) * len(
            active
        )
        exhaustive_indices = np.tile(
            np.arange(len(active), dtype=np.int32),
            tile_count,
        )
        exhaustive = compute_melt_mask_grid(
            grid.origin,
            grid.shape,
            grid.resolution,
            constant_melt_pool,
            active,
            tile_size=tile_size,
            candidate_offsets=exhaustive_offsets,
            candidate_indices=exhaustive_indices,
        )
        np.testing.assert_array_equal(exact, exhaustive)
        assert indices.size < exhaustive_indices.size

    def test_spectral_error_control_changes_table_density(
        self,
        path_vector,
    ):
        width = np.array([[WIDTH, 0.0, 0.0], [10.0e-6, 1000.0, 0.2]])
        depth = np.array([[DEPTH, 0.0, 0.0], [5.0e-6, 1000.0, 0.3]])
        height = np.array([[HEIGHT, 0.0, 0.0], [5.0e-6, 1000.0, 0.4]])
        melt_pool = MeltPool(
            width,
            depth,
            height,
            WIDTH,
            DEPTH,
            HEIGHT,
            2.0,
            2.0,
            2.0,
            False,
        )
        prepare_vector(path_vector, melt_pool)
        grid = Grid(
            RESOLUTION,
            bound_box=np.array(
                [[0.0, -20.0e-6, 0.0], [20.0e-6, 20.0e-6, 10.0e-6]]
            ),
        )
        active, _, tile_size, offsets, indices = build_spatial_index(
            grid.origin,
            grid.shape,
            grid.resolution,
            [path_vector],
        )

        diagnostics = {}
        compute_melt_mask_grid(
            grid.origin,
            grid.shape,
            grid.resolution,
            melt_pool,
            active,
            tile_size=tile_size,
            candidate_offsets=offsets,
            candidate_indices=indices,
            spectral_error_fraction=0.5,
            diagnostics=diagnostics,
        )
        loose_points = diagnostics["full_spectral_table_points"]

        compute_melt_mask_grid(
            grid.origin,
            grid.shape,
            grid.resolution,
            melt_pool,
            active,
            tile_size=tile_size,
            candidate_offsets=offsets,
            candidate_indices=indices,
            spectral_error_fraction=0.125,
            diagnostics=diagnostics,
        )
        assert diagnostics["full_spectral_table_points"] > loose_points

    def test_spatial_index_retains_vector_whose_melt_envelope_reaches_grid(
        self, constant_melt_pool
    ):
        near = PathVector(
            np.array([0.0, 120.0e-6, 0.0]),
            np.array([1.0e-3, 120.0e-6, 0.0]),
            0.0,
            1.0,
        )
        far = PathVector(
            np.array([0.0, 1.0e-3, 0.0]),
            np.array([1.0e-3, 1.0e-3, 0.0]),
            0.0,
            1.0,
        )
        for vector in (near, far):
            vector.set_coordinate_frame()
            vector.set_melt_pool_properties(constant_melt_pool)
        active, *_ = build_spatial_index(
            np.zeros(3),
            (101, 21, 21),
            RESOLUTION,
            [near, far],
        )
        assert near in active
        assert far not in active

    def test_supplied_dimension_phases_remain_independent(self):
        width = np.array([[WIDTH, 0.0, 0.1], [1.0e-6, 1.0, 0.2]])
        depth = np.array([[DEPTH, 0.0, 0.3]])
        height = np.array([[HEIGHT, 0.0, 0.4], [1.0e-6, 2.0, 0.5]])
        melt_pool = MeltPool(
            width,
            depth,
            height,
            WIDTH,
            DEPTH,
            HEIGHT,
            2.0,
            2.0,
            2.0,
            False,
        )
        vector = PathVector(np.zeros(3), np.ones(3), 0.0, 1.0)
        vector.set_coordinate_frame()
        vector.set_melt_pool_properties(melt_pool)
        np.testing.assert_array_equal(vector.width_phases, width[:, 2])
        np.testing.assert_array_equal(vector.depth_phases, depth[:, 2])
        np.testing.assert_array_equal(vector.height_phases, height[:, 2])


# =============================================================================
# Tests for end caps
# =============================================================================

DATA = Path(__file__).parent / "data"
CAP_HEIGHT = 60.0e-6
# Vertical extent of the cap test grids: one track plus two voxels.
CAP_Z_RANGE = (-DEPTH - 2 * RESOLUTION, CAP_HEIGHT + 2 * RESOLUTION)


def _cap_constant_pool(end_caps):
    oscillations = [
        np.array([[value, 0.0, 0.0]]) for value in (WIDTH, DEPTH, CAP_HEIGHT)
    ]
    return MeltPool(
        *oscillations,
        WIDTH,
        DEPTH,
        CAP_HEIGHT,
        2.0,
        2.0,
        2.0,
        False,
        chain_phases=end_caps,
        end_caps=end_caps,
    )


def _cap_random_pool(end_caps=False):
    def oscillations(mean, amplitudes, frequencies):
        rows = [[mean, 0.0, 0.0]] + [
            [amplitude, frequency, 0.3]
            for amplitude, frequency in zip(amplitudes, frequencies)
        ]
        return np.array(rows, dtype=np.float64)

    width = oscillations(WIDTH, [10e-6, 6e-6, 3e-6], [210.0, 740.0, 1830.0])
    depth = oscillations(DEPTH, [5e-6, 2e-6], [330.0, 1170.0])
    height = oscillations(CAP_HEIGHT, [4e-6, 2e-6, 1e-6], [150.0, 520.0, 990.0])
    return MeltPool(
        width,
        depth,
        height,
        np.abs(width[:, 0]).sum(),
        np.abs(depth[:, 0]).sum(),
        np.abs(height[:, 0]).sum(),
        2.0,
        2.0,
        2.0,
        True,
        chain_phases=end_caps,
        end_caps=end_caps,
    )


def _cap_step_pool(vectors, widths, depths, heights, pad_frequency=None):
    """Give each vector its own constant dimensions with end caps on.

    The pool has one mode sized to the largest dimensions, and each vector's
    phase sets its constant value. ``pad_frequency`` adds a 1 um mode that
    enlarges the spectral table.
    """
    amplitudes = [max(widths), max(depths), max(heights)]
    extra = [] if pad_frequency is None else [[1e-6, pad_frequency, 0.0]]
    oscillations = [
        np.array([[amplitude, 0.0, 0.0]] + extra) for amplitude in amplitudes
    ]
    maxima = [amplitude + 1e-6 * len(extra) for amplitude in amplitudes]
    melt_pool = MeltPool(
        *oscillations,
        *maxima,
        2.0,
        2.0,
        2.0,
        False,
        chain_phases=True,
        end_caps=True,
    )
    padding = [0.0] * len(extra)
    for vector, width, depth, height in zip(vectors, widths, depths, heights):
        vector.set_melt_pool_properties(melt_pool)
        vector.width_phases = np.array(
            [np.arccos(min(width / amplitudes[0], 1.0))] + padding
        )
        vector.depth_phases = np.array(
            [np.arccos(min(depth / amplitudes[1], 1.0))] + padding
        )
        vector.height_phases = np.array(
            [np.arccos(min(height / amplitudes[2], 1.0))] + padding
        )
        vector.phases = vector.width_phases
    return melt_pool


def _cap_vectors(points, speed=1.0, dwell=0.0):
    """Horizontal vectors through ``points``, with a dwell at each joint."""
    vectors = []
    start_time = 0.0
    for start, end in zip(points[:-1], points[1:]):
        start = np.array([start[0], start[1], 0.0])
        end = np.array([end[0], end[1], 0.0])
        duration = np.hypot(*(end - start)[:2]) / speed
        vectors.append(
            PathVector(start, end, start_time, start_time + duration)
        )
        start_time += duration + dwell
    for vector in vectors:
        vector.set_coordinate_frame()
    return vectors


def _cap_grid(lower, upper):
    lower = np.asarray(lower, dtype=np.float64)
    upper = np.asarray(upper, dtype=np.float64)
    counts = np.floor((upper - lower) / RESOLUTION + 0.5).astype(int) + 1
    return lower, tuple(int(n) for n in counts)


def _cap_mask(
    vectors,
    melt_pool,
    lower,
    upper,
    *,
    seed=None,
    assign_phases=True,
    boundary_tracking=False,
    memory_limit_mb=None,
    diagnostics=None,
):
    """Melt mask on a box, with phases drawn from ``seed`` by default."""
    if assign_phases:
        _assign_melt_pool_properties(vectors, melt_pool, seed)
    origin, shape = _cap_grid(lower, upper)
    active, _, tile_size, offsets, indices = build_spatial_index(
        origin, shape, RESOLUTION, vectors
    )
    mask = compute_melt_mask_grid(
        origin,
        shape,
        RESOLUTION,
        melt_pool,
        active,
        tile_size=tile_size,
        candidate_offsets=offsets,
        candidate_indices=indices,
        boundary_tracking=boundary_tracking,
        memory_limit_mb=memory_limit_mb,
        diagnostics=diagnostics,
    )
    return mask.reshape(shape), origin, shape


def _cap_coordinates(origin, shape):
    axes = [origin[k] + RESOLUTION * np.arange(shape[k]) for k in range(3)]
    return np.meshgrid(*axes, indexing="ij")


def _segment_distance(x, y, start, end):
    start = np.asarray(start, dtype=np.float64)
    direction = np.asarray(end, dtype=np.float64) - start
    length_sqr = direction @ direction
    if length_sqr == 0.0:
        fraction = np.zeros_like(x)
    else:
        fraction = np.clip(
            ((x - start[0]) * direction[0] + (y - start[1]) * direction[1])
            / length_sqr,
            0.0,
            1.0,
        )
    return np.hypot(
        x - start[0] - fraction * direction[0],
        y - start[1] - fraction * direction[1],
    )


def _cross_section_value(r, z, width=WIDTH, depth=DEPTH, height=CAP_HEIGHT):
    """Shape-factor-2 cross section: below 1 inside, above 1 outside."""
    semi_axis = np.where(z >= 0.0, height, depth)
    return (r / (width / 2.0)) ** 2 + (z / semi_axis) ** 2


def _count_mismatches(mask, value, band=1e-3):
    """Count voxels classified wrongly away from the surface."""
    clear = np.abs(value - 1.0) > band
    return int(np.count_nonzero((mask.astype(bool) != (value < 1.0)) & clear))


def _step_case(ratio):
    """Two collinear vectors; the second is ``ratio`` times the first."""
    points = [(0.0, 0.0), (3e-4, 0.0), (6e-4, 0.0)]
    dimensions = (
        [WIDTH, ratio * WIDTH],
        [DEPTH, ratio * DEPTH],
        [CAP_HEIGHT, ratio * CAP_HEIGHT],
    )
    lower = (-2e-4, -2e-4, CAP_Z_RANGE[0] * 1.4)
    upper = (8e-4, 2e-4, CAP_Z_RANGE[1] * 1.4)
    return points, dimensions, lower, upper


def _step_mask(ratio, boundary_tracking=False):
    points, dimensions, lower, upper = _step_case(ratio)
    vectors = _cap_vectors(points)
    melt_pool = _cap_step_pool(vectors, *dimensions)
    return _cap_mask(
        vectors,
        melt_pool,
        lower,
        upper,
        assign_phases=False,
        boundary_tracking=boundary_tracking,
    )


def _step_values(ratio, x, y, z):
    """Cross-section values of the two vectors of a step case."""
    points, (widths, depths, heights), _, _ = _step_case(ratio)
    return [
        _cross_section_value(
            _segment_distance(x, y, points[i], points[i + 1]),
            z,
            widths[i],
            depths[i],
            heights[i],
        )
        for i in range(2)
    ]


class TestEndCaps:
    def test_end_caps_require_chain_phases(self):
        with pytest.raises(ValueError, match="chain_phases"):
            MeltPool(
                *[np.array([[WIDTH, 0.0, 0.0]])] * 3,
                WIDTH,
                DEPTH,
                CAP_HEIGHT,
                2.0,
                2.0,
                2.0,
                False,
                end_caps=True,
            )

    def test_flag_off_matches_reference(self):
        """Mask from the kernel before end caps existed."""
        points = [(0, 0), (6e-4, 0), (6e-4, 5e-4), (2e-4, 9e-4)]
        vectors = _cap_vectors(points) + _cap_vectors(
            [(-2e-4, 3e-4), (3e-4, 3e-4)]
        )
        mask, _, _ = _cap_mask(
            vectors,
            _cap_random_pool(),
            (-4e-4, -2e-4, CAP_Z_RANGE[0]),
            (9e-4, 1.1e-3, CAP_Z_RANGE[1]),
            seed=7,
        )
        reference = np.load(DATA / "caps_off_reference.npz")["mask"]
        np.testing.assert_array_equal(mask, reference)

    def test_single_vector_is_capsule(self):
        start, end = (0.0, 0.0), (4e-4, 0.0)
        mask, origin, shape = _cap_mask(
            _cap_vectors([start, end]),
            _cap_constant_pool(True),
            (-2e-4, -1.5e-4, CAP_Z_RANGE[0]),
            (6e-4, 1.5e-4, CAP_Z_RANGE[1]),
        )
        x, y, z = _cap_coordinates(origin, shape)
        value = _cross_section_value(_segment_distance(x, y, start, end), z)
        assert _count_mismatches(mask, value) == 0

    def test_bend_has_no_gap(self):
        points = [(0.0, 0.0), (4e-4, 0.0), (4e-4, 4e-4)]
        lower = (-2e-4, -2e-4, CAP_Z_RANGE[0])
        upper = (6e-4, 6e-4, CAP_Z_RANGE[1])
        capped, origin, shape = _cap_mask(
            _cap_vectors(points), _cap_constant_pool(True), lower, upper
        )
        x, y, z = _cap_coordinates(origin, shape)
        distance = np.minimum(
            _segment_distance(x, y, points[0], points[1]),
            _segment_distance(x, y, points[1], points[2]),
        )
        value = _cross_section_value(distance, z)
        assert _count_mismatches(capped, value) == 0

        abrupt, _, _ = _cap_mask(
            _cap_vectors(points), _cap_constant_pool(False), lower, upper
        )
        outer_wedge = (x > 4e-4) & (y < 0.0) & (value < 1.0 - 1e-3)
        assert np.count_nonzero(outer_wedge & (abrupt == 0)) > 0

    def test_spot_vector_is_disc(self):
        center = np.array([1e-4, 1e-4, 0.0])
        vector = PathVector(center, center.copy(), 0.0, 1e-4)
        vector.set_coordinate_frame()
        mask, origin, shape = _cap_mask(
            [vector],
            _cap_constant_pool(True),
            (-1e-4, -1e-4, CAP_Z_RANGE[0]),
            (3e-4, 3e-4, CAP_Z_RANGE[1]),
        )
        x, y, z = _cap_coordinates(origin, shape)
        distance = np.hypot(x - center[0], y - center[1])
        assert _count_mismatches(mask, _cross_section_value(distance, z)) == 0

    def test_streamed_equals_resident(self):
        # 300 back-and-forth vectors on one line: a large table, a small grid.
        points = [((i % 2) * 2e-3, 0.0) for i in range(301)]

        def run(memory_limit_mb):
            diagnostics = {}
            mask, _, _ = _cap_mask(
                _cap_vectors(points, speed=0.05),
                _cap_random_pool(end_caps=True),
                (-2e-4, -2e-4, -1e-5),
                (2.2e-3, 2e-4, 1e-5),
                seed=4,
                memory_limit_mb=memory_limit_mb,
                diagnostics=diagnostics,
            )
            return mask, diagnostics["spectral_table_batches"]

        resident, resident_batches = run(None)
        streamed, streamed_batches = run(1)
        assert resident_batches == 1
        assert streamed_batches > 1
        np.testing.assert_array_equal(resident, streamed)

    def test_window_holding_only_a_cap(self):
        start, end = (0.0, 0.0), (4e-4, 0.0)
        mask, origin, shape = _cap_mask(
            _cap_vectors([start, end]),
            _cap_constant_pool(True),
            (4.2e-4, -1.2e-4, CAP_Z_RANGE[0]),
            (5.2e-4, 1.2e-4, CAP_Z_RANGE[1]),
        )
        x, y, z = _cap_coordinates(origin, shape)
        value = _cross_section_value(_segment_distance(x, y, start, end), z)
        assert np.count_nonzero(value < 1.0 - 1e-3) > 0
        assert _count_mismatches(mask, value) == 0

    def test_corner_caps_coincide_with_random_phases(self):
        points = [(0.0, 0.0), (4e-4, 0.0), (4e-4, 4e-4)]
        vectors = _cap_vectors(points, speed=0.5, dwell=1e-3)
        melt_pool = _cap_random_pool(end_caps=True)
        mask, origin, shape = _cap_mask(
            vectors,
            melt_pool,
            (-2e-4, -2e-4, CAP_Z_RANGE[0]),
            (6e-4, 6e-4, CAP_Z_RANGE[1]),
            seed=9,
        )
        plan = prepare_spectral_history_plan(RESOLUTION, melt_pool, vectors)
        offsets, table = build_spectral_history_batch(plan, 0, len(vectors))
        width, depth, height = evaluate_spectral_table(
            1.0, 0, offsets, table, plan.sample_starts, plan.point_counts
        )
        x, y, z = _cap_coordinates(origin, shape)
        value = _cross_section_value(
            np.hypot(x - 4e-4, y), z, float(width), float(depth), float(height)
        )
        # Only the two caps at the corner reach the outer wedge.
        outer_wedge = (x > 4e-4) & (y < 0.0)
        assert (
            _count_mismatches(
                np.where(outer_wedge, mask, 0),
                np.where(outer_wedge, value, 2.0),
            )
            == 0
        )

    def test_split_track_keeps_boundary_codes(self):
        lower = (-2e-4, -1.5e-4, CAP_Z_RANGE[0])
        upper = (1.0e-3, 1.5e-4, CAP_Z_RANGE[1])

        def codes(points, end_caps):
            mask, _, _ = _cap_mask(
                _cap_vectors(points),
                _cap_constant_pool(end_caps),
                lower,
                upper,
                boundary_tracking=True,
            )
            return mask

        whole = [(0.0, 0.0), (8e-4, 0.0)]
        split = [(0.0, 0.0), (4e-4, 0.0), (8e-4, 0.0)]
        capped_whole = codes(whole, True)
        capped_split = codes(split, True)
        np.testing.assert_array_equal(capped_whole > 0, capped_split > 0)
        abrupt_changes = np.count_nonzero(
            codes(whole, False) != codes(split, False)
        )
        capped_changes = np.count_nonzero(capped_whole != capped_split)
        assert capped_changes <= abrupt_changes

    def test_bend_outer_wedge_keeps_boundary(self):
        points = [(0.0, 0.0), (4e-4, 0.0), (4e-4, 4e-4)]
        codes, origin, shape = _cap_mask(
            _cap_vectors(points),
            _cap_constant_pool(True),
            (-2e-4, -1.5e-4, CAP_Z_RANGE[0]),
            (1.0e-3, 1.5e-4, CAP_Z_RANGE[1]),
            boundary_tracking=True,
        )
        x, y, z = _cap_coordinates(origin, shape)
        outer_wedge = (x > 4e-4 + RESOLUTION) & (y < -RESOLUTION)
        # Exclude the apex plane, where the vertical bound clips the track.
        surface = (
            np.abs(_cross_section_value(np.hypot(x - 4e-4, y), z) - 1.0) < 0.02
        ) & (z < CAP_HEIGHT - RESOLUTION)
        selected = outer_wedge & surface
        assert np.count_nonzero(selected) > 0
        assert np.all(codes[selected] >= 2)

    def test_equal_dimension_chains_match_reference(self):
        """Masks and codes from the kernel before conditional start caps."""
        cases = {
            "split": [(0.0, 0.0), (2e-4, 0.0), (4e-4, 0.0), (6e-4, 0.0)]
            + [(8e-4, 0.0)],
            "zigzag": [(0.0, 0.0), (2e-4, 1e-4), (4e-4, -1e-4), (6e-4, 1e-4)]
            + [(8e-4, 0.0)],
            "bend": [(0.0, 0.0), (4e-4, 0.0), (4e-4, 2.5e-4)],
        }
        reference = np.load(DATA / "start_caps_reference.npz")
        for name, points in cases.items():
            n_vectors = len(points) - 1
            for boundary_tracking in (False, True):
                vectors = _cap_vectors(points)
                melt_pool = _cap_step_pool(
                    vectors,
                    [WIDTH] * n_vectors,
                    [DEPTH] * n_vectors,
                    [CAP_HEIGHT] * n_vectors,
                )
                mask, _, _ = _cap_mask(
                    vectors,
                    melt_pool,
                    (-2e-4, -3e-4, CAP_Z_RANGE[0]),
                    (1.0e-3, 3e-4, CAP_Z_RANGE[1]),
                    assign_phases=False,
                    boundary_tracking=boundary_tracking,
                )
                key = f"{name}_{int(boundary_tracking)}"
                np.testing.assert_array_equal(mask, reference[key], key)

    @pytest.mark.parametrize("ratio", [1.3, 1.0 / 1.3])
    def test_dimension_step_is_union_of_capsules(self, ratio):
        mask, origin, shape = _step_mask(ratio)
        x, y, z = _cap_coordinates(origin, shape)
        first, second = _step_values(ratio, x, y, z)
        assert _count_mismatches(mask, np.minimum(first, second)) == 0

    def test_start_cap_silent_behind_joint(self):
        codes, origin, shape = _step_mask(1.3, boundary_tracking=True)
        x, y, z = _cap_coordinates(origin, shape)
        first, second = _step_values(1.3, x, y, z)
        # Deep inside the first vector and inside the larger start cap.
        selected = (x < 3e-4 - 2 * RESOLUTION) & (first < 0.6) & (second < 1.0)
        assert np.count_nonzero(selected) > 0
        assert np.all(codes[selected] == 1)

    @pytest.mark.parametrize("ratio", [1.3, 1.0, 1.0 / 1.3])
    @pytest.mark.parametrize("boundary_tracking", [False, True])
    def test_batch_split_at_joint_equals_resident(
        self, ratio, boundary_tracking, monkeypatch
    ):
        resident, _, _ = _step_mask(ratio, boundary_tracking)

        plan_memory_execution = core.plan_memory_execution

        def split_at_joint(*args, **kwargs):
            plan = plan_memory_execution(*args, **kwargs)
            return dataclasses.replace(
                plan, mode="streamed", batches=[(0, 1), (1, 2)]
            )

        monkeypatch.setattr(core, "plan_memory_execution", split_at_joint)
        streamed, _, _ = _step_mask(ratio, boundary_tracking)
        np.testing.assert_array_equal(resident, streamed)
