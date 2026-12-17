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
"""
Test suite for raptor.gp module.

This module tests the Gaussian-process dimensions: the exact Matern-3/2
transition, the latent statistics, the width distribution, continuity along
chains, the table interpolation error, the kernel run on the tables, pinned
latent values, point probes and conditioning on a pore.
"""

import numpy as np
import pytest
from scipy import stats

from raptor.api import (
    _assign_melt_pool_properties,
    compute_melt_at_points,
    compute_porosity,
    condition_vacant,
    create_grid,
    create_melt_pool_from_gaussian_process,
)
from raptor.core import compute_melt_mask_grid
from raptor.gp import (
    create_gaussian_process,
    interpolation_deviation,
    matern32_transition,
    miss_threshold,
    resolve_table_spacing,
    sample_latent,
    table_error_bound,
)
from raptor.spatial import build_spatial_index
from raptor.spectral import (
    build_spectral_history_batch,
    evaluate_spectral_table,
    prepare_spectral_history_plan,
)
from raptor.structures import PathVector

WIDTH = {"mean": 1.457e-4, "cov": 0.109, "bounds": [8.31e-5, 2.269e-4]}
COMPONENTS = [(0.7, 1.0e-4), (0.3, 5.0e-4)]
RESOLUTION = 5.0e-6


def _melt_pool(chain_phases=False, end_caps=False, components=COMPONENTS):
    return create_melt_pool_from_gaussian_process(
        components,
        WIDTH,
        0.8,
        0.4,
        chain_phases=chain_phases,
        end_caps=end_caps,
    )


def _polyline(points, speed=1.0, dwell=0.0):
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


def _pairs(lags, n, seed):
    """Independent (z(0), z(lag)) pairs for each lag."""
    gaussian_process = create_gaussian_process(COMPONENTS, WIDTH, 0.8, 0.4)
    arc_lengths = np.tile(np.array([0.0, 1.0]), n)
    starts = np.tile(np.array([True, False]), n)
    rng = np.random.default_rng(seed)
    pairs = {}
    for lag in lags:
        latent = sample_latent(
            arc_lengths * lag,
            starts,
            gaussian_process.decay_rates,
            gaussian_process.weights,
            rng.standard_normal((2 * n, len(COMPONENTS), 2)),
        )
        pairs[lag] = latent.reshape(n, 2)
    return gaussian_process, pairs


class TestTransition:
    @pytest.mark.parametrize("decay_rate", [0.3, 1.7e4])
    def test_semigroup(self, decay_rate):
        a1, _ = matern32_transition(0.37 / decay_rate, decay_rate)
        a2, _ = matern32_transition(1.9 / decay_rate, decay_rate)
        a12, _ = matern32_transition(2.27 / decay_rate, decay_rate)
        scale = np.diag([1.0, 1.0 / decay_rate])
        np.testing.assert_allclose(
            scale @ (a1 @ a2) @ np.linalg.inv(scale),
            scale @ a12 @ np.linalg.inv(scale),
            atol=1e-12,
        )

    @pytest.mark.parametrize("delta", [0.0, 1e-3, 0.4, 3.0])
    def test_noise_keeps_stationary_covariance(self, delta):
        decay_rate = 2.0
        a, q = matern32_transition(delta, decay_rate)
        stationary = np.diag([1.0, decay_rate**2])
        np.testing.assert_allclose(
            q, stationary - a @ stationary @ a.T, atol=1e-12
        )

    def test_zero_step_repeats_state(self):
        gaussian_process = create_gaussian_process(COMPONENTS, WIDTH, 0.8, 0.4)
        latent = sample_latent(
            np.array([0.0, 1e-4, 1e-4, 2e-4]),
            np.array([True, False, False, False]),
            gaussian_process.decay_rates,
            gaussian_process.weights,
            np.random.default_rng(0).standard_normal((4, 2, 2)),
        )
        assert latent[1] == latent[2]


class TestLatent:
    def test_correlation_and_variance(self):
        lags = [0.25e-4, 0.5e-4, 1e-4, 2e-4, 4e-4]
        n = 40000
        gaussian_process, pairs = _pairs(lags, n, seed=1)
        for lag, pair in pairs.items():
            rho = gaussian_process.correlation(lag)
            estimate = np.mean(pair[:, 0] * pair[:, 1])
            assert abs(estimate - rho) < 3.0 * np.sqrt((1 + rho**2) / n)
            variance = np.mean(pair[:, 1] ** 2)
            assert abs(variance - 1.0) < 3.0 * np.sqrt(2.0 / n)

    def test_two_steps_match_one(self):
        # z(0), z(l/2), z(l): the end-to-end correlation is rho(l).
        gaussian_process = create_gaussian_process(COMPONENTS, WIDTH, 0.8, 0.4)
        n, lag = 40000, 3e-4
        latent = sample_latent(
            np.tile(np.array([0.0, 0.5, 1.0]) * lag, n),
            np.tile(np.array([True, False, False]), n),
            gaussian_process.decay_rates,
            gaussian_process.weights,
            np.random.default_rng(2).standard_normal((3 * n, 2, 2)),
        ).reshape(n, 3)
        rho = gaussian_process.correlation(lag)
        estimate = np.mean(latent[:, 0] * latent[:, 2])
        assert abs(estimate - rho) < 3.0 * np.sqrt((1 + rho**2) / n)


class TestWidthDistribution:
    def test_truncated_moments_match_request(self):
        gaussian_process = create_gaussian_process(COMPONENTS, WIDTH, 0.8, 0.4)
        lower, upper = gaussian_process.width_bounds
        location, scale = (
            gaussian_process.width_mean,
            gaussian_process.width_std,
        )
        mean, variance = stats.truncnorm.stats(
            (lower - location) / scale,
            (upper - location) / scale,
            loc=location,
            scale=scale,
            moments="mv",
        )
        np.testing.assert_allclose(mean, WIDTH["mean"], rtol=1e-10)
        np.testing.assert_allclose(
            np.sqrt(variance) / mean, WIDTH["cov"], rtol=1e-8
        )

    def test_widths_follow_distribution(self):
        gaussian_process = create_gaussian_process(COMPONENTS, WIDTH, 0.8, 0.4)
        widths = gaussian_process.widths(
            np.random.default_rng(3).standard_normal(100000)
        )
        lower, upper = gaussian_process.width_bounds
        location, scale = (
            gaussian_process.width_mean,
            gaussian_process.width_std,
        )
        reference = stats.truncnorm(
            (lower - location) / scale,
            (upper - location) / scale,
            loc=location,
            scale=scale,
        )
        assert stats.kstest(widths, reference.cdf).pvalue > 0.01
        assert widths.min() >= lower and widths.max() <= upper

    def test_tails_keep_precision(self):
        gaussian_process = create_gaussian_process(COMPONENTS, WIDTH, 0.8, 0.4)
        widths = gaussian_process.widths(np.array([-40.0, 0.0, 40.0]))
        lower, upper = gaussian_process.width_bounds
        assert widths[0] == lower and widths[2] == upper
        assert lower < widths[1] < upper

    def test_table_ratios(self):
        melt_pool = _melt_pool()
        vectors = _polyline([(0.0, 0.0), (1e-3, 0.0)])
        _assign_melt_pool_properties(vectors, melt_pool, 0, RESOLUTION)
        plan = prepare_spectral_history_plan(RESOLUTION, melt_pool, vectors)
        _, table = build_spectral_history_batch(plan, 0, 1)
        np.testing.assert_array_equal(
            table[:, 0], vectors[0].widths.astype(np.float32)
        )
        np.testing.assert_allclose(table[:, 1] / table[:, 0], 0.8, rtol=1e-6)
        np.testing.assert_allclose(table[:, 2] / table[:, 0], 0.4, rtol=1e-6)

    @pytest.mark.parametrize(
        "components, width, message",
        [
            ([(0.5, 1e-4)], WIDTH, "sum to one"),
            ([(1.0, -1e-4)], WIDTH, "positive"),
            (COMPONENTS, {"mean": 1e-4, "cov": 0.1}, "bounds"),
            (
                COMPONENTS,
                {"mean": 1e-4, "cov": 0.1, "bounds": [2e-4, 3e-4]},
                "lower < mean",
            ),
        ],
    )
    def test_rejects_bad_input(self, components, width, message):
        with pytest.raises(ValueError, match=message):
            create_gaussian_process(components, width, 0.8, 0.4)


class TestChains:
    SQUARE = [(0.0, 0.0), (1e-3, 0.0), (1e-3, 1e-3), (0.0, 1e-3)]

    @pytest.mark.parametrize("dwell", [0.0, 2e-3])
    def test_widths_continuous_at_joints(self, dwell):
        vectors = _polyline(self.SQUARE, dwell=dwell)
        _assign_melt_pool_properties(
            vectors, _melt_pool(chain_phases=True), 5, RESOLUTION
        )
        for previous, vector in zip(vectors[:-1], vectors[1:]):
            assert previous.widths[-1] == vector.widths[0]

    def test_dwell_does_not_change_widths(self):
        runs = []
        for dwell in (0.0, 2e-3):
            vectors = _polyline(self.SQUARE, dwell=dwell)
            _assign_melt_pool_properties(
                vectors, _melt_pool(chain_phases=True), 5, RESOLUTION
            )
            runs.append(np.concatenate([v.widths for v in vectors]))
        np.testing.assert_array_equal(runs[0], runs[1])

    def test_vectors_independent_without_chain_phases(self):
        vectors = _polyline(self.SQUARE)
        _assign_melt_pool_properties(vectors, _melt_pool(), 5, RESOLUTION)
        jumps = [
            abs(previous.widths[-1] - vector.widths[0])
            for previous, vector in zip(vectors[:-1], vectors[1:])
        ]
        assert max(jumps) > 0.0

    def test_seed_reproduces(self):
        widths = []
        for _ in range(2):
            vectors = _polyline(self.SQUARE)
            _assign_melt_pool_properties(vectors, _melt_pool(), 9, RESOLUTION)
            widths.append(np.concatenate([v.widths for v in vectors]))
        np.testing.assert_array_equal(widths[0], widths[1])


class TestTable:
    def test_spacing_meets_error_budget(self):
        gaussian_process = create_gaussian_process(COMPONENTS, WIDTH, 0.8, 0.4)
        spacing = resolve_table_spacing(gaussian_process, RESOLUTION, 0.25)
        assert spacing <= RESOLUTION
        assert table_error_bound(gaussian_process, spacing) <= (
            0.25 * RESOLUTION * (1 + 1e-12)
        )
        # For small spacing the midpoint deviation grows as spacing^(3/2).
        ratio = interpolation_deviation(
            gaussian_process, 4e-7
        ) / interpolation_deviation(gaussian_process, 1e-7)
        assert abs(ratio - 8.0) < 0.1

    def test_interpolation_error_within_bound(self):
        gaussian_process = create_gaussian_process(COMPONENTS, WIDTH, 0.8, 0.4)
        spacing = resolve_table_spacing(gaussian_process, RESOLUTION, 0.25)
        refine, n_coarse = 16, 20000
        fine = np.arange((n_coarse - 1) * refine + 1) * spacing / refine
        starts = np.zeros(fine.size, dtype=np.bool_)
        starts[0] = True
        latent = sample_latent(
            fine,
            starts,
            gaussian_process.decay_rates,
            gaussian_process.weights,
            np.random.default_rng(4).standard_normal((fine.size, 2, 2)),
        )
        widths = gaussian_process.widths(latent)
        interpolated = np.interp(fine, fine[::refine], widths[::refine])
        error = np.max(np.abs(interpolated - widths))
        assert error <= table_error_bound(gaussian_process, spacing)


def _mask(vectors, melt_pool, lower, upper, seed, memory_limit_mb=None):
    _assign_melt_pool_properties(vectors, melt_pool, seed, RESOLUTION)
    lower = np.asarray(lower, dtype=np.float64)
    shape = tuple(
        int(n)
        for n in np.floor((np.asarray(upper) - lower) / RESOLUTION + 0.5) + 1
    )
    active, _, tile_size, offsets, indices = build_spatial_index(
        lower, shape, RESOLUTION, vectors
    )
    diagnostics = {}
    mask = compute_melt_mask_grid(
        lower,
        shape,
        RESOLUTION,
        melt_pool,
        active,
        tile_size=tile_size,
        candidate_offsets=offsets,
        candidate_indices=indices,
        boundary_tracking=False,
        memory_limit_mb=memory_limit_mb,
        diagnostics=diagnostics,
    )
    return mask.reshape(shape), diagnostics


class TestKernel:
    def test_cross_section_matches_widths(self):
        # One long vector: the melted half-width at each x is W(s)/2 to
        # within a voxel and the table error.
        vectors = _polyline([(0.0, 0.0), (1e-3, 0.0)])
        melt_pool = _melt_pool()
        mask, _ = _mask(
            vectors, melt_pool, (0, -1.5e-4, 0), (1e-3, 1.5e-4, 0), 7
        )
        x = np.arange(mask.shape[0]) * RESOLUTION
        widths = np.interp(
            x,
            np.linspace(0.0, 1e-3, vectors[0].widths.size),
            vectors[0].widths,
        )
        y = (np.arange(mask.shape[1]) - (mask.shape[1] - 1) / 2) * RESOLUTION
        melted = mask[:, :, 0] > 0
        half_width = np.array([np.abs(y[row]).max() for row in melted])
        assert np.all(np.abs(half_width - widths / 2) <= RESOLUTION)

    def test_streamed_equals_resident(self):
        points = [((i % 2) * 2e-3, 0.0) for i in range(301)]

        def run(memory_limit_mb):
            mask, diagnostics = _mask(
                _polyline(points, speed=0.05),
                _melt_pool(chain_phases=True, end_caps=True),
                (-2e-4, -2e-4, -1e-5),
                (2.2e-3, 2e-4, 1e-5),
                seed=4,
                memory_limit_mb=memory_limit_mb,
            )
            return mask, diagnostics["spectral_table_batches"]

        resident, resident_batches = run(None)
        streamed, streamed_batches = run(3)
        assert resident_batches == 1
        assert streamed_batches > 1
        np.testing.assert_array_equal(resident, streamed)

    def test_compute_porosity_runs(self):
        grid = create_grid(
            RESOLUTION, bound_box=np.array([[0, -1e-4, -1e-4], [1e-3, 1e-4, 0]])
        )
        vectors = _polyline([(0.0, 0.0), (1e-3, 0.0)])
        porosity = compute_porosity(grid, vectors, _melt_pool(), random_seed=1)
        assert porosity.shape == grid.shape
        assert (porosity > 0).any() and (porosity == 0).any()


class TestPins:
    def test_latent_passes_through_pins(self):
        vectors = _polyline(TestChains.SQUARE)
        melt_pool = _melt_pool(chain_phases=True)
        pins = [(0, 0.3, 1.5), (1, 0.0, -0.4), (2, 0.71, 2.0)]
        _assign_melt_pool_properties(
            vectors, melt_pool, 1, RESOLUTION, pins=pins
        )
        spacing = resolve_table_spacing(
            melt_pool.gaussian_process, RESOLUTION, 0.25
        )
        for index, fraction, value in pins:
            vector = vectors[index]
            nodes = np.linspace(0.0, 1.0, vector.latent.size)
            if np.any(nodes == fraction):
                assert vector.latent[nodes == fraction][0] == pytest.approx(
                    value, abs=1e-9
                )
            # between nodes: within the interpolation deviation
            interpolated = np.interp(fraction, nodes, vector.latent)
            assert abs(interpolated - value) < 6.0 * interpolation_deviation(
                melt_pool.gaussian_process, spacing
            )
        # the joint pin fixes both sides of the joint
        assert vectors[0].latent[-1] == pytest.approx(-0.4, abs=1e-9)

    def test_conditional_mean_and_variance(self):
        melt_pool = _melt_pool()
        gaussian_process = melt_pool.gaussian_process
        n, value = 3000, 1.2
        samples = []
        for seed in range(n):
            vectors = _polyline([(0.0, 0.0), (1e-3, 0.0)])
            _assign_melt_pool_properties(
                vectors, melt_pool, seed, RESOLUTION, pins=[(0, 0.5, value)]
            )
            samples.append(vectors[0].latent)
        samples = np.array(samples)
        nodes = np.linspace(0.0, 1e-3, samples.shape[1])
        for offset in (2e-5, 6e-5, 2e-4):
            k = int(np.argmin(np.abs(nodes - (5e-4 + offset))))
            rho = gaussian_process.correlation(nodes[k] - 5e-4)
            mean, variance = rho * value, 1.0 - rho**2
            assert abs(samples[:, k].mean() - mean) < 3.0 * np.sqrt(
                variance / n
            )
            assert abs(samples[:, k].var() - variance) < 3.0 * variance * (
                np.sqrt(2.0 / n)
            )

    def test_pins_need_gaussian_process(self):
        from raptor.api import create_melt_pool_from_spectra

        spectrum = np.array([[2e-4, 0.0, 0.0]])
        melt_pool = create_melt_pool_from_spectra(
            {k: (spectrum, 1.0, 2.0) for k in ("width", "depth", "height")},
            True,
        )
        with pytest.raises(ValueError, match="Gaussian-process"):
            _assign_melt_pool_properties(
                _polyline([(0, 0), (1e-3, 0)]), melt_pool, 0, pins=[(0, 0.5, 0)]
            )


def _grid_points(lower, upper):
    lower = np.asarray(lower, dtype=np.float64)
    shape = tuple(
        int(n)
        for n in np.floor((np.asarray(upper) - lower) / RESOLUTION + 0.5) + 1
    )
    axes = [lower[k] + RESOLUTION * np.arange(shape[k]) for k in range(3)]
    return np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3), shape


class TestPoints:
    @pytest.mark.parametrize("chain", [False, True])
    def test_points_match_grid(self, chain):
        # A square with caps (chain) or a hatch pair (no chain).
        if chain:
            points = TestChains.SQUARE
        else:
            points = [(0.0, 0.0), (6e-4, 0.0)]
        vectors = _polyline(points)
        melt_pool = _melt_pool(chain_phases=chain, end_caps=chain)
        lower, upper = (-1.5e-4, -1.5e-4, -1.2e-4), (1.15e-3, 1.15e-3, 6e-5)
        if not chain:
            upper = (7.5e-4, 1.5e-4, 6e-5)
        mask, _ = _mask(vectors, melt_pool, lower, upper, 3)
        nodes, shape = _grid_points(lower, upper)
        # every node within a voxel of a melt surface, plus a random sample
        expected = (mask > 0).reshape(-1)
        rng = np.random.default_rng(0)
        edge = np.zeros(mask.shape, dtype=np.bool_)
        for axis in range(3):
            edge |= np.diff(mask > 0, axis=axis, prepend=False)
        pick = np.flatnonzero(edge.reshape(-1))
        pick = np.union1d(
            rng.choice(pick, min(pick.size, 6000), replace=False),
            rng.choice(nodes.shape[0], 4000, replace=False),
        )
        melted = compute_melt_at_points(
            nodes[pick], _polyline(points), melt_pool, RESOLUTION, 3
        )
        np.testing.assert_array_equal(melted, expected[pick])

    def test_requires_gaussian_process(self):
        from raptor.api import create_melt_pool_from_spectra

        spectrum = np.array([[2e-4, 0.0, 0.0]])
        melt_pool = create_melt_pool_from_spectra(
            {k: (spectrum, 1.0, 2.0) for k in ("width", "depth", "height")},
            True,
        )
        with pytest.raises(ValueError, match="Gaussian-process"):
            compute_melt_at_points(
                np.zeros((1, 3)),
                _polyline([(0, 0), (1e-3, 0)]),
                melt_pool,
                5e-6,
            )


def _two_tracks():
    """Two parallel tracks 140 um apart on one plane."""
    a = _polyline([(0.0, -7e-5), (1e-3, -7e-5)])
    b = _polyline([(0.0, 7e-5), (1e-3, 7e-5)])
    return a + b


class TestConditionVacant:
    @pytest.mark.parametrize("shape", [1.0, 2.0, 1.5])
    def test_threshold(self, shape):
        melt_pool = create_melt_pool_from_gaussian_process(
            COMPONENTS, WIDTH, 0.8, 0.4, depth_shape=shape, height_shape=shape
        )
        for y, z in ((7e-5, -2e-5), (3e-5, 1e-5), (0.0, -5e-5)):
            w = miss_threshold(y, z, melt_pool)
            r = 0.8 if z < 0 else 0.4
            value = (2 * y / w) ** 2 + (abs(z) / (r * w)) ** shape
            assert value == pytest.approx(1.0, abs=1e-9)

    @pytest.mark.parametrize("chain", [False, True])
    def test_point_never_melted(self, chain):
        if chain:
            vectors = _polyline(TestChains.SQUARE)
            point = np.array([1e-3 + 6e-5, 5e-4, -2e-5])  # beside one side
        else:
            vectors = _two_tracks()
            point = np.array([5e-4, 0.0, -2e-5])
        melt_pool = _melt_pool(chain_phases=chain, end_caps=chain)
        for seed in range(200):
            pins = condition_vacant(point, vectors, melt_pool, RESOLUTION, seed)
            assert pins
            melted = compute_melt_at_points(
                point[None], vectors, melt_pool, RESOLUTION, seed, pins=pins
            )
            assert not melted[0]

    def test_grid_node_unmelted(self):
        vectors = _two_tracks()
        melt_pool = _melt_pool()
        point = np.array([5e-4, 0.0, -2e-5])
        grid = create_grid(
            RESOLUTION, bound_box=np.array([[0, -2e-4, -1e-4], [1e-3, 2e-4, 0]])
        )
        index = tuple(
            int(round(k)) for k in (point - grid.origin) / grid.resolution
        )
        for seed in range(20):
            pins = condition_vacant(point, vectors, melt_pool, RESOLUTION, seed)
            field = compute_porosity(
                grid,
                vectors,
                melt_pool,
                random_seed=seed,
                boundary_tracking=False,
                pins=pins,
            )
            assert field[index] == 0

    def test_matches_rejection(self):
        # P(y unmelted | x0 unmelted), by conditioning and by rejection.
        vectors = _two_tracks()
        melt_pool = _melt_pool()
        x0 = np.array([5e-4, 0.0, -2e-5])
        y = np.array([5.3e-4, 5e-6, -2e-5])
        both = np.array([x0, y])
        n = 6000
        kept = hits = 0
        for seed in range(n):
            melted = compute_melt_at_points(
                both, vectors, melt_pool, RESOLUTION, seed
            )
            if not melted[0]:
                kept += 1
                hits += not melted[1]
        p_reject = hits / kept
        m = 3000
        p_condition = 0
        for seed in range(m):
            pins = condition_vacant(
                x0, vectors, melt_pool, RESOLUTION, n + seed
            )
            melted = compute_melt_at_points(
                both, vectors, melt_pool, RESOLUTION, n + seed, pins=pins
            )
            assert not melted[0]
            p_condition += not melted[1]
        p_condition /= m
        se = np.sqrt(
            p_reject * (1 - p_reject) / kept
            + p_condition * (1 - p_condition) / m
        )
        assert abs(p_condition - p_reject) < 3.0 * se
