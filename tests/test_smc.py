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
Test suite for raptor.smc module.

This module tests pore-volume sampling: the width table and melt test
against the kernel, the prior on the table nodes, the vacancy estimate and
the survival of pore volume against direct sampling.
"""

import contextlib
import io

import numpy as np
import pytest
from numba import njit, prange
from scipy import ndimage

from raptor import smc
from raptor.api import (
    _assign_melt_pool_properties,
    compute_porosity,
    create_grid,
    create_melt_pool_from_gaussian_process,
)
from raptor.structures import PathVector

WIDTH = {"mean": 1.457e-4, "cov": 0.109, "bounds": [8.31e-5, 2.269e-4]}
BOX = np.array([[-1.5e-4, -1.5e-4, -6.0e-5], [1.5e-4, 1.5e-4, 6.0e-5]])


def _melt_pool(chain_phases=False, end_caps=False):
    return create_melt_pool_from_gaussian_process(
        [(0.7, 5.0e-5), (0.3, 3.0e-4)],
        WIDTH,
        0.8,
        0.4,
        chain_phases=chain_phases,
        end_caps=end_caps,
    )


def _cross_hatch(hatch=1.25e-4):
    """Two layers of five tracks, the second rotated 90 degrees."""
    vectors = []
    time = 0.0
    for z, along_x in ((0.0, True), (6.0e-5, False)):
        for k in range(5):
            offset = (k - 2) * hatch
            if along_x:
                start, end = [-6.0e-4, offset, z], [6.0e-4, offset, z]
            else:
                start, end = [offset, -6.0e-4, z], [offset, 6.0e-4, z]
            vectors.append(
                PathVector(np.array(start), np.array(end), time, time + 1.0)
            )
            time += 1.0
    for vector in vectors:
        vector.set_coordinate_frame()
    return vectors


def _serpentine():
    """One chain of short legs, then the same one layer up."""
    vectors = []
    time = 0.0
    for z in (0.0, 6.0e-5):
        points = [
            (-3.0e-4, -1.2e-4),
            (1.0e-4, -1.2e-4),
            (1.0e-4, 0.0),
            (-1.0e-4, 0.0),
            (-1.0e-4, 1.2e-4),
            (3.0e-4, 1.2e-4),
        ]
        for start, end in zip(points[:-1], points[1:]):
            start = np.array([*start, z])
            end = np.array([*end, z])
            duration = np.linalg.norm(end - start) / 1.0
            vectors.append(PathVector(start, end, time, time + duration))
            time += duration
        time += 1.0
    for vector in vectors:
        vector.set_coordinate_frame()
    return vectors


@njit
def _prior(latent, arcs, segments, decay_rates, weights):
    """Exact prior draw on the node arc lengths (np.random stream)."""
    latent[:] = 0.0
    for k in range(decay_rates.shape[0]):
        lam = decay_rates[k]
        value, slope = 0.0, 0.0
        for i in range(arcs.shape[0]):
            n0 = np.random.standard_normal()
            n1 = np.random.standard_normal()
            if i == 0 or segments[i] != segments[i - 1]:
                value, slope = n0, lam * n1
            elif arcs[i] > arcs[i - 1]:
                f00, f01, f10, f11, q00, q01, q11 = smc._transition(
                    lam, arcs[i] - arcs[i - 1]
                )
                l00 = np.sqrt(max(q00, 0.0))
                l10 = q01 / l00 if l00 > 0.0 else 0.0
                l11 = np.sqrt(max(q11 - l10 * l10, 0.0))
                value, slope = (
                    f00 * value + f01 * slope + l00 * n0,
                    f10 * value + f11 * slope + l10 * n0 + l11 * n1,
                )
            latent[i] += np.sqrt(weights[k]) * value


@njit
def _dense_field(latent, n_components):
    """A field holding every node, with values only (for melt tests)."""
    n = latent.shape[0]
    F = smc._field(n, n_components, np.arange(n).astype(np.int32))
    F[0][:] = np.arange(n)
    F[1][:] = latent
    F[2][:] = 0.0
    F[3][:] = np.nan
    F[5][0] = n
    return F


@njit(parallel=True)
def _melted_grid(latent, L, M, D, V, R, offsets, vectors, S):
    n = D[0] * D[1] * D[2]
    melted = np.empty(n, dtype=np.bool_)
    chunks = 64
    for c in prange(chunks):
        F = _dense_field(latent, L[2].shape[0])
        for flat in range(c, n, chunks):
            melted[flat] = smc._voxel_melted(
                flat, F, F, F, 0, 1.0, 0.0, L, M, D, V, R, offsets, vectors, S
            )
    return melted


def _scan(grid, path_vectors, melt_pool):
    return smc._Scan(grid, path_vectors, melt_pool, 0.25)


def _melted(scan, latent):
    return _melted_grid(latent, scan.L, scan.M, *scan.geometry())


@njit
def _widths(latent, M):
    table = np.empty((latent.shape[0], 3), dtype=np.float32)
    for i in range(latent.shape[0]):
        table[i, 0], table[i, 1], table[i, 2] = smc._node(latent[i], M)
    return table


class TestWidthTable:
    def test_matches_gaussian_process_widths(self):
        melt_pool = _melt_pool()
        grid = create_grid(1.0e-5, bound_box=BOX)
        scan = _scan(grid, _cross_hatch(), melt_pool)
        latent = np.concatenate(
            [
                np.linspace(-9.0, 9.0, 20001),
                np.random.default_rng(0).standard_normal(100000),
            ]
        )
        table = _widths(latent, scan.M)
        gp = melt_pool.gaussian_process
        widths = gp.widths(latent)
        assert np.array_equal(table[:, 0], widths.astype(np.float32))
        assert np.array_equal(
            table[:, 1], (gp.depth_ratio * widths).astype(np.float32)
        )


class TestMelt:
    @pytest.mark.parametrize(
        "vectors, chain_phases, end_caps",
        [
            (_cross_hatch, False, False),
            (_serpentine, True, True),
            (_serpentine, True, False),
        ],
    )
    def test_matches_kernel(self, vectors, chain_phases, end_caps):
        melt_pool = _melt_pool(chain_phases, end_caps)
        path_vectors = vectors()
        grid = create_grid(5.0e-6, bound_box=BOX)
        scan = _scan(grid, path_vectors, melt_pool)
        unmelted = 0
        for seed in range(6):
            with contextlib.redirect_stdout(io.StringIO()):
                phases = compute_porosity(
                    grid,
                    path_vectors,
                    melt_pool,
                    random_seed=seed,
                    boundary_tracking=False,
                )
            _assign_melt_pool_properties(
                path_vectors, melt_pool, seed, grid.resolution
            )
            latent = np.concatenate([v.latent for v in path_vectors])
            melted = _melted(scan, latent[scan.nodes])
            assert np.array_equal(melted, phases.ravel() == 1)
            unmelted += int(np.sum(phases == 0))
        assert unmelted > 0


class TestPrior:
    def test_correlation_across_gaps_and_chains(self):
        arcs = np.array([0.0, 2.0e-5, 1.0e-4, 1.0e-4, 0.0])
        segments = np.array([0, 0, 0, 0, 1])
        decay = np.sqrt(3.0) / np.array([5.0e-5, 3.0e-4])
        weights = np.array([0.7, 0.3])
        n = 40000
        draws = np.empty((n, arcs.size))
        np.random.seed(1)
        for i in range(n):
            _prior(draws[i], arcs, segments, decay, weights)
        observed = np.corrcoef(draws.T)
        x = decay[None, :] * np.array([2.0e-5, 1.0e-4, 8.0e-5])[:, None]
        expected = np.sum(weights * (1.0 + x) * np.exp(-x), axis=1)
        assert np.allclose(np.var(draws, axis=0), 1.0, atol=0.03)
        assert np.allclose(
            [observed[0, 1], observed[0, 2], observed[1, 2]],
            expected,
            atol=0.02,
        )
        assert np.array_equal(draws[:, 2], draws[:, 3])
        assert abs(observed[0, 4]) < 0.02


# Two chains: one with a gap and two nodes at the same arc length (a joint),
# one short.
LAZY_ARCS = np.array([0.0, 2.0e-5, 1.0e-4, 1.0e-4, 1.6e-4, 0.0, 5.0e-5])
LAZY_SEGMENTS = np.array([0, 0, 0, 0, 0, 1, 1])
LAZY_DECAY = np.sqrt(3.0) / np.array([5.0e-5, 3.0e-4])
LAZY_WEIGHTS = np.array([0.7, 0.3])
LAZY_FIRST, LAZY_STOP = np.array([0, 5]), np.array([5, 7])


@njit
def _lazy_draws(n, L, seed):
    """Each draw reveals every node in a random order."""
    np.random.seed(seed)
    m = L[0].shape[0]
    values = np.empty((n, m))
    slopes = np.empty((n, m))
    for t in range(n):
        field = smc._field(m, L[2].shape[0], np.full(m, -1, np.int32))
        for i in np.random.permutation(m):
            smc._reveal(field, i, L)
        for q in range(m):
            values[t, field[0][q]] = field[1][q]
            slopes[t, field[0][q]] = field[2][q, 1]
    return values, slopes


@njit
def _lazy_proposals(n, a, b, L, M, seed):
    """pCN proposals a Z + b X revealed in random order; Z partly held."""
    np.random.seed(seed)
    m = L[0].shape[0]
    values = np.empty((n, m))
    for t in range(n):
        Z = smc._field(m, L[2].shape[0], np.full(m, -1, np.int32))
        smc._reveal(Z, 4, L)
        smc._reveal(Z, 1, L)
        X = smc._field(m, L[2].shape[0], np.full(m, -1, np.int32))
        P = smc._field(m, L[2].shape[0], np.full(m, -1, np.int32))
        for i in np.random.permutation(m):
            smc._width(i, P, Z, X, 1, a, b, L, M)
        for q in range(m):
            values[t, P[0][q]] = P[1][q]
    return values


def _kernel_correlation(values):
    expected = np.zeros((values.shape[1], values.shape[1]))
    for i in range(values.shape[1]):
        for j in range(values.shape[1]):
            if LAZY_SEGMENTS[i] == LAZY_SEGMENTS[j]:
                x = LAZY_DECAY * abs(LAZY_ARCS[i] - LAZY_ARCS[j])
                expected[i, j] = np.sum(LAZY_WEIGHTS * (1.0 + x) * np.exp(-x))
    return expected


class TestLazy:
    L = (
        LAZY_ARCS,
        LAZY_SEGMENTS,
        LAZY_DECAY,
        LAZY_WEIGHTS,
        LAZY_FIRST,
        LAZY_STOP,
    )

    def test_reveals_in_any_order_match_the_prior(self):
        values, slopes = _lazy_draws(40000, self.L, 2)
        assert np.allclose(np.var(values, axis=0), 1.0, atol=0.03)
        assert np.allclose(
            np.corrcoef(values.T), _kernel_correlation(values), atol=0.02
        )
        assert np.array_equal(values[:, 2], values[:, 3])
        assert np.allclose(
            np.var(slopes, axis=0), LAZY_DECAY[0] ** 2, rtol=0.03
        )

    def test_proposal_matches_the_prior(self):
        M = _scan(
            create_grid(1.0e-5, bound_box=BOX), _cross_hatch(), _melt_pool()
        ).M
        values = _lazy_proposals(40000, np.sqrt(0.75), 0.5, self.L, M, 3)
        assert np.allclose(np.var(values, axis=0), 1.0, atol=0.03)
        assert np.allclose(
            np.corrcoef(values.T), _kernel_correlation(values), atol=0.02
        )


def _direct(scan, region, n):
    """Unmelted frequency of each voxel; pore volumes and region voxels."""
    latent = np.empty(scan.arcs.size)
    volumes, weights = [], []
    frequency = np.zeros(tuple(scan.D))
    for seed in range(n):
        np.random.seed(10_000 + seed)
        _prior(latent, *scan.L[:4])
        vacant = ~_melted(scan, latent).reshape(tuple(scan.D))
        frequency += vacant
        labels, count = ndimage.label(vacant)
        if count:
            volumes.append(np.bincount(labels.ravel())[1:])
            weights.append(np.bincount(labels[region], minlength=count + 1)[1:])
    frequency /= n
    return frequency, np.concatenate(volumes), np.concatenate(weights)


@pytest.fixture(scope="module")
def direct():
    melt_pool = _melt_pool()
    path_vectors = _cross_hatch()
    grid = create_grid(1.0e-5, bound_box=BOX)
    scan = _scan(grid, path_vectors, melt_pool)
    region = np.zeros(grid.shape, dtype=np.bool_)
    region[4:-4, 4:-4, 2:-2] = True
    frequency, volumes, weights = _direct(scan, region, 3000)
    # An anchor density close to v, with a floor so every region voxel can
    # be drawn.
    density = np.where(region, frequency + 1.0e-3, 0.0)
    inputs = (grid, path_vectors, melt_pool, density)
    return inputs, frequency[region].sum(), volumes, weights


@pytest.fixture(scope="module")
def case(direct):
    inputs, mean, volumes, weights = direct
    result = smc.compute_pore_volume_survival(
        *inputs,
        n_particles=1000,
        moves=5,
        max_levels=6,
        random_seed=3,
    )
    return result, mean, volumes, weights


class TestSurvival:
    def test_expected_unmelted_voxels(self, case):
        result, mean, _, _ = case
        assert result.expected_unmelted_voxels == pytest.approx(mean, rel=0.05)

    def test_anchors_stay_unmelted_in_region(self, case):
        result, _, _, _ = case
        for volumes in result.volumes:
            assert np.all(volumes > 0)
        for level, volumes in zip(result.levels, result.volumes):
            assert np.all(volumes > level)

    @pytest.mark.parametrize("voxels", [10, 40, 100, 200])
    def test_survival_matches_direct_sampling(self, case, voxels):
        result, _, volumes, weights = case
        direct = weights[volumes > voxels].sum() / weights.sum()
        assert direct > 0.01
        assert result.survival_at(voxels) == pytest.approx(direct, rel=0.15)
