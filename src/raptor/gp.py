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
"""Gaussian-process melt-pool dimensions along arc length.

In this mode the width along each chain is a transformed Gaussian process:

    z(s) = sum_k sqrt(a_k) z_k(s),    W(s) = F_W^{-1}(Phi(z(s)))

where each z_k is a unit-variance Matern-3/2 process with correlation length
xi_k, F_W is a truncated normal width distribution, and depth and height are
fixed ratios of the width. Every component is Markov in the state (z_k,
dz_k/ds), so the latent is sampled exactly on any arc-length grid. Chains are
independent; with ``chain_phases`` a chain carries one latent across its
vectors, otherwise every vector carries its own.

Each vector receives its widths on a uniform grid in time fraction 0 to 1.
The packed table the kernel reads is built from these samples, so the kernel
itself is unchanged.
"""

from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import numpy as np
from numba import njit
from scipy.optimize import fsolve
from scipy.special import ndtr, ndtri
from scipy.stats import truncnorm

from .chains import chain_indices

SQRT3 = np.sqrt(3.0)
# Interpolation errors are bounded at this many standard deviations.
TABLE_ERROR_DEVIATIONS = 6.0


@dataclass(frozen=True)
class GaussianProcess:
    """Latent kernel, width distribution and dimension ratios.

    Attributes:
        weights: variance fraction of each Matern-3/2 component; sums to one
        correlation_lengths: correlation length xi_k (m) of each component
        width_mean, width_std: parameters of the normal before truncation
            (m), solved so the truncated width has the requested mean and
            coefficient of variation
        width_bounds: truncation interval of the width (m)
        depth_ratio, height_ratio: depth and height as fractions of width
        table_spacing: largest arc-length spacing of the width table (m);
            None derives it from the spectral error budget
    """

    weights: np.ndarray
    correlation_lengths: np.ndarray
    width_mean: float
    width_std: float
    width_bounds: Tuple[float, float]
    depth_ratio: float
    height_ratio: float
    table_spacing: Optional[float] = None

    @property
    def decay_rates(self) -> np.ndarray:
        return SQRT3 / self.correlation_lengths

    def correlation(self, distance: np.ndarray) -> np.ndarray:
        """Return the latent correlation rho(|s - s'|)."""
        r = np.abs(np.asarray(distance, dtype=np.float64))[..., None]
        x = self.decay_rates * r
        return np.sum(self.weights * (1.0 + x) * np.exp(-x), axis=-1)

    def widths(self, latent: np.ndarray) -> np.ndarray:
        """Map latent values to widths, W = F_W^{-1}(Phi(z))."""
        return truncated_normal_ppf(
            latent,
            self.width_mean,
            self.width_std,
            self.width_bounds,
        )


def truncated_normal_ppf(
    latent: np.ndarray,
    mean: float,
    std: float,
    bounds: Tuple[float, float],
) -> np.ndarray:
    """Return F^{-1}(Phi(z)) for a truncated normal F.

    The upper half is evaluated through complements so that both tails keep
    full precision.
    """
    latent = np.asarray(latent, dtype=np.float64)
    alpha = (bounds[0] - mean) / std
    beta = (bounds[1] - mean) / std
    mass = ndtr(beta) - ndtr(alpha)
    standard = np.empty_like(latent)
    lower = latent <= 0.0
    standard[lower] = ndtri(ndtr(alpha) + ndtr(latent[lower]) * mass)
    standard[~lower] = -ndtri(ndtr(-beta) + ndtr(-latent[~lower]) * mass)
    return np.clip(mean + std * standard, bounds[0], bounds[1])


def solve_truncated_normal(
    mean: float, std: float, bounds: Tuple[float, float]
) -> Tuple[float, float]:
    """Return normal parameters whose truncation has ``mean`` and ``std``."""

    def residual(parameters):
        location, log_scale = parameters
        scale = np.exp(log_scale)
        a = (bounds[0] - location) / scale
        b = (bounds[1] - location) / scale
        truncated_mean, truncated_variance = truncnorm.stats(
            a, b, loc=location, scale=scale, moments="mv"
        )
        return [
            (truncated_mean - mean) / std,
            np.sqrt(truncated_variance) / std - 1.0,
        ]

    solution, _, status, message = fsolve(
        residual, [mean, np.log(std)], full_output=True, xtol=1.0e-13
    )
    if status != 1 or np.max(np.abs(residual(solution))) > 1.0e-10:
        raise ValueError(
            "No truncated normal width distribution has the requested mean "
            f"and coefficient of variation within the bounds: {message}"
        )
    return float(solution[0]), float(np.exp(solution[1]))


def matern32_transition(
    delta: float, decay_rate: float
) -> Tuple[np.ndarray, np.ndarray]:
    """Return the transition matrix A and noise covariance Q over ``delta``.

    The state is (z, dz/ds) with stationary covariance diag(1, lambda^2), and
    Q = P - A P A^T.
    """
    lam = decay_rate
    x = lam * delta
    e = np.exp(-x)
    A = e * np.array([[1.0 + x, delta], [-lam * lam * delta, 1.0 - x]])
    e2 = e * e
    Q = np.array(
        [
            [
                1.0 - e2 * (1.0 + 2.0 * x + 2.0 * x * x),
                2.0 * lam * x * x * e2,
            ],
            [
                2.0 * lam * x * x * e2,
                lam * lam * (1.0 - e2 * (1.0 - 2.0 * x + 2.0 * x * x)),
            ],
        ]
    )
    return A, Q


@njit(cache=True)
def sample_latent(
    arc_lengths: np.ndarray,
    segment_starts: np.ndarray,
    decay_rates: np.ndarray,
    weights: np.ndarray,
    normals: np.ndarray,
) -> np.ndarray:
    """Sample the latent exactly on nondecreasing arc-length segments.

    ``segment_starts[i]`` marks a point whose state is drawn afresh from the
    stationary distribution; other points follow the exact Matern-3/2
    transition from the previous point. ``normals`` has shape (n, K, 2).
    A zero step repeats the state.
    """
    n = arc_lengths.shape[0]
    n_components = decay_rates.shape[0]
    latent = np.zeros(n)
    for k in range(n_components):
        lam = decay_rates[k]
        amplitude = np.sqrt(weights[k])
        value = 0.0
        slope = 0.0
        for i in range(n):
            if segment_starts[i]:
                value = normals[i, k, 0]
                slope = lam * normals[i, k, 1]
            else:
                delta = arc_lengths[i] - arc_lengths[i - 1]
                if delta > 0.0:
                    x = lam * delta
                    e = np.exp(-x)
                    e2 = e * e
                    new_value = e * ((1.0 + x) * value + delta * slope)
                    new_slope = e * (-lam * x * value + (1.0 - x) * slope)
                    q11 = 1.0 - e2 * (1.0 + 2.0 * x + 2.0 * x * x)
                    q12 = 2.0 * lam * x * x * e2
                    q22 = lam * lam * (1.0 - e2 * (1.0 - 2.0 * x + 2.0 * x * x))
                    l11 = np.sqrt(max(q11, 0.0))
                    l21 = q12 / l11 if l11 > 0.0 else 0.0
                    l22 = np.sqrt(max(q22 - l21 * l21, 0.0))
                    value = new_value + l11 * normals[i, k, 0]
                    slope = (
                        new_slope
                        + l21 * normals[i, k, 0]
                        + l22 * normals[i, k, 1]
                    )
            latent[i] += amplitude * value
    return latent


def interpolation_deviation(
    gaussian_process: GaussianProcess, spacing: float
) -> float:
    """Standard deviation of the latent's linear-interpolation error.

    At the midpoint of an interval h, Var[z(h/2) - (z(0) + z(h))/2] is
    1 - 2 rho(h/2) + (1 + rho(h))/2, the largest over the interval.
    """
    rho_half, rho_full = gaussian_process.correlation(
        np.array([spacing / 2.0, spacing])
    )
    variance = 1.0 - 2.0 * rho_half + 0.5 * (1.0 + rho_full)
    return float(np.sqrt(max(variance, 0.0)))


def width_slope_bound(gaussian_process: GaussianProcess) -> float:
    """Largest dW/dz of the latent-to-width map."""
    latent = np.linspace(-8.0, 8.0, 3201)
    widths = gaussian_process.widths(latent)
    return float(np.max(np.abs(np.diff(widths) / np.diff(latent))))


def table_error_bound(
    gaussian_process: GaussianProcess, spacing: float
) -> float:
    """Interpolation error of any dimension, at TABLE_ERROR_DEVIATIONS."""
    ratio = max(
        1.0, gaussian_process.depth_ratio, gaussian_process.height_ratio
    )
    return (
        TABLE_ERROR_DEVIATIONS
        * ratio
        * width_slope_bound(gaussian_process)
        * interpolation_deviation(gaussian_process, spacing)
    )


def resolve_table_spacing(
    gaussian_process: GaussianProcess,
    resolution: float,
    spectral_error_fraction: float,
) -> float:
    """Largest spacing whose interpolation error fits the error budget."""
    budget = resolution * spectral_error_fraction
    upper = resolution
    if gaussian_process.table_spacing is not None:
        upper = min(upper, gaussian_process.table_spacing)
    if table_error_bound(gaussian_process, upper) <= budget:
        return upper
    lower = upper
    while table_error_bound(gaussian_process, lower) > budget:
        lower /= 2.0
        if lower < 1.0e-6 * upper:
            raise ValueError(
                "No Gaussian-process table spacing satisfies the "
                f"{budget * 1.0e6:.3f} µm error budget."
            )
    for _ in range(60):
        middle = 0.5 * (lower + upper)
        if table_error_bound(gaussian_process, middle) <= budget:
            lower = middle
        else:
            upper = middle
    return lower


class TableGrid:
    """Arc-length nodes of every vector's width table.

    Node k of vector i sits at time fraction k / (n_i - 1), arc length
    ``arc_lengths[offsets[i] + k]`` along its chain. With chain phases the
    arc length is the cumulative vector length along the chain, so a dwell
    at a joint does not advance it and joint nodes coincide.
    """

    def __init__(self, path_vectors: List, chain_phases: bool, spacing: float):
        n_vectors = len(path_vectors)
        if chain_phases:
            self.chains = np.asarray(chain_indices(path_vectors))
        else:
            self.chains = np.arange(n_vectors)
        self.lengths = np.array(
            [
                np.linalg.norm(vector.end_point - vector.start_point)
                for vector in path_vectors
            ]
        )
        counts = np.ceil(self.lengths / spacing).astype(np.int64)
        self.point_counts = np.maximum(counts, 1) + 1
        self.vector_starts = np.zeros(n_vectors, dtype=np.float64)
        for i in range(1, n_vectors):
            if self.chains[i] == self.chains[i - 1]:
                self.vector_starts[i] = (
                    self.vector_starts[i - 1] + self.lengths[i - 1]
                )
        self.offsets = np.zeros(n_vectors + 1, dtype=np.int64)
        self.offsets[1:] = np.cumsum(self.point_counts)
        self.arc_lengths = np.empty(self.offsets[-1], dtype=np.float64)
        self.point_chains = np.repeat(self.chains, self.point_counts)
        for i in range(n_vectors):
            self.arc_lengths[self.offsets[i] : self.offsets[i + 1]] = (
                self.vector_starts[i]
                + self.lengths[i] * np.linspace(0.0, 1.0, self.point_counts[i])
            )

    def arc_length(self, vector_index: int, time_fraction: float) -> float:
        return float(
            self.vector_starts[vector_index]
            + self.lengths[vector_index] * time_fraction
        )


def _pin_arrays(grid: TableGrid, pins) -> Tuple[np.ndarray, ...]:
    """Chain, arc length and latent value of each pin."""
    if not pins:
        empty = np.zeros(0)
        return empty.astype(np.int64), empty, empty
    n_vectors = len(grid.lengths)
    chains, arcs, values = [], [], []
    for pin in pins:
        try:
            vector_index, time_fraction, value = pin
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "Each pin must be (vector_index, time_fraction, latent)."
            ) from exc
        vector_index = int(vector_index)
        if not 0 <= vector_index < n_vectors:
            raise ValueError(
                f"Pin vector index {vector_index} is out of range."
            )
        if not 0.0 <= time_fraction <= 1.0 or not np.isfinite(value):
            raise ValueError(
                "Pin time fractions must lie in [0, 1] and latent values "
                "must be finite."
            )
        chains.append(grid.chains[vector_index])
        arcs.append(grid.arc_length(vector_index, time_fraction))
        values.append(float(value))
    return np.array(chains), np.array(arcs), np.array(values)


def _condition_on_pins(
    gaussian_process: GaussianProcess,
    arc_lengths: np.ndarray,
    latent: np.ndarray,
    pin_arcs: np.ndarray,
    pin_latent: np.ndarray,
    pin_values: np.ndarray,
) -> np.ndarray:
    """Pathwise update of one chain's prior draw to pass through the pins.

    f*(s) = f(s) + k(s, S) K_SS^{-1} (c - f(S)) is an exact draw of the
    process conditioned on z(S) = c.
    """
    K = gaussian_process.correlation(pin_arcs[:, None] - pin_arcs[None, :])
    try:
        factor = np.linalg.cholesky(K)
    except np.linalg.LinAlgError as exc:
        raise ValueError(
            "Pins on one chain are too close together to be distinct; merge "
            "pins at the same arc length."
        ) from exc
    residual = pin_values - pin_latent
    alpha = np.linalg.solve(factor.T, np.linalg.solve(factor, residual))
    k = gaussian_process.correlation(arc_lengths[:, None] - pin_arcs[None, :])
    return latent + k @ alpha


def assign_gaussian_process_widths(
    path_vectors: List,
    gaussian_process: GaussianProcess,
    chain_phases: bool,
    spacing: float,
    random_seed: Optional[int],
    pins: Optional[Sequence[Tuple[int, float, float]]] = None,
) -> None:
    """Sample each vector's widths on a uniform time-fraction grid.

    Sets ``vector.latent`` and ``vector.widths`` (float64, length >= 2) on
    the nodes of :class:`TableGrid`. ``pins`` lists ``(vector_index,
    time_fraction, latent)`` triples: the latent is sampled conditioned on
    these exact values. Each pin is added to its chain's sampling grid, so
    the prior draw at the pin is exact, and the draw is then updated
    pathwise (:func:`_condition_on_pins`).
    """
    if not path_vectors:
        return
    grid = TableGrid(path_vectors, chain_phases, spacing)
    pin_chains, pin_arcs, pin_values = _pin_arrays(grid, pins)

    n_table = grid.arc_lengths.size
    arcs = np.concatenate([grid.arc_lengths, pin_arcs])
    chains = np.concatenate([grid.point_chains, pin_chains])
    order = np.lexsort((arcs, chains))  # by chain, then arc length; stable
    arcs, chains = arcs[order], chains[order]
    segment_starts = np.ones(arcs.size, dtype=np.bool_)
    segment_starts[1:] = chains[1:] != chains[:-1]

    chain_first = np.flatnonzero(segment_starts)
    chain_stop = np.append(chain_first[1:], arcs.size)
    n_components = gaussian_process.weights.shape[0]
    normals = np.empty((arcs.size, n_components, 2), dtype=np.float64)
    streams = np.random.SeedSequence(random_seed).spawn(chain_first.size)
    for start, stop, stream in zip(chain_first, chain_stop, streams):
        normals[start:stop] = np.random.default_rng(stream).standard_normal(
            (stop - start, n_components, 2)
        )
    latent = sample_latent(
        arcs,
        segment_starts,
        np.ascontiguousarray(gaussian_process.decay_rates),
        np.ascontiguousarray(gaussian_process.weights),
        normals,
    )

    if pin_arcs.size:
        position = np.empty(arcs.size, dtype=np.int64)
        position[order] = np.arange(arcs.size)
        pin_positions = position[n_table:]
        for chain in np.unique(pin_chains):
            start = chain_first[np.searchsorted(chains[chain_first], chain)]
            stop = chain_stop[np.searchsorted(chains[chain_first], chain)]
            here = pin_chains == chain
            latent[start:stop] = _condition_on_pins(
                gaussian_process,
                arcs[start:stop],
                latent[start:stop],
                pin_arcs[here],
                latent[pin_positions[here]],
                pin_values[here],
            )

    table_latent = np.empty(n_table, dtype=np.float64)
    table_mask = order < n_table
    table_latent[order[table_mask]] = latent[table_mask]
    widths = gaussian_process.widths(table_latent)
    offsets = grid.offsets
    for i, vector in enumerate(path_vectors):
        vector.latent = table_latent[offsets[i] : offsets[i + 1]]
        vector.widths = widths[offsets[i] : offsets[i + 1]]


def create_gaussian_process(
    components: Sequence[Tuple[float, float]],
    width_distribution: dict,
    depth_ratio: float,
    height_ratio: float,
    table_spacing: Optional[float] = None,
) -> GaussianProcess:
    """Validate inputs and build a :class:`GaussianProcess`.

    ``components`` lists ``(weight, correlation_length)`` pairs whose weights
    sum to one. ``width_distribution`` holds ``mean`` (m), ``cov`` and
    ``bounds`` (m) of a truncated normal; the mean and coefficient of
    variation are those of the truncated width.
    """
    components = np.asarray(components, dtype=np.float64)
    if components.ndim != 2 or components.shape[1] != 2 or not len(components):
        raise ValueError(
            "components must be a list of (weight, correlation_length) pairs."
        )
    weights = np.ascontiguousarray(components[:, 0])
    correlation_lengths = np.ascontiguousarray(components[:, 1])
    if not np.isfinite(components).all() or np.any(components <= 0.0):
        raise ValueError(
            "Component weights and correlation lengths must be finite and "
            "positive."
        )
    if abs(weights.sum() - 1.0) > 1.0e-9:
        raise ValueError("Component weights must sum to one.")
    try:
        mean = float(width_distribution["mean"])
        cov = float(width_distribution["cov"])
        lower, upper = (float(b) for b in width_distribution["bounds"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(
            "width_distribution needs mean, cov and bounds [lower, upper]."
        ) from exc
    if not (mean > 0.0 and cov > 0.0 and 0.0 < lower < mean < upper):
        raise ValueError(
            "The width distribution needs mean > 0, cov > 0 and "
            "0 < lower < mean < upper."
        )
    for name, ratio in (("depth", depth_ratio), ("height", height_ratio)):
        if not np.isfinite(ratio) or ratio <= 0.0:
            raise ValueError(f"{name} ratio must be finite and positive.")
    if table_spacing is not None and (
        not np.isfinite(table_spacing) or table_spacing <= 0.0
    ):
        raise ValueError("table_spacing must be finite and positive or None.")
    width_mean, width_std = solve_truncated_normal(
        mean, cov * mean, (lower, upper)
    )
    return GaussianProcess(
        weights=weights,
        correlation_lengths=correlation_lengths,
        width_mean=width_mean,
        width_std=width_std,
        width_bounds=(lower, upper),
        depth_ratio=float(depth_ratio),
        height_ratio=float(height_ratio),
        table_spacing=table_spacing,
    )


# ------------------------------------------------------------ point geometry
_GEOMETRY_EPSILON = 1.0e-12


class _Frames:
    """Per-vector geometry as the melt kernel reads it."""

    def __init__(self, path_vectors: List, melt_pool):
        self.centroids = np.array([v.centroid for v in path_vectors])
        self.e0 = np.array([v.e0 for v in path_vectors])
        self.e1 = np.array([v.e1 for v in path_vectors])
        self.inv_distances = np.sqrt(
            np.array([v.inv_distance_sqr for v in path_vectors])
        )
        self.half_lengths = np.array([v.half_length for v in path_vectors])
        self.L0_sqr = np.array([v.L0_sqr for v in path_vectors])
        self.L1_sqr = np.array([v.L1_sqr for v in path_vectors])
        self.path_z = np.array([v.start_point[2] for v in path_vectors])
        self.z_bounds = np.array([v.AABB[4:6] for v in path_vectors])
        chains = np.asarray(chain_indices(path_vectors))
        self.chain_starts = np.ones(len(path_vectors), dtype=np.bool_)
        self.chain_starts[1:] = chains[1:] != chains[:-1]
        self.end_caps = melt_pool.end_caps

    def locate(self, point):
        """Kernel quantities of one point against every vector.

        Returns (candidate, time_fraction, local_y, local_z, start_cap):
        ``candidate`` marks the vectors whose melt pool can reach the point.
        """
        rel_x = point[0] - self.centroids[:, 0]
        rel_y = point[1] - self.centroids[:, 1]
        dot_e0 = rel_x * self.e0[:, 0] + rel_y * self.e0[:, 1]
        dot_e1 = rel_x * self.e1[:, 0] + rel_y * self.e1[:, 1]
        candidate = (dot_e0 * dot_e0 <= self.L0_sqr) & (
            dot_e1 * dot_e1 <= self.L1_sqr
        )
        candidate &= (point[2] >= self.z_bounds[:, 0]) & (
            point[2] <= self.z_bounds[:, 1]
        )
        time_fraction = np.where(
            self.inv_distances > 0.0, dot_e1 * self.inv_distances + 0.5, 0.0
        )
        time_fraction = np.clip(time_fraction, 0.0, 1.0)
        excess = np.abs(dot_e1) - self.half_lengths
        in_cap = self.end_caps & (excess > 0.0)
        local_y = np.where(
            in_cap,
            np.sqrt(dot_e0 * dot_e0 + np.maximum(excess, 0.0) ** 2),
            dot_e0,
        )
        start_cap = in_cap & (dot_e1 < 0.0)
        return (
            candidate,
            time_fraction,
            local_y,
            point[2] - self.path_z,
            start_cap,
        )


def _melt_value(local_y, local_z, width, depth, height, melt_pool):
    """The kernel's implicit-surface value (< 1: melted)."""
    above = local_z >= 0.0
    b = np.where(above, height, depth)
    n = np.where(
        above, melt_pool.height_shape_factor, melt_pool.depth_shape_factor
    )
    radius = np.sqrt(local_y * local_y + local_z * local_z)
    y_term = (local_y / (width / 2.0)) ** 2
    z_term = (np.abs(local_z) / b) ** n
    scale = np.maximum(
        0.0, 1.0 - _GEOMETRY_EPSILON / np.maximum(radius, 1e-300)
    )
    return y_term * scale * scale + z_term * scale**n, radius


def _table_rows(path_vectors: List, gaussian_process: GaussianProcess):
    """The float32 (width, depth, height) table the kernel reads."""
    widths = np.concatenate([v.widths for v in path_vectors])
    table = np.empty((widths.size, 3), dtype=np.float32)
    table[:, 0] = widths
    table[:, 1] = gaussian_process.depth_ratio * widths
    table[:, 2] = gaussian_process.height_ratio * widths
    counts = np.array([v.widths.size for v in path_vectors], dtype=np.int64)
    offsets = np.zeros(len(path_vectors) + 1, dtype=np.int64)
    offsets[1:] = np.cumsum(counts)
    return table, offsets, counts


def _interpolation_nodes(time_fraction, counts):
    """Lower and upper node and the float32 weight, as the kernel."""
    position = time_fraction * (counts - 1)
    lower = position.astype(np.int64)
    upper = np.minimum(lower + 1, counts - 1)
    weight = (position - lower).astype(np.float32)
    return lower, upper, weight


def melted_at_points(
    points: np.ndarray,
    path_vectors: List,
    melt_pool,
    resolution: float,
) -> np.ndarray:
    """Whether the kernel melts each point, given the vectors' widths.

    Repeats the kernel's tests (candidate box, time fraction, end caps,
    joint caps, implicit surface) at arbitrary points, with the widths
    already sampled on the vectors.
    """
    points = np.atleast_2d(np.asarray(points, dtype=np.float64))
    frames = _Frames(path_vectors, melt_pool)
    table, offsets, counts = _table_rows(
        path_vectors, melt_pool.gaussian_process
    )
    end_rows = table[offsets[1:] - 1]
    joint_rows = np.zeros_like(end_rows)
    joint_rows[1:] = end_rows[:-1]
    melted = np.zeros(len(points), dtype=np.bool_)
    for p, point in enumerate(points):
        candidate, fraction, local_y, local_z, start_cap = frames.locate(point)
        index = np.flatnonzero(candidate)
        if index.size == 0:
            continue
        lower, upper, weight = _interpolation_nodes(
            fraction[index], counts[index]
        )
        inverse = np.float32(1.0) - weight
        rows = (
            table[offsets[index] + lower] * inverse[:, None]
            + table[offsets[index] + upper] * weight[:, None]
        ).astype(np.float64)
        skip = (
            start_cap[index]
            & ~frames.chain_starts[index]
            & np.all(rows <= joint_rows[index], axis=1)
        )
        value, radius = _melt_value(
            local_y[index],
            local_z[index],
            rows[:, 0],
            rows[:, 1],
            rows[:, 2],
            melt_pool,
        )
        inside = np.where(radius < resolution, True, value < 1.0)
        melted[p] = bool(np.any(inside & ~skip))
    return melted


def miss_threshold(local_y: float, local_z: float, melt_pool) -> float:
    """w*: the pool misses (y, z) iff its width W <= w*.

    With D = r_D W and H = r_H W the pool melts iff
    (2y / W)^2 + (|z| / (r W))^n < 1, which decreases in W.
    """
    gaussian_process = melt_pool.gaussian_process
    if local_z >= 0.0:
        ratio, n = gaussian_process.height_ratio, melt_pool.height_shape_factor
    else:
        ratio, n = gaussian_process.depth_ratio, melt_pool.depth_shape_factor
    y = abs(local_y)
    c = abs(local_z) / ratio
    if y == 0.0 and c == 0.0:
        return 0.0
    if n == 2.0:
        return float(np.sqrt(4.0 * y * y + c * c))
    if n == 1.0:
        return float(0.5 * (c + np.sqrt(c * c + 16.0 * y * y)))

    def excess(w):
        return (2.0 * y / w) ** 2 + (c / w) ** n - 1.0

    lower = max(2.0 * y, c)
    upper = 2.0 * lower
    while excess(upper) > 0.0:
        upper *= 2.0
    for _ in range(200):
        middle = 0.5 * (lower + upper)
        if excess(middle) > 0.0:
            lower = middle
        else:
            upper = middle
        if upper - lower <= 4.0 * np.spacing(upper):
            break
    return 0.5 * (lower + upper)


def condition_vacant(
    point: np.ndarray,
    path_vectors: List,
    melt_pool,
    spacing: float,
    random_seed: Optional[int] = None,
    max_draws: int = 1_000_000,
) -> List[Tuple[int, float, float]]:
    """Draw pins under which no vector melts ``point``.

    Each vector that can reach the point reads its width at one time
    fraction, interpolated between two table nodes i and j with weight a.
    It misses the point iff (1 - a) W(z_i) + a W(z_j) <= w* (see
    :func:`miss_threshold`). The latent at all such nodes of one chain is
    drawn from its prior N(0, K) restricted to every miss condition on
    that chain, by rejection; chains are independent. The returned pins
    (vector_index, node_time_fraction, latent) fix those nodes, so a
    realization sampled with them leaves ``point`` unmelted. Start caps
    at interior joints are not tested: with continuous widths the
    previous vector's end cap covers them.
    """
    gaussian_process = melt_pool.gaussian_process
    point = np.asarray(point, dtype=np.float64)
    grid = TableGrid(path_vectors, melt_pool.chain_phases, spacing)
    frames = _Frames(path_vectors, melt_pool)
    candidate, fraction, local_y, local_z, start_cap = frames.locate(point)
    lower_bound, upper_bound = gaussian_process.width_bounds
    constraints = {}  # chain -> list of (node, node, weight, threshold)
    owner = {}  # node -> (vector_index, node time fraction)
    for i in np.flatnonzero(candidate):
        if start_cap[i] and not frames.chain_starts[i]:
            continue
        threshold = miss_threshold(local_y[i], local_z[i], melt_pool)
        if threshold >= upper_bound:
            continue
        if threshold < lower_bound:
            raise ValueError(
                f"Vector {i} melts the point in every realization."
            )
        count = grid.point_counts[i]
        lower, upper, weight = _interpolation_nodes(
            np.array([fraction[i]]), np.array([count])
        )
        nodes = []
        for k in (int(lower[0]), int(upper[0])):
            node = grid.offsets[i] + k
            nodes.append(node)
            owner.setdefault(node, (int(i), k / (count - 1)))
        constraints.setdefault(int(grid.chains[i]), []).append(
            (nodes[0], nodes[1], float(weight[0]), threshold)
        )

    rng = np.random.default_rng(random_seed)
    pins = []
    batch = 4096
    for chain, rows in constraints.items():
        # One latent per distinct arc length (joint nodes coincide).
        arcs = np.unique([grid.arc_lengths[n] for row in rows for n in row[:2]])
        column = {
            n: int(np.searchsorted(arcs, grid.arc_lengths[n]))
            for row in rows
            for n in row[:2]
        }
        factor = np.linalg.cholesky(
            gaussian_process.correlation(arcs[:, None] - arcs[None, :])
        )
        accepted = None
        for _ in range(max(1, max_draws // batch)):
            latent = rng.standard_normal((batch, arcs.size)) @ factor.T
            widths = gaussian_process.widths(latent).astype(np.float32)
            ok = np.ones(batch, dtype=np.bool_)
            for i, j, weight, threshold in rows:
                w = np.float32(weight)
                seen = (
                    widths[:, column[i]] * (np.float32(1.0) - w)
                    + widths[:, column[j]] * w
                )
                ok &= seen.astype(np.float64) <= threshold
            hits = np.flatnonzero(ok)
            if hits.size:
                accepted = latent[hits[0]]
                break
        if accepted is None:
            raise ValueError(
                f"No draw in {max_draws} leaves the point unmelted by chain "
                f"{chain}; its vacancy probability is below 1 / {max_draws}."
            )
        done = set()
        for node, col in column.items():
            if col in done:
                continue
            done.add(col)
            vector_index, node_fraction = owner[node]
            pins.append((vector_index, node_fraction, float(accepted[col])))
    return pins
