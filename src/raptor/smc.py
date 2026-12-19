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
"""Pore-volume survival by subset simulation (Gaussian-process melt pools).

S(c) is the share of the expected unmelted volume of an anchor region A held
by pores of more than c voxels. A particle is an anchor x in A, unmelted,
and the latent widths at the table nodes its pore reads. The latent is lazy:
a node not held is drawn when first read, exactly, from its Matern-3/2
conditional given the nearest held nodes of its chain (value and slope are
Markov along a chain), so memory grows with the pore, not the grid.

Level 0 draws anchors from a density g on A and, per chain, the latent given
that the anchor is unmelted, by rejection; the rejection also estimates v(x)
without bias, so the weight v(x) / g(x) needs nothing exact from g. Each
level keeps the particles whose pore exceeds it, resamples them, and moves
them by preconditioned Crank-Nicolson steps (accepted iff the anchor's pore
stays above the level), each followed by a uniform re-pick of the anchor in
its pore. Pores are flood fills inside the grid; pores touching the grid's
boundary are counted as they are and flagged.
"""

import math
from dataclasses import dataclass
from typing import List, Optional

import numpy as np
from numba import get_num_threads, njit, prange
from scipy.special import ndtr

from .chains import chain_indices
from .core import (
    classify_horizontal_melt_and_boundary,
    conservative_vertical_interval,
)
from .gp import TableGrid, resolve_table_spacing
from .spatial import DEFAULT_TARGET_TILE_WIDTH, _build_exact_tile_index
from .spectral import DEFAULT_SPECTRAL_ERROR_FRACTION

_INV_SQRT2 = 1.0 / math.sqrt(2.0)
_SQRT_2PI = math.sqrt(2.0 * math.pi)


# ------------------------------------------------------------ widths
@njit(cache=True, inline="always")
def _ndtr(x):
    """Standard normal distribution function, as scipy.special.ndtr."""
    t = x * _INV_SQRT2
    if abs(t) < _INV_SQRT2:
        return 0.5 + 0.5 * math.erf(t)
    y = 0.5 * math.erfc(abs(t))
    return 1.0 - y if t > 0.0 else y


@njit(cache=True, inline="always")
def _ndtri_lower(p):
    """Inverse of the standard normal distribution function, p <= 0.5."""
    t = math.sqrt(-2.0 * math.log(p))
    x = -(
        t
        - (2.515517 + t * (0.802853 + t * 0.010328))
        / (1.0 + t * (1.432788 + t * (0.189269 + t * 0.001308)))
    )
    for _ in range(3):  # Halley steps
        u = (_ndtr(x) - p) * _SQRT_2PI * math.exp(0.5 * x * x)
        x = x - u / (1.0 + 0.5 * x * u)
    return x


@njit(cache=True, inline="always")
def _ndtri(p):
    if p <= 0.0:
        return -np.inf
    if p >= 1.0:
        return np.inf
    if p > 0.5:
        return -_ndtri_lower(1.0 - p)
    return _ndtri_lower(p)


@njit(cache=True, inline="always")
def _node(z, M):
    """Float32 (width, depth, height) of latent z, as the kernel's table.

    ``M`` holds the width mean and std before truncation, Phi at the lower
    and 1 - Phi at the upper bound, the truncated mass, both bounds, and the
    depth and height ratios.
    """
    if z <= 0.0:
        standard = _ndtri(M[2] + _ndtr(z) * M[4])
    else:
        standard = -_ndtri(M[3] + _ndtr(-z) * M[4])
    w = min(max(M[0] + M[1] * standard, M[5]), M[6])
    return np.float32(w), np.float32(M[7] * w), np.float32(M[8] * w)


@njit(cache=True)
def _fill_table(latent, table, M):
    for i in range(latent.shape[0]):
        table[i, 0], table[i, 1], table[i, 2] = _node(latent[i], M)


# ------------------------------------------------------------ melt test
@njit(cache=True, inline="always", fastmath=True)
def _locate(j, vx, vy, V):
    """Candidate test and table position of vector j at (vx, vy).

    Returns (ok, dot_e0, dot_e1, lower_node, upper_node, fraction).
    """
    vec_cx = vx - V[j, 0]
    vec_cy = vy - V[j, 1]
    dot_e0 = vec_cx * V[j, 2] + vec_cy * V[j, 3]
    if dot_e0 * dot_e0 > V[j, 7]:
        return False, 0.0, 0.0, 0, 0, np.float32(0.0)
    dot_e1 = vec_cx * V[j, 4] + vec_cy * V[j, 5]
    if dot_e1 * dot_e1 > V[j, 8]:
        return False, 0.0, 0.0, 0, 0, np.float32(0.0)
    time_fraction = 0.0
    if V[j, 6] > 0.0:
        time_fraction = dot_e1 * V[j, 6] + 0.5
    time_fraction = max(0.0, min(1.0, time_fraction))
    count = int(V[j, 13])
    position = time_fraction * (count - 1)
    lower = int(position)
    upper = min(lower + 1, count - 1)
    fraction = np.float32(position - lower)
    return True, dot_e0, dot_e1, lower, upper, fraction


@njit(cache=True, inline="always", fastmath=True)
def _interpolate(a0, a1, a2, b0, b1, b2, fraction):
    inverse = np.float32(1.0) - fraction
    return (
        a0 * inverse + b0 * fraction,
        a1 * inverse + b1 * fraction,
        a2 * inverse + b2 * fraction,
    )


@njit(cache=True, inline="always", fastmath=True)
def _vector_melts(
    j,
    vx,
    vy,
    vz,
    gz,
    dot_e0,
    dot_e1,
    width,
    depth,
    height,
    joint,
    joint_width,
    joint_depth,
    joint_height,
    V,
    S,
):
    """The kernel's melt test of vector j at one voxel (global z index gz).

    ``joint`` marks a vector that continues a chain, with the previous
    vector's end dimensions. ``S`` holds resolution, origin z, height and
    depth shape factors and the end-cap flag.
    """
    resolution, origin_z = S[0], S[1]
    height_shape, depth_shape = S[2], S[3]
    local_y = dot_e0
    excess = abs(dot_e1) - V[j, 9]
    if S[4] > 0.0 and excess > 0.0:
        if dot_e1 < 0.0 and joint:
            if (
                width <= joint_width
                and depth <= joint_depth
                and height <= joint_height
            ):
                return False
        local_y = np.sqrt(dot_e0 * dot_e0 + excess * excess)
    local_y_sqr = local_y * local_y
    half_width = width / 2.0
    y_scaled = local_y / half_width
    y_term = y_scaled * y_scaled
    status, z_lower, z_upper = conservative_vertical_interval(
        local_y, width, height, depth, height_shape, depth_shape, resolution
    )
    if status == 2:
        return False
    path_z = V[j, 10]
    if status == 1:
        lowest = int(np.floor((path_z + z_lower - origin_z) / resolution)) - 1
        highest = int(np.ceil((path_z + z_upper - origin_z) / resolution)) + 1
        if gz < lowest or gz > highest:
            return False
    if vz < V[j, 11] or vz > V[j, 12]:
        return False
    melted, _ = classify_horizontal_melt_and_boundary(
        local_y_sqr,
        y_term,
        half_width,
        vz - path_z,
        height,
        depth,
        height_shape,
        depth_shape,
        resolution,
    )
    return melted


# ------------------------------------------------------------ lazy latent
# A field holds the latent at some nodes, in the order drawn: node keys, the
# latent, the Matern state (value and slope per component), the widths read
# (NaN until read), a read flag, [count, overflow], and ``slot``, a node ->
# position map over all nodes (-1 where not held) owned by the worker.
@njit(cache=True)
def _field(capacity, n_components, slot):
    return (
        np.empty(capacity, dtype=np.int64),
        np.empty(capacity),
        np.empty((capacity, 2 * n_components)),
        np.empty((capacity, 3), dtype=np.float32),
        np.zeros(capacity, dtype=np.bool_),
        np.zeros(2, dtype=np.int64),
        slot,
    )


@njit(cache=True)
def _load(keys, states, count, capacity, weights, slot):
    """A field holding ``count`` stored nodes, room for ``capacity``."""
    F = _field(capacity, weights.shape[0], slot)
    F[0][:count] = keys[:count]
    F[2][:count] = states[:count]
    for q in range(count):
        total = 0.0
        for k in range(weights.shape[0]):
            total += math.sqrt(weights[k]) * states[q, 2 * k]
        F[1][q] = total
        slot[keys[q]] = q
    F[3][:count] = np.nan
    F[5][0] = count
    return F


@njit(cache=True)
def _release(F, n):
    """Drop the field's nodes after the first ``n``."""
    for q in range(n, F[5][0]):
        F[6][F[0][q]] = -1
    F[5][0] = n


@njit(cache=True)
def _keep_read(F, keys_out, states_out):
    """Store the nodes F has read; their count, or -1 if they do not fit."""
    n = 0
    for q in range(F[5][0]):
        if F[4][q]:
            if n == keys_out.shape[0]:
                return -1
            keys_out[n] = F[0][q]
            states_out[n] = F[2][q]
            n += 1
    return n


@njit(cache=True)
def _insert(F, i):
    """Append node i; its position, or -1 (and the overflow flag) if full."""
    keys, counts = F[0], F[5]
    n = counts[0]
    if n == keys.shape[0]:
        counts[1] = 1
        return -1
    keys[n] = i
    F[3][n, 0] = np.nan
    F[4][n] = False
    F[6][i] = n
    counts[0] = n + 1
    return n


@njit(cache=True, inline="always")
def _transition(lam, delta):
    """Matern-3/2 state transition over arc ``delta``: Phi, then Q."""
    x = lam * delta
    e = math.exp(-x)
    e2 = e * e
    return (
        e * (1.0 + x),
        e * delta,
        -e * lam * x,
        e * (1.0 - x),
        1.0 - e2 * (1.0 + 2.0 * x + 2.0 * x * x),
        2.0 * lam * x * x * e2,
        lam * lam * (1.0 - e2 * (1.0 - 2.0 * x + 2.0 * x * x)),
    )


@njit(cache=True)
def _draw(F, position, i, L):
    """Node i's state given the nearest held nodes of its segment.

    Per component: the prior is stationary or the transition from the left
    node; the right node, if any, is then observed through its transition
    (a Kalman bridge). A neighbour at the same arc length is copied.
    """
    arcs, segments, decay_rates, weights, first, stop = L
    state, slot = F[2], F[6]
    segment = segments[i]
    left = -1
    j = i - 1
    while j >= first[segment]:
        if slot[j] >= 0:
            left = slot[j]
            break
        j -= 1
    left_node = j
    right = -1
    j = i + 1
    while j < stop[segment]:
        if slot[j] >= 0:
            right = slot[j]
            break
        j += 1
    right_node = j
    total = 0.0
    for k in range(decay_rates.shape[0]):
        lam = decay_rates[k]
        z0 = np.random.standard_normal()
        z1 = np.random.standard_normal()
        m0, m1 = 0.0, 0.0
        c00, c01, c11 = 1.0, 0.0, lam * lam
        copied = False
        if left >= 0:
            v, s = state[left, 2 * k], state[left, 2 * k + 1]
            delta = arcs[i] - arcs[left_node]
            if delta <= 0.0:
                state[position, 2 * k], state[position, 2 * k + 1] = v, s
                copied = True
            else:
                f00, f01, f10, f11, c00, c01, c11 = _transition(lam, delta)
                m0 = f00 * v + f01 * s
                m1 = f10 * v + f11 * s
        if not copied and right >= 0:
            v, s = state[right, 2 * k], state[right, 2 * k + 1]
            delta = arcs[right_node] - arcs[i]
            if delta <= 0.0:
                state[position, 2 * k], state[position, 2 * k + 1] = v, s
                copied = True
            else:
                g00, g01, g10, g11, r00, r01, r11 = _transition(lam, delta)
                a00 = c00 * g00 + c01 * g01  # A = C G^T
                a01 = c00 * g10 + c01 * g11
                a10 = c01 * g00 + c11 * g01
                a11 = c01 * g10 + c11 * g11
                s00 = g00 * a00 + g01 * a10 + r00  # G C G^T + R
                s01 = g00 * a01 + g01 * a11 + r01
                s11 = g10 * a01 + g11 * a11 + r11
                det = s00 * s11 - s01 * s01
                i00, i01, i11 = s11 / det, -s01 / det, s00 / det
                k00 = a00 * i00 + a01 * i01  # gain A S^-1
                k01 = a00 * i01 + a01 * i11
                k10 = a10 * i00 + a11 * i01
                k11 = a10 * i01 + a11 * i11
                y0 = v - (g00 * m0 + g01 * m1)
                y1 = s - (g10 * m0 + g11 * m1)
                m0 += k00 * y0 + k01 * y1
                m1 += k10 * y0 + k11 * y1
                n00 = c00 - (k00 * a00 + k01 * a01)
                n01 = c01 - (k00 * a10 + k01 * a11)
                n11 = c11 - (k10 * a10 + k11 * a11)
                c00, c01, c11 = n00, n01, n11
        if not copied:
            l00 = math.sqrt(max(c00, 0.0))
            l10 = c01 / l00 if l00 > 0.0 else 0.0
            l11 = math.sqrt(max(c11 - l10 * l10, 0.0))
            state[position, 2 * k] = m0 + l00 * z0
            state[position, 2 * k + 1] = m1 + l10 * z0 + l11 * z1
        total += math.sqrt(weights[k]) * state[position, 2 * k]
    F[1][position] = total


@njit(cache=True)
def _reveal(F, i, L):
    """Position of node i in F, drawn if new; -1 if F is full."""
    position = F[6][i]
    if position >= 0:
        return position
    position = _insert(F, i)
    if position >= 0:
        _draw(F, position, i, L)
    return position


@njit(cache=True, inline="always")
def _width(i, F, Z, X, mode, a, b, L, M):
    """Node i's (width, depth, height) in field F, marked read.

    Mode 0: F draws its own new nodes. Mode 1: F is the pCN proposal
    a Z + b X, with Z and X revealed as needed.
    """
    position = F[6][i]
    if position < 0:
        if mode == 0:
            position = _reveal(F, i, L)
        else:
            zp = _reveal(Z, i, L)
            xp = _reveal(X, i, L)
            if zp < 0 or xp < 0:
                return np.float32(0.0), np.float32(0.0), np.float32(0.0)
            position = _insert(F, i)
            if position >= 0:
                F[1][position] = a * Z[1][zp] + b * X[1][xp]
                F[2][position] = a * Z[2][zp] + b * X[2][xp]
        if position < 0:
            return np.float32(0.0), np.float32(0.0), np.float32(0.0)
    dims = F[3]
    F[4][position] = True
    if dims[position, 0] != dims[position, 0]:
        dims[position, 0], dims[position, 1], dims[position, 2] = _node(
            F[1][position], M
        )
    return dims[position, 0], dims[position, 1], dims[position, 2]


@njit(cache=True)
def _sweep(columns, order, m, state, values, L):
    """Prior draw of the states at ``columns[:m]``, visited in ``order``."""
    arcs, segments, decay_rates, weights = L[0], L[1], L[2], L[3]
    values[:m] = 0.0
    for k in range(decay_rates.shape[0]):
        lam = decay_rates[k]
        previous = -1
        for t in range(m):
            c = order[t]
            node = columns[c]
            z0 = np.random.standard_normal()
            z1 = np.random.standard_normal()
            if previous < 0 or segments[columns[previous]] != segments[node]:
                state[c, 2 * k] = z0
                state[c, 2 * k + 1] = lam * z1
            else:
                v = state[previous, 2 * k]
                s = state[previous, 2 * k + 1]
                delta = arcs[node] - arcs[columns[previous]]
                if delta <= 0.0:
                    state[c, 2 * k], state[c, 2 * k + 1] = v, s
                else:
                    f00, f01, f10, f11, q00, q01, q11 = _transition(lam, delta)
                    l00 = math.sqrt(max(q00, 0.0))
                    l10 = q01 / l00 if l00 > 0.0 else 0.0
                    l11 = math.sqrt(max(q11 - l10 * l10, 0.0))
                    state[c, 2 * k] = f00 * v + f01 * s + l00 * z0
                    state[c, 2 * k + 1] = (
                        f10 * v + f11 * s + l10 * z0 + l11 * z1
                    )
            values[c] += math.sqrt(weights[k]) * state[c, 2 * k]
            previous = c


# ------------------------------------------------------------ melt test
@njit(cache=True, inline="always")
def _voxel(flat, D, S):
    """Indices and centre of grid voxel ``flat`` (array order [x, y, z])."""
    ny, nz = D[1], D[2]
    ix = flat // (ny * nz)
    rest = flat - ix * ny * nz
    iy = rest // nz
    iz = rest - iy * nz
    return (
        ix,
        iy,
        iz,
        S[5] + ix * S[0],
        S[6] + iy * S[0],
        S[1] + iz * S[0],
    )


@njit(cache=True, inline="always")
def _candidates(ix, iy, iz, D, offsets, S):
    """Range of the candidate vectors of voxel (ix, iy, iz): an exact
    superset, by x-y tile (S[7] voxels a side, S[8] along y) and layer."""
    tile = int(S[7])
    k = ((ix // tile) * int(S[8]) + iy // tile) * D[2] + iz
    return offsets[k], offsets[k + 1]


@njit(cache=True, inline="always")
def _row_melts(
    j,
    e0,
    e1,
    lower,
    upper,
    fraction,
    vx,
    vy,
    vz,
    iz,
    F,
    Z,
    X,
    mode,
    a,
    b,
    L,
    M,
    V,
    R,
    S,
):
    """Whether vector j melts the voxel, widths from field F."""
    a0, a1, a2 = _width(R[j, 0] + lower, F, Z, X, mode, a, b, L, M)
    b0, b1, b2 = _width(R[j, 0] + upper, F, Z, X, mode, a, b, L, M)
    width, depth, height = _interpolate(a0, a1, a2, b0, b1, b2, fraction)
    joint = R[j, 1] >= 0
    c0, c1, c2 = np.float32(0.0), np.float32(0.0), np.float32(0.0)
    if joint:
        c0, c1, c2 = _width(R[j, 1], F, Z, X, mode, a, b, L, M)
    return _vector_melts(
        j, vx, vy, vz, iz, e0, e1, width, depth, height, joint, c0, c1, c2, V, S
    )


@njit(cache=True, inline="always")
def _voxel_melted(
    flat, F, Z, X, mode, a, b, L, M, D, V, R, offsets, vectors, S
):
    """Whether any vector melts grid voxel ``flat`` (widths: ``_width``)."""
    ix, iy, iz, vx, vy, vz = _voxel(flat, D, S)
    start, stop = _candidates(ix, iy, iz, D, offsets, S)
    for position in range(start, stop):
        j = vectors[position]
        ok, e0, e1, lower, upper, fraction = _locate(j, vx, vy, V)
        if ok and _row_melts(
            j,
            e0,
            e1,
            lower,
            upper,
            fraction,
            vx,
            vy,
            vz,
            iz,
            F,
            Z,
            X,
            mode,
            a,
            b,
            L,
            M,
            V,
            R,
            S,
        ):
            return True
    return False


# ------------------------------------------------------------ pores
@njit(cache=True, inline="always")
def _slot(keys, key):
    mask = keys.shape[0] - 1
    h = ((key ^ (key >> 17)) * 2654435761) & mask
    while keys[h] != -1 and keys[h] != key:
        h = (h + 1) & mask
    return h


@njit(cache=True, inline="always")
def _overflowed(F, Z, X):
    return F[5][1] != 0 or Z[5][1] != 0 or X[5][1] != 0


@njit(cache=True)
def _flood(
    anchor, F, Z, X, mode, a, b, L, M, region, D, V, R, offsets, vectors, S
):
    """Pore through ``anchor``: (voxels, touches the grid, re-picked anchor,
    queue). The first ``voxels`` entries of the queue are the pore.

    Returns zero voxels if the anchor is melted, or if a field fills up (its
    overflow flag is then set). The re-picked anchor is uniform among the
    pore's voxels in ``region``. Visited voxels are kept in a hash set, so
    memory grows with the pore and its melted shell.
    """
    if _voxel_melted(
        anchor, F, Z, X, mode, a, b, L, M, D, V, R, offsets, vectors, S
    ):
        return 0, False, anchor, np.empty(0, dtype=np.int64)
    if _overflowed(F, Z, X):
        return 0, False, anchor, np.empty(0, dtype=np.int64)
    nx, ny, nz = D[0], D[1], D[2]
    keys = np.full(1024, -1, dtype=np.int64)
    n_keys = 1
    keys[_slot(keys, anchor)] = anchor
    queue = np.empty(256, dtype=np.int64)
    queue[0] = anchor
    head, tail = 0, 1
    touches = False
    in_region = 0
    pick = anchor
    while head < tail:
        flat = queue[head]
        head += 1
        ix = flat // (ny * nz)
        rest = flat - ix * ny * nz
        iy = rest // nz
        iz = rest - iy * nz
        if region[flat]:
            in_region += 1
            if np.random.random() * in_region < 1.0:
                pick = flat
        for d in range(6):
            jx, jy, jz = ix, iy, iz
            if d == 0:
                jx -= 1
            elif d == 1:
                jx += 1
            elif d == 2:
                jy -= 1
            elif d == 3:
                jy += 1
            elif d == 4:
                jz -= 1
            else:
                jz += 1
            if jx < 0 or jy < 0 or jz < 0 or jx >= nx or jy >= ny or jz >= nz:
                touches = True
                continue
            neighbor = (jx * ny + jy) * nz + jz
            h = _slot(keys, neighbor)
            if keys[h] == neighbor:
                continue
            keys[h] = neighbor
            n_keys += 1
            if 2 * n_keys > keys.shape[0]:
                grown = np.full(2 * keys.shape[0], -1, dtype=np.int64)
                for key in keys:
                    if key >= 0:
                        grown[_slot(grown, key)] = key
                keys = grown
            melted = _voxel_melted(
                neighbor,
                F,
                Z,
                X,
                mode,
                a,
                b,
                L,
                M,
                D,
                V,
                R,
                offsets,
                vectors,
                S,
            )
            if _overflowed(F, Z, X):
                return 0, False, anchor, np.empty(0, dtype=np.int64)
            if not melted:
                if tail == queue.shape[0]:
                    longer = np.empty(2 * tail, dtype=np.int64)
                    longer[:tail] = queue
                    queue = longer
                queue[tail] = neighbor
                tail += 1
    return tail, touches, pick, queue


@njit(cache=True)
def _keep_pore(queue, volume, region, out):
    """Store the pore's voxels in ``region`` (the re-pick set) in ``out``;
    their number, or -1 if ``out`` is too short."""
    n = 0
    for i in range(volume):
        if region[queue[i]]:
            if n == out.shape[0]:
                return -1
            out[n] = queue[i]
            n += 1
    return n


# ------------------------------------------------------------ particles


@njit(cache=True, parallel=True)
def _initialize(
    anchors,
    seeds,
    successes,
    max_trials,
    new_anchors,
    keys_out,
    states_out,
    counts_out,
    volumes,
    touches,
    pores_out,
    sizes_out,
    estimates,
    overflow,
    L,
    M,
    region,
    D,
    V,
    R,
    offsets,
    vectors,
    S,
):
    """Draw each particle's latent given its anchor unmelted.

    ``estimates[p]`` is an unbiased estimate of v(anchor): per group of
    chains, (r - 1) / (N - 1) after N draws reach r misses. A vector that
    melts the anchor at the smallest width gives zero at once. The particle
    keeps the states its pore reads (``keys_out``, ``states_out``).
    """
    arcs, segments, decay_rates, weights = L[0], L[1], L[2], L[3]
    n_components = decay_rates.shape[0]
    capacity = keys_out.shape[1]
    ny, nz = D[1], D[2]
    resolution = S[0]
    n = anchors.shape[0]
    n_chunks = min(n, 8 * get_num_threads())
    for chunk in prange(n_chunks):
        slot = np.full(arcs.shape[0], -1, dtype=np.int32)
        for p in range(chunk, n, n_chunks):
            np.random.seed(seeds[p])
            anchor = anchors[p]
            ix = anchor // (ny * nz)
            rest = anchor - ix * ny * nz
            iy = rest // nz
            iz = rest - iy * nz
            gz = iz
            vx = S[5] + ix * resolution
            vy = S[6] + iy * resolution
            vz = S[1] + gz * resolution

            # Rows: the vectors that test the anchor, with their nodes.
            start, stop = _candidates(ix, iy, iz, D, offsets, S)
            n_layer = stop - start
            row_vector = np.empty(n_layer, dtype=np.int64)
            row_nodes = np.empty((n_layer, 3), dtype=np.int64)
            row_e = np.empty((n_layer, 2), dtype=np.float64)
            row_fraction = np.empty(n_layer, dtype=np.float32)
            n_rows = 0
            for position in range(start, stop):
                j = vectors[position]
                ok, dot_e0, dot_e1, lower, upper, fraction = _locate(
                    j, vx, vy, V
                )
                if not ok:
                    continue
                row_vector[n_rows] = j
                row_nodes[n_rows, 0] = R[j, 0] + lower
                row_nodes[n_rows, 1] = R[j, 0] + upper
                row_nodes[n_rows, 2] = R[j, 1]
                row_e[n_rows, 0] = dot_e0
                row_e[n_rows, 1] = dot_e1
                row_fraction[n_rows] = fraction
                n_rows += 1

            # Group rows that share a chain (union-find over rows).
            parent = np.arange(n_rows)
            for r in range(n_rows):
                for q in range(r):
                    shared = False
                    for u in range(3):
                        nu = row_nodes[r, u]
                        if nu < 0:
                            continue
                        for w in range(3):
                            nw = row_nodes[q, w]
                            if nw >= 0 and segments[nu] == segments[nw]:
                                shared = True
                    if shared:
                        a = r
                        while parent[a] != a:
                            a = parent[a]
                        b = q
                        while parent[b] != b:
                            b = parent[b]
                        parent[a] = b
            for r in range(n_rows):
                a = r
                while parent[a] != a:
                    a = parent[a]
                parent[r] = a

            pin_nodes = np.empty(3 * n_rows, dtype=np.int64)
            pin_states = np.empty((3 * n_rows, 2 * n_components))
            n_pins = 0
            estimate = 1.0
            for root in range(n_rows):
                if parent[root] != root or estimate == 0.0:
                    continue
                # Distinct nodes of the group (one per chain and arc length).
                columns = np.empty(3 * n_rows, dtype=np.int64)
                local = np.full((n_rows, 3), -1, dtype=np.int64)
                m = 0
                for r in range(n_rows):
                    if parent[r] != root:
                        continue
                    for u in range(3):
                        node = row_nodes[r, u]
                        if node < 0:
                            continue
                        found = -1
                        for c in range(m):
                            other = columns[c]
                            if (
                                segments[other] == segments[node]
                                and arcs[other] == arcs[node]
                            ):
                                found = c
                        if found < 0:
                            columns[m] = node
                            found = m
                            m += 1
                        local[r, u] = found
                # Node order is (segment, arc) order: the Markov sweep's order.
                order = np.argsort(columns[:m])
                values = np.empty(m)
                state = np.empty((m, 2 * n_components))
                first = np.empty((m, 2 * n_components))
                small = np.empty((m, 3), dtype=np.float32)

                # The melt test is monotone in the dimensions, except where a
                # joint cap is skipped: a row that melts at the smallest width
                # melts always, and v(anchor) = 0.
                values[:] = -np.inf
                _fill_table(values, small, M)
                draws = 0
                hits = 0
                for r in range(n_rows):
                    if parent[r] != root or local[r, 2] >= 0:
                        continue
                    a, b = local[r, 0], local[r, 1]
                    width, depth, height = _interpolate(
                        small[a, 0],
                        small[a, 1],
                        small[a, 2],
                        small[b, 0],
                        small[b, 1],
                        small[b, 2],
                        row_fraction[r],
                    )
                    if _vector_melts(
                        row_vector[r],
                        vx,
                        vy,
                        vz,
                        gz,
                        row_e[r, 0],
                        row_e[r, 1],
                        width,
                        depth,
                        height,
                        False,
                        width,
                        depth,
                        height,
                        V,
                        S,
                    ):
                        draws = max_trials  # skip the rejection

                while hits < successes and draws < max_trials:
                    draws += 1
                    _sweep(columns, order, m, state, values, L)
                    _fill_table(values, small, M)
                    melted = False
                    for r in range(n_rows):
                        if parent[r] != root:
                            continue
                        a, b, q = local[r, 0], local[r, 1], local[r, 2]
                        width, depth, height = _interpolate(
                            small[a, 0],
                            small[a, 1],
                            small[a, 2],
                            small[b, 0],
                            small[b, 1],
                            small[b, 2],
                            row_fraction[r],
                        )
                        joint = q >= 0
                        qq = q if joint else 0
                        if _vector_melts(
                            row_vector[r],
                            vx,
                            vy,
                            vz,
                            gz,
                            row_e[r, 0],
                            row_e[r, 1],
                            width,
                            depth,
                            height,
                            joint,
                            small[qq, 0],
                            small[qq, 1],
                            small[qq, 2],
                            V,
                            S,
                        ):
                            melted = True
                            break
                    if not melted:
                        if hits == 0:
                            first[:] = state
                        hits += 1
                if hits == 0:
                    estimate = 0.0
                    continue
                if hits == successes:
                    estimate *= (successes - 1.0) / (draws - 1.0)
                else:
                    estimate *= hits / draws
                for c in range(m):
                    pin_nodes[n_pins] = columns[c]
                    pin_states[n_pins] = first[c]
                    n_pins += 1

            estimates[p] = estimate
            if estimate > 0.0:
                F = _field(capacity, n_components, slot)
                for c in range(n_pins):
                    position = _insert(F, pin_nodes[c])
                    if position < 0:
                        break
                    F[2][position] = pin_states[c]
                    total = 0.0
                    for k in range(n_components):
                        total += math.sqrt(weights[k]) * pin_states[c, 2 * k]
                    F[1][position] = total
                volume, touch, _, queue = _flood(
                    anchor,
                    F,
                    F,
                    F,
                    0,
                    1.0,
                    0.0,
                    L,
                    M,
                    region,
                    D,
                    V,
                    R,
                    offsets,
                    vectors,
                    S,
                )
                count = (
                    -1 if F[5][1] else _keep_read(F, keys_out[p], states_out[p])
                )
                _release(F, 0)
                size = _keep_pore(queue, volume, region, pores_out[p])
                sizes_out[p] = size
                if count < 0 or size < 0:
                    overflow[p] = True
                    continue
                counts_out[p] = count
                new_anchors[p] = anchor
                volumes[p] = volume
                touches[p] = touch
                if volume == 0:
                    estimates[p] = -1.0  # conditioning failed; reported


@njit(cache=True, parallel=True)
def _move(
    anchors,
    keys,
    states,
    counts,
    volumes,
    touches,
    pores,
    sizes,
    level,
    step,
    seeds,
    new_anchors,
    new_keys,
    new_states,
    new_counts,
    new_volumes,
    new_touches,
    new_pores,
    new_sizes,
    accepted,
    overflow,
    L,
    M,
    region,
    D,
    V,
    R,
    offsets,
    vectors,
    S,
):
    """One pCN step per particle, then a re-pick of its anchor in its pore.

    The proposal a Z + b X (X a fresh prior field) is revealed only where its
    pore reads it. A rejected particle keeps its state and stored pore.
    """
    keep = math.sqrt(1.0 - step * step)
    capacity = new_keys.shape[1]
    weights = L[3]
    n = anchors.shape[0]
    n_chunks = min(n, 8 * get_num_threads())
    for chunk in prange(n_chunks):
        n_nodes = L[0].shape[0]
        slot_z = np.full(n_nodes, -1, dtype=np.int32)
        slot_x = np.full(n_nodes, -1, dtype=np.int32)
        slot_p = np.full(n_nodes, -1, dtype=np.int32)
        for p in range(chunk, n, n_chunks):
            np.random.seed(seeds[p])
            Z = _load(keys[p], states[p], counts[p], capacity, weights, slot_z)
            X = _field(capacity, weights.shape[0], slot_x)
            P = _field(capacity, weights.shape[0], slot_p)
            volume, touch, pick, queue = _flood(
                anchors[p],
                P,
                Z,
                X,
                1,
                keep,
                step,
                L,
                M,
                region,
                D,
                V,
                R,
                offsets,
                vectors,
                S,
            )
            count, size = -1, -1
            if not _overflowed(P, Z, X):
                accepted[p] = volume > level
                if accepted[p]:
                    count = _keep_read(P, new_keys[p], new_states[p])
                    size = _keep_pore(queue, volume, region, new_pores[p])
                else:
                    count, size = counts[p], sizes[p]
                    new_keys[p, :count] = keys[p, :count]
                    new_states[p, :count] = states[p, :count]
                    new_pores[p, :size] = pores[p, :size]
                    volume, touch, pick = volumes[p], touches[p], anchors[p]
                    if size > 0:
                        pick = pores[p, np.random.randint(size)]
            _release(P, 0)
            _release(Z, 0)
            _release(X, 0)
            if count < 0 or size < 0:
                overflow[p] = True
                continue
            new_anchors[p] = pick
            new_counts[p] = count
            new_volumes[p] = volume
            new_touches[p] = touch
            new_sizes[p] = size


# ------------------------------------------------------------ setup
class _Scan:
    """The scan on the grid: vectors that reach it, their width-table nodes
    and per-(tile, layer) candidate lists."""

    def __init__(self, grid, path_vectors, melt_pool, spectral_error_fraction):
        gp = melt_pool.gaussian_process
        if gp is None:
            raise ValueError(
                "Pore-volume sampling requires a Gaussian-process melt pool."
            )
        for vector in path_vectors:
            if vector.start_point[2] != vector.end_point[2]:
                raise ValueError(
                    "Pore-volume sampling needs horizontal vectors."
                )
            vector.set_coordinate_frame()
            vector.set_melt_pool_properties(melt_pool)
        resolution = float(grid.resolution)
        origin = np.asarray(grid.origin, dtype=np.float64)
        self.D = np.asarray(grid.shape, dtype=np.int64)
        table = TableGrid(
            path_vectors,
            melt_pool.chain_phases,
            resolve_table_spacing(gp, resolution, spectral_error_fraction),
        )

        # Vectors that reach the grid, and the previous vector of a joint
        # (a vector continuing a chain reads its last node when caps are on).
        chains = np.asarray(chain_indices(path_vectors))
        joined = np.zeros(len(path_vectors), dtype=np.bool_)
        if melt_pool.end_caps:
            joined[1:] = chains[1:] == chains[:-1]
        AABB = np.array([v.AABB for v in path_vectors])
        top = origin + (self.D - 1) * resolution
        near = np.all(
            (AABB[:, 1::2] >= origin - resolution)
            & (AABB[:, 0::2] <= top + resolution),
            axis=1,
        )
        chosen = np.flatnonzero(near | np.append(near[1:] & joined[1:], False))
        counts = table.point_counts[chosen]
        first = np.concatenate([[0], np.cumsum(counts)[:-1]]).astype(np.int64)
        self.nodes = np.concatenate(
            [table.offsets[i] + np.arange(c) for i, c in zip(chosen, counts)]
            or [np.zeros(0, dtype=np.int64)]
        )
        self.R = np.full((chosen.size, 2), -1, dtype=np.int64)
        self.R[:, 0] = first
        previous = np.searchsorted(chosen, chosen - 1)
        has = joined[chosen] & (chosen > 0)
        has[has] &= chosen[previous[has]] == chosen[has] - 1
        self.R[has, 1] = first[previous[has]] + counts[previous[has]] - 1
        self.arcs = table.arc_lengths[self.nodes]
        node_chains = table.point_chains[self.nodes]
        starts = np.ones(self.nodes.size, dtype=np.bool_)
        starts[1:] = node_chains[1:] != node_chains[:-1]
        self.segments = np.cumsum(starts) - 1
        heads = np.flatnonzero(starts)
        self.first = heads.astype(np.int64)
        self.stop = np.append(heads[1:], self.nodes.size).astype(np.int64)

        self.V = np.array(
            [
                [
                    v.centroid[0],
                    v.centroid[1],
                    v.e0[0],
                    v.e0[1],
                    v.e1[0],
                    v.e1[1],
                    np.sqrt(v.inv_distance_sqr),
                    v.L0_sqr,
                    v.L1_sqr,
                    v.half_length,
                    v.start_point[2],
                    v.AABB[4],
                    v.AABB[5],
                    table.point_counts[i],
                ]
                for i, v in ((i, path_vectors[i]) for i in chosen)
            ]
        ).reshape(-1, 14)

        # Candidates per (x-y tile, layer): Raptor's exact tile index (the
        # vectors whose rectangle, the _locate test, meets the tile), kept
        # in the layers within the vector's z range; vector order kept.
        tile = max(1, int(round(DEFAULT_TARGET_TILE_WIDTH / resolution)))
        tiles_x, tiles_y = (self.D[:2] + tile - 1) // tile
        nz = int(self.D[2])
        tile_offsets = np.zeros(tiles_x * tiles_y + 1, dtype=np.int64)
        tile_vectors = np.zeros(0, dtype=np.int32)
        if chosen.size:
            tile_offsets, tile_vectors = _build_exact_tile_index(
                origin,
                self.D,
                resolution,
                tile,
                np.ascontiguousarray(AABB[chosen, :4]),
                np.ascontiguousarray(self.V[:, 0:2]),
                np.ascontiguousarray(self.V[:, 2:4]),
                np.ascontiguousarray(self.V[:, 4:6]),
                np.sqrt(self.V[:, 7]),
                np.sqrt(self.V[:, 8]),
            )
        z = origin[2] + np.arange(nz) * resolution
        j = tile_vectors.astype(np.int64)
        low = np.searchsorted(z, self.V[j, 11], "left")
        n = np.maximum(np.searchsorted(z, self.V[j, 12], "right") - low, 0)
        layer = np.repeat(low - np.cumsum(n) + n, n) + np.arange(n.sum())
        key = (
            np.repeat(
                np.repeat(np.arange(tiles_x * tiles_y), np.diff(tile_offsets)),
                n,
            )
            * nz
            + layer
        )
        order = np.argsort(key, kind="stable")
        self.vectors = np.repeat(j, n)[order].astype(np.int32)
        self.offsets = np.zeros(tiles_x * tiles_y * nz + 1, dtype=np.int64)
        self.offsets[1:] = np.cumsum(
            np.bincount(key, minlength=tiles_x * tiles_y * nz)
        )

        self.S = np.array(
            [
                resolution,
                origin[2],
                melt_pool.height_shape_factor,
                melt_pool.depth_shape_factor,
                1.0 if melt_pool.end_caps else 0.0,
                origin[0],
                origin[1],
                tile,
                tiles_y,
            ],
            dtype=np.float64,
        )
        alpha = (gp.width_bounds[0] - gp.width_mean) / gp.width_std
        beta = (gp.width_bounds[1] - gp.width_mean) / gp.width_std
        self.M = np.array(
            [
                gp.width_mean,
                gp.width_std,
                ndtr(alpha),
                ndtr(-beta),
                ndtr(beta) - ndtr(alpha),
                gp.width_bounds[0],
                gp.width_bounds[1],
                gp.depth_ratio,
                gp.height_ratio,
            ]
        )
        self.L = (
            self.arcs,
            self.segments,
            np.ascontiguousarray(gp.decay_rates, dtype=float),
            np.ascontiguousarray(gp.weights, dtype=float),
            self.first,
            self.stop,
        )

    def geometry(self):
        return (self.D, self.V, self.R, self.offsets, self.vectors, self.S)


# ------------------------------------------------------------ driver
@dataclass
class PoreVolumeSurvival:
    """Result of :func:`compute_pore_volume_survival`.

    Attributes:
        levels: pore-volume levels L_k (voxels); L_0 = 0
        survival: estimate of S(L_k)
        volumes: pore volume (voxels) of every particle at level k
        touches: whether each of those pores touches the grid's boundary
        anchors: grid flat index of each particle's anchor at level k
        acceptance: pCN acceptance rate at each level
        steps: pCN step size used at each level
        expected_unmelted_voxels: estimate of the sum of v over the region
        pores: at each level, the voxels (grid flat indices, in the anchor
            region) of up to ``keep_pores`` particles with distinct pores
    """

    levels: np.ndarray
    survival: np.ndarray
    volumes: List[np.ndarray]
    touches: List[np.ndarray]
    anchors: List[np.ndarray]
    acceptance: np.ndarray
    steps: np.ndarray
    expected_unmelted_voxels: float
    pores: List[List[np.ndarray]]

    def _level(self, voxels):
        k = int(np.searchsorted(self.levels, voxels, side="right")) - 1
        return max(k, 0)

    def survival_at(self, voxels: float) -> float:
        """S(c): share of the anchor region's unmelted volume in pores > c."""
        k = self._level(voxels)
        return float(self.survival[k] * np.mean(self.volumes[k] > voxels))

    def pore_count(self, voxels: float) -> float:
        """Expected number of pores larger than ``voxels``, each counted
        with the fraction of its voxels in the anchor region."""
        k = self._level(voxels)
        volumes = self.volumes[k]
        return float(
            self.expected_unmelted_voxels
            * self.survival[k]
            * np.mean((volumes > voxels) / volumes)
        )


def compute_pore_volume_survival(
    grid,
    path_vectors: List,
    melt_pool,
    anchor_density: np.ndarray,
    n_particles: int = 1000,
    moves: int = 5,
    step: float = 0.5,
    level_fraction: float = 0.5,
    max_levels: int = 40,
    target_volume: Optional[float] = None,
    random_seed: Optional[int] = None,
    *,
    keep_pores: int = 0,
    vacancy_successes: int = 16,
    max_trials: int = 1_000_000,
    spectral_error_fraction: float = DEFAULT_SPECTRAL_ERROR_FRACTION,
) -> PoreVolumeSurvival:
    """Estimate pore-volume survival S(c) by subset simulation.

    Args:
        grid: voxel grid (:func:`raptor.api.create_grid`); pores are
            followed inside it.
        path_vectors: horizontal scan vectors.
        melt_pool: a Gaussian-process melt pool.
        anchor_density: nonnegative array of the grid's shape; the anchor
            region is where it is positive. Any positive density there is
            exact; one close to the pore probability v is cheaper.
        n_particles: particles per level.
        moves: pCN steps per particle at each level.
        step: initial pCN step (0 < step <= 1); adapted between levels to
            keep the acceptance rate between 0.15 and 0.4.
        level_fraction: fraction of particles kept at each level.
        max_levels: largest number of levels.
        target_volume: stop once a level reaches this volume (voxels).
        random_seed: seed of all draws.
        keep_pores: pores kept per level for inspection (``pores``).
        vacancy_successes: misses per chain in the vacancy estimate.
        max_trials: draws per chain before its estimate is taken as the
            observed fraction.
        spectral_error_fraction: table error budget, as compute_porosity.
    """
    if not 0.0 < step <= 1.0 or not 0.0 < level_fraction < 1.0:
        raise ValueError("Need 0 < step <= 1 and 0 < level_fraction < 1.")
    if vacancy_successes < 2:
        raise ValueError("vacancy_successes must be at least 2.")
    density = np.asarray(anchor_density, dtype=np.float64)
    if density.shape != tuple(grid.shape):
        raise ValueError("anchor_density must have the grid's shape.")
    if np.any(density < 0.0) or not np.any(density > 0.0):
        raise ValueError("anchor_density must be nonnegative, not all zero.")
    scan = _Scan(grid, path_vectors, melt_pool, spectral_error_fraction)
    region = (density > 0.0).ravel()
    fixed = (scan.L, scan.M, region, *scan.geometry())
    n, n_state = n_particles, 2 * scan.L[2].size
    rng = np.random.default_rng(random_seed)
    room = [1024, 1024]  # stored nodes, stored pore voxels per particle

    def seeds():
        return rng.integers(0, 2**31 - 1, n).astype(np.int64)

    def run(kernel, inputs, extra):
        """``kernel`` into fresh particle arrays; while any particle
        overflows, double the room and rerun all (per-particle seeds make
        it the same draw)."""
        while True:
            out = (
                np.zeros(n, dtype=np.int64),  # anchors
                np.zeros((n, room[0]), dtype=np.int64),  # stored nodes
                np.zeros((n, room[0], n_state)),  # their states
                np.zeros(n, dtype=np.int64),  # node count
                np.zeros(n, dtype=np.int64),  # pore volume
                np.zeros(n, dtype=np.bool_),  # touches the boundary
                np.zeros((n, room[1]), dtype=np.int64),  # pore voxels
                np.zeros(n, dtype=np.int64),  # their count
            )
            overflow = np.zeros(n, dtype=np.bool_)
            kernel(*inputs, *out, extra, overflow, *fixed)
            if not overflow.any():
                return out
            room[0], room[1] = 2 * room[0], 2 * room[1]

    # Level 0: anchors from the density, latents given them unmelted.
    proposal = density.ravel() / density.sum()
    anchors = rng.choice(proposal.size, size=n, p=proposal)
    estimates = np.zeros(n)
    inputs = (anchors, seeds(), int(vacancy_successes), int(max_trials))
    particles = run(_initialize, inputs, estimates)
    if np.any(estimates < 0.0):
        raise RuntimeError("A conditioned anchor was melted.")
    importance = estimates / proposal[anchors]
    if not np.any(importance > 0.0):
        raise ValueError("No anchor can be unmelted.")
    chosen = rng.choice(n, n, p=importance / importance.sum())
    particles = tuple(a[chosen] for a in particles)

    levels, survival, acceptance, steps = [0], [1.0], [], []
    kept = {"volumes": [], "touches": [], "anchors": [], "pores": []}
    level = 0
    while True:
        rate = 0.0
        for _ in range(moves):
            accepted = np.zeros(n, dtype=np.bool_)
            inputs = (*particles, level, step, seeds())
            particles = run(_move, inputs, accepted)
            rate += accepted.mean() / moves
        anchors, volumes, touches = particles[0], particles[4], particles[5]
        pores, sizes = particles[6], particles[7]
        acceptance.append(rate)
        steps.append(step)
        kept["volumes"].append(volumes.copy())
        kept["touches"].append(touches.copy())
        kept["anchors"].append(anchors.copy())
        shown, seen = [], set()
        for p in range(n):
            if len(shown) == keep_pores:
                break
            pore = np.sort(pores[p, : sizes[p]])
            if pore.size and pore.tobytes() not in seen:
                seen.add(pore.tobytes())
                shown.append(pore)
        kept["pores"].append(shown)
        if moves:
            if rate < 0.15:
                step *= 0.7
            elif rate > 0.4:
                step = min(1.0, step * 1.4)

        if len(levels) >= max_levels:
            break
        if target_volume is not None and level >= target_volume:
            break
        keep = int(round(n * level_fraction))
        level = int(np.sort(volumes)[n - keep - 1])
        survivors = np.flatnonzero(volumes > level)
        if survivors.size < 2:
            break
        levels.append(level)
        survival.append(survival[-1] * survivors.size / n)
        chosen = survivors[rng.integers(survivors.size, size=n)]
        particles = tuple(a[chosen] for a in particles)

    return PoreVolumeSurvival(
        levels=np.array(levels),
        survival=np.array(survival),
        acceptance=np.array(acceptance),
        steps=np.array(steps),
        expected_unmelted_voxels=float(importance.mean()),
        **kept,
    )
