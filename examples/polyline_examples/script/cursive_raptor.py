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
"""Cursive "Raptor": one track per layer, ten layers.

The word is a single continuous stroke, read from a precomputed scan path.
Each layer repeats it, alternating direction, and is one chain, so the
melt-pool dimensions fluctuate continuously along the whole word in every
layer.
"""

import numpy as np
import pyvista as pv
from pathlib import Path
from raptor.io import read_data, read_scan_path
from raptor.api import (
    create_melt_pool,
    create_grid,
    compute_porosity,
    visualize,
)

# 0. User defined parameters
VOXEL_RESOLUTION = 5.0e-6
RANDOM_SEED = 11
WRITE_PLOT = True


def write_image(porosity, grid, path):
    """Write the phase field as a .vti with x, y, z in order.

    Raptor's write_vtk keeps z contiguous and relies on a direction matrix,
    which some ParaView filters (e.g. Contour) ignore. This copy stores the
    voxels in x, y, z order with no direction matrix, so ParaView and PyVista
    both show the build plane as xy and the build direction as z.
    """
    image = pv.ImageData(
        dimensions=porosity.shape,
        spacing=(grid.resolution,) * 3,
        origin=grid.origin,
    )
    image.point_data["Phase"] = porosity.ravel(order="F").astype(np.int8)
    image.save(path)
    print(f"VTK phase map written to: {path}")


# 1. Create melt-pool dimensions from a width sequence (as in rve.py)
SCRIPT_DIR = Path(__file__).resolve().parent
melt_pool_data_path = (
    SCRIPT_DIR
    / ".."
    / ".."
    / "data"
    / "meltPoolData"
    / "ULI_v1700_theta0_widths.txt"
)
width_data = read_data(melt_pool_data_path)
n_modes = None  # mode selection based on residual in spectral decomposition

# scale melt pool data by constant factor
width_scale = 1.0
depth_scale = 0.8
height_scale = 0.4

# The transverse exponent is fixed at two. Select the vertical exponents
# (1 = parabola, 2 = ellipse).
width_shape = 2  # The transverse exponent is fixed at two.
height_shape = 1
depth_shape = 1

melt_pool_dict = {
    "width": (width_data, n_modes, width_scale, width_shape),
    "depth": (width_data, n_modes, depth_scale, depth_shape),
    "height": (width_data, n_modes, height_scale, height_shape),
}

melt_pool = create_melt_pool(
    melt_pool_dict,
    enable_random_phases=True,
    tolerance=VOXEL_RESOLUTION,
    chain_phases=True,
    end_caps=True,
)

# 2. Read the precomputed scan path (one chain per layer)
scan_path_file = (
    SCRIPT_DIR
    / ".."
    / ".."
    / "data"
    / "scanPathData"
    / "scanPath_cursive_raptor"
)
path_vectors = read_scan_path(scan_path_file)
for path_vector in path_vectors:
    path_vector.set_coordinate_frame()
points = np.array(
    [p.start_point for p in path_vectors] + [path_vectors[-1].end_point]
)

# 3. Create the voxel grid around the path and the melt-pool envelope
pad_xy = melt_pool.width_max / 2.0
min_point = points.min(axis=0) - [pad_xy, pad_xy, melt_pool.depth_max]
max_point = points.max(axis=0) + [pad_xy, pad_xy, melt_pool.height_max]
grid = create_grid(VOXEL_RESOLUTION, bound_box=np.array([min_point, max_point]))
print(f"Cursive script: {len(path_vectors)} vectors, grid {grid.shape}")

# 4. Compute porosity
porosity = compute_porosity(
    grid, path_vectors, melt_pool, random_seed=RANDOM_SEED
)

# 5. Plot the melted word in the plane of the last layer
if WRITE_PLOT:
    import matplotlib.pyplot as plt

    top_z = points[:, 2].max()
    z_index = int(round((top_z - grid.origin[2]) / grid.resolution))
    extent_mm = 1.0e3 * np.array(
        [min_point[0], max_point[0], min_point[1], max_point[1]]
    )
    fig, axis = plt.subplots(figsize=(10, 4))
    axis.imshow(
        porosity[:, :, z_index].T > 0,
        origin="lower",
        extent=extent_mm,
        cmap="gray_r",
    )
    axis.set_xlabel("x (mm)")
    axis.set_ylabel("y (mm)")
    axis.set_aspect("equal")
    axis.set_title("Melted in the plane of the top layer")
    fig.tight_layout()
    fig.savefig("cursive_raptor.png", dpi=150)

# 6. Write the porosity field to .VTI
write_image(porosity, grid, "cursive_raptor.vti")

# 7. Visualize using PyVista
# visualize("./cursive_raptor.vti")
