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
import numpy as np
from pathlib import Path
from raptor.io import read_data
from raptor.api import (
    create_melt_pool_from_gaussian_process,
    create_grid,
    compute_porosity,
    write_vtk,
    compute_morphology,
    write_morphology,
)
from raptor.utilities import ScanPathBuilder

# 1. Create voxel grid for the representative volume element (RVE)
min_point = np.array([0.0, 0.0, 0.0])
max_point = np.array([5.0e-4, 5.0e-4, 5.0e-4])
bound_box = np.array([min_point, max_point])
voxel_resolution = 5.0e-6

grid = create_grid(voxel_resolution, bound_box=bound_box)

# 2. Create path vectors through the representative volume element (RVE)
power = 370
velocity = 1.7
hatch_spacing = 140e-6
layer_height = 30e-6
rotation = 67
scan_extension = max(max_point - min_point)
extra_layers = 0

scan_path_builder = ScanPathBuilder(
    bound_box,
    power,
    velocity,
    hatch_spacing,
    layer_height,
    rotation,
    scan_extension,
    extra_layers,
)

scan_path_builder.generate_layers()
path_vectors = scan_path_builder.process_vectors()

# 3. Create Gaussian-process melt-pool dimensions. The width distribution is
# a truncated normal with the mean, coefficient of variation and range of a
# measured width sequence.
SCRIPT_DIR = Path(__file__).resolve().parent
melt_pool_data_path = (
    SCRIPT_DIR / ".." / "data" / "meltPoolData" / "ULI_v1700_theta0_widths.txt"
)
widths = read_data(melt_pool_data_path)[:, 1]
width_distribution = {
    "mean": widths.mean(),
    "cov": widths.std() / widths.mean(),
    "bounds": [widths.min(), widths.max()],
}

# (weight, correlation length) of each Matern-3/2 component. One component
# with a 50 µm correlation length follows the autocorrelation of this
# sequence out to about 100 µm.
components = [(1.0, 50.0e-6)]

# Depth and height are fixed fractions of the width.
depth_ratio = 0.8
height_ratio = 0.4

melt_pool = create_melt_pool_from_gaussian_process(
    components,
    width_distribution,
    depth_ratio,
    height_ratio,
    width_shape=2,
    depth_shape=1,
    height_shape=1,
)

# 4. Compute porosity using the superellipse melt-pool mask.
porosity = compute_porosity(grid, path_vectors, melt_pool, random_seed=0)

# 5. Write porosity field to .VTI
write_vtk(grid.origin, grid.resolution, porosity, "rve.vti")

# 6. Compute morphology
morphology = compute_morphology(
    porosity, voxel_resolution, ["area", "equivalent_diameter_area"]
)
write_morphology(morphology, "rve_morphology.csv")
