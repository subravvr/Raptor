# Polyline examples: continuous melt-pool fluctuations along chained scan paths

Each example reads a precomputed scan path from `data/scanPathData` with `raptor.io.read_scan_path`. In those
files each polyline is a mode 1 row that jumps to its first point, followed by mode 0 rows that scan to each next
point, so consecutive vectors share end points and form one chain. With `chain_phases=True` the melt-pool
dimensions fluctuate continuously along a chain instead of restarting at every vector, and `end_caps=True` rounds
the ends of each chain. The xy plane is the build plane and z is the build direction.

* **`spiral/`** (`scanPath_spiral`): an Archimedean spiral, one track on one layer. It is run twice, with chain
  phases and with an independent phase row per vector, to show the width jumping at every vertex in the second
  case.
* **`script/`** (`scanPath_cursive_raptor`): the word "Raptor" in cursive, one continuous stroke per layer, ten
  layers. The direction alternates from layer to layer.
* **`bunny/`** (`scanPath_bunny`): a thin-shell Stanford bunny with a hidden bunny-shaped void. Each layer has one
  shell contour. Inside it, contours grow outward from the section of a smaller inner bunny, which is never
  scanned; layers that miss the inner bunny continue the contours inward from the shell.

## Run

```bash
cd examples/polyline_examples/spiral && python spiral.py
cd examples/polyline_examples/script && python cursive_raptor.py
cd examples/polyline_examples/bunny && python bunny.py
```

Each script writes its phase field as a `.vti` in its own folder, plus a PNG of melted sections. The `.vti` files
store the voxels in x, y, z order with no direction matrix, so they open the right way up in ParaView (Raptor's
`write_vtk` relies on a direction matrix that some ParaView filters, e.g. Contour, ignore). Each script also has
a commented `visualize(...)` line for Raptor's PyVista viewer, which is slow at these sizes.

| Example | Outputs | Grid (voxels) | `.vti` size | Run time |
|---|---|---|---|---|
| spiral | `spiral.vti`, `spiral_independent.vti`, `spiral.png` | 745 × 715 × 56 (29.8 M) | 1.0 MB, 1.3 MB | about 2 s |
| script | `cursive_raptor.vti`, `cursive_raptor.png` | 605 × 282 × 164 (28.0 M) | 1.9 MB | about 2 s |
| bunny | `bunny.vti`, `bunny.png` | 627 × 464 × 596 (173 M) | 8.0 MB | about 3 s |

## Scan paths

| Setting | spiral | script | bunny |
|---|---|---|---|
| Geometry | pitch 300 µm, 5 turns (θ from 2π to 12π) | x-height 0.44 mm, 10 layers | 3 mm across in xy; inner bunny scaled 0.4 |
| Vertices | every 20 µm along the track | every 20 µm along the stroke | contours sliced on a 5 µm raster, simplified to 2 µm |
| Contours | | | every 140 µm; shell contour 70 µm inside the surface |

All three use a scan speed of 1.7 m/s, 200 W in the power column (not used by these examples), and layers of
L = 30 µm spaced L / 0.5 = 60 µm apart (default powder consolidation).

## Model settings

| Setting | Value |
|---|---|
| Melt-pool dimensions | as in `api_example/rve.py`: widths `data/meltPoolData/ULI_v1700_theta0_widths.txt`, all modes; depth 0.8 and height 0.4 times the width; vertical shapes parabolic (1) |
| Phases | random, `chain_phases=True`, `end_caps=True` |
| Voxels | 5 µm |

## Data

* `data/scanPathData/scanPath_bunny` is sliced from the Stanford bunny, Stanford 3D Scanning Repository,
  http://graphics.stanford.edu/data/3Dscanrep/ (Stanford University Computer Graphics Laboratory). The
  full-resolution `bun_zipper.ply` was closed at its base and decimated to 6966 faces before slicing.
