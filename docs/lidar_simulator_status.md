# LiDAR simulator status

As of 2026-12-13, 13:00 ET. Branch `lidar-sampling`. Paper due 2026-12-14, 11:59 pm ET.
Shared copy: https://claude.ai/artifact/RFVerDCTURx6PDv6iefYfy

## Summary

The simulator is complete: both scan sets (240 scans each, about 16,200 points
per scan) are in `data/processed/` and the figure is `figures/lidar_scans.pdf`.
Checkpoint 7 (Open3D validation) was dropped in the revised plan and is future
work. Who wrote what is logged per commit in `AI_USE.md`.

## Progress by checkpoint

| # | Checkpoint | Status | Core logic | Commit |
|---|---|---|---|---|
| 1 | Terrain query (bicubic h, gradient, masks) | Done | Me | e7787dc |
| 2 | Why z - h is not a distance; slope bound L | Done | Me | fdd22b1 |
| 3 | Single-ray march and bisection | Done | Me | 9e3ba49 |
| 4 | Vectorized marcher, per-tile slope bound | Done | AI | e3b529d |
| 5 | Frames: sensor -> body -> world | Done | AI | 2c4582e |
| 6 | Husky on terrain, pose sampling, noise | Done | AI | 36a31c7 |
| 7 | Open3D validation | Dropped (future work) | | |
| 8 | Scan sets, figure | Done | AI | 417576b, 418d479 |

## Results

| | Mapping set | Localization set |
|---|---|---|
| Scans (positions x headings) | 240 (30 x 8) | 240 (30 x 8) |
| Points per scan, mean (min-max) | 16,156 (14,486-17,823) | 16,216 (14,538-20,884) |
| Throughput | 32.5k rays/s (~1.0 s/scan) | 33.1k rays/s |
| Rays kept (open-ground hits) | 49.3% | 49.5% |
| Rays missing (no ground in 90 m) | 46.2% | 47.6% |
| Rays invalid (reached nodata) | 2.8% | 1.5% |
| Rays dropped (hit outside open ground) | 1.7% (3.4% of ground hits) | 1.5% (2.9% of ground hits) |

- Marcher speed: per-tile slope bound 33.6k rays/s vs 12.3k rays/s with one
  global bound (2.7x), same hits.
- Ground hits fall off steeply with range: 83% of kept points are within 10 m,
  10% at 10-20 m, about 2% beyond 40 m. The 11 lowest beams stay within ~11 m
  (95th percentile range) and make full rings; beams near horizontal reach
  50-70 m only on slopes facing the robot.
- Each scan has a random spin phase: headings 45 deg apart are a whole number of
  the OS1's 1024 azimuth steps, which otherwise made the 8 scans at a position
  fire the same world rays.

## Study regions (supersede the course-wide sets for E1/E2)

Course-wide positions left most localization scans on unmapped ground, so the
sets were regenerated in four 60 x 60 m regions (`figures/study_regions.pdf`,
`data/processed/regions/`). Mapping: 5 m grid, 2 headings, noisy poses.
Localization: 30 random positions >= 1.5 m from mapping positions, 1 heading.

| Region | Relief / slope | Mapping positions (scans) | Mapping points (inside region) | Localization scans (points) | Cells with >= 1 mapping point, 0.25 m / 1 m |
|---|---|---|---|---|---|
| flat | 12 cm / 1.4 deg | 144 (288) | 4.70 M (4.12 M) | 30 (490 k) | 99.8% / 100% |
| bumpy | 41 cm / 2.4 deg | 142 (284) | 4.83 M (4.31 M) | 30 (516 k) | 99.5% / 100% |
| green | 26 cm / 1.7 deg | 137 (274) | 4.49 M (3.90 M) | 30 (493 k) | 98.4% / 99.6% |
| sloped | 14 cm / 3.5 deg | 142 (284) | 4.50 M (3.97 M) | 30 (477 k) | 99.5% / 100% |

"Sloped" is the steepest smooth window on the course (the steepest of any kind
is 4.3 deg), and sits near the clubhouse; "green" is 93% inside the mask.

## Parameters

| Group | Parameter | Value | Source |
|---|---|---|---|
| Sensor | Model | Ouster OS1-32, Rev 7 | [datasheet](https://data.ouster.io/downloads/datasheets/datasheet-rev7-v3p1-os1.pdf) |
| Sensor | Vertical FOV, beams | +21.2 to -21.2 deg, 32, uniform spacing assumed | datasheet |
| Sensor | Azimuth | 1024 per revolution (10 Hz), random phase per scan | datasheet |
| Sensor | Max range | 90 m | datasheet (10% target) |
| Sensor | Range noise | Gaussian, sigma 3 cm | datasheet precision 0.5-3 cm (1 sigma) |
| Robot | Husky A200 | 990 x 670 x 390 mm | [Clearpath](https://clearpathrobotics.com/husky-spec-comparison/) |
| Robot | Wheelbase, track | 0.512 m, 0.555 m | [URDF](https://github.com/husky/husky/blob/noetic-devel/husky_description/urdf/husky.urdf.xacro) |
| Mount | Sensor origin | 0.70 m above the wheel-contact plane, centred | choice |
| Noise | Mapping pose | 0.02 m per axis; 0.1 deg roll, pitch, yaw | spec |
| Sampling | Area | drivable area AND DSM - DTM < 0.3 m, eroded 2 m (37.5 ha) | spec |
| Sampling | Poses | 30 positions x 8 headings per set, seeds 1 and 2, sets >= 2 m apart | spec |
| Marcher | Step | f / sqrt(1 + L^2), L per 8 m tile (dilated 1 tile, x1.1), step <= 8 m, >= 1 cm | ours |
| Marcher | Bisection tolerance | 1 mm | spec |

## Limitations and future work

- Checkpoint 7, an independent check against Open3D raycasting, was not done.
- Trees are not modelled: hits outside open ground are dropped, but a ray that
  passes through a tree region and lands on open ground is kept.
- The 1 cm minimum step can skip a ground contact shorter than 1 cm along a
  grazing ray (seen on 1 ray in 16.6k).
- OS1-32 beam layout (uniform vs gradient) is assumed uniform.
