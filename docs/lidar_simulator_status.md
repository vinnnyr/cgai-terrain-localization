# LiDAR simulator status

As of 2026-12-13. Branch `lidar-sampling`. Paper due 2026-12-14, 11:59 pm ET.
Shared copy: https://claude.ai/artifact/RFVerDCTURx6PDv6iefYfy

## Summary

Two of eight checkpoints are done and committed; checkpoint 3, the single-ray
marcher, is in progress with its tests written. Progress is slower than the
planned two hours for all eight, so the remaining six need a faster pace.

The simulator ray-marches a simulated Ouster OS1-32 on a Clearpath Husky against
the Midnight Sun Golf Course DTM (0.25 m), producing a mapping set with true and
noisy poses and a separate localization set.

## Progress by checkpoint

| # | Checkpoint | Delivers | Status | Commit |
|---|---|---|---|---|
| 1 | Terrain query | Bicubic h(x, y) and gradient, open-ground masks, 7 tests | Done | e7787dc |
| 2 | Why z - h is not a distance | sqrt(1 + s^2) derivation; slope bound L | Done | fdd22b1 |
| 3 | One ray, then bisection | Safe-step march, bisection to < 1 mm; 17 tests written | In progress | |
| 4 | Vectorize | All rays of a scan at once; rays per second | Not started | |
| 5 | Frames | Sensor -> body -> world; symmetry and tilt tests | Not started | |
| 6 | Husky on terrain, pose sampling | Wheel contacts, roll/pitch fit, seeded pose sets | Not started | |
| 7 | Validation | Compare with Open3D raycasting on a triangulated patch | Not started | |
| 8 | Outputs and figure | Scan sets in data/processed/, figure, pull request | Not started | |

## Results so far

- Terrain query: Keys (1981) cubic convolution. Matches a plane and a paraboloid
  to 1e-9; about 1.5 M queries/s on the real DTM; NaN within 0.5 m of nodata.
- Step size: the vertical gap overestimates distance by sqrt(1 + s^2), so steps
  are gap / sqrt(1 + L^2).

| Area | Cells | Slope p99 | p99.9 | Max (L) |
|---|---|---|---|---|
| Open ground | 8.0 M | 0.42 | 0.67 | 2.37 (67 deg) |
| Open ground, 2 m inside edges | 6.2 M | 0.31 | 0.50 | 1.41 (55 deg) |
| All measured ground | 11.9 M | 0.54 | 0.85 | 3.58 (74 deg) |

The marcher uses L = 1.1 x 3.58: rays cross all terrain in range, and a lower
percentile would allow tunnelling at tee edges and banks.

## Decisions

| Parameter | Value | Source |
|---|---|---|
| Sensor | Ouster OS1-32 Rev 7: +/-21.2 deg, 32 beams (uniform spacing assumed), 1024 x 10 Hz, 90 m, range sigma 3 cm | [OS1 Rev 7 datasheet](https://data.ouster.io/downloads/datasheets/datasheet-rev7-v3p1-os1.pdf) |
| Robot | Husky A200, 990 x 670 x 390 mm | [Clearpath spec comparison](https://clearpathrobotics.com/husky-spec-comparison/) |
| Wheelbase, track, wheel radius | 0.512 m, 0.555 m, 0.1651 m | [Husky URDF (noetic-devel)](https://github.com/husky/husky/blob/noetic-devel/husky_description/urdf/husky.urdf.xacro) |
| Sensor mount | 0.70 m above the wheel-contact plane, centred | Choice |
| Pose noise (mapping) | 0.02 m per axis; 0.1 deg roll, pitch, yaw | Project spec |
| Pose sampling | Drivable area AND (DSM - DTM < 0.3 m), eroded 2 m; 8 headings | Project spec; notes.txt section 5 |
| Interpolation | Keys cubic convolution, a = -1/2 | [Keys 1981](https://doi.org/10.1109/TASSP.1981.1163711) |

## Next steps and risks

1. Finish the single-ray marcher (checkpoint 3).
2. Vectorize and time it (4).
3. Frames, Husky terrain fit, pose sampling (5, 6).
4. Open3D comparison, scan sets, figure, PR left unmerged (7, 8).

- Pace: six checkpoints remain; fallback is writing them together with review.
- Marcher speed with L = 3.9 on grazing rays; fallback is a per-tile slope bound.
- Trees are not modelled: rays over wooded areas hit the bare-earth DTM. Flag
  hits outside open ground and state the limitation.
- Open3D not yet checked on Python 3.12 / Apple silicon (checkpoint 7 only).
