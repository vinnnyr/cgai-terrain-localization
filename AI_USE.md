# AI use log

Assistant: Claude Code (Claude Opus 5.5). One row per commit on branch `lidar-sampling`.
"Core logic" names who wrote the algorithmic part of the commit; "AI did" lists the
assistant's contribution.

| Commit | Change | Core logic | AI did |
|---|---|---|---|
| 6eb18dc | pytest setup, `Terrain` skeleton, terrain tests | n/a (scaffolding) | Wrote the skeleton (GeoTIFF loading, masks), the tests, and checked the tests against a throwaway reference outside the repo |
| e7787dc | Bicubic `Terrain.height` / `gradient` | Me | Explained the method and math, reviewed the code (suggested hoisting the column weights, not applied) |
| cba11dd | notes.txt section 11a | Me (bullets) | Reviewed my bullets; added bracketed corrections (dh/dy sign, NaN radius) |
| fdd22b1 | `Terrain.slope_stats`, notes section 11b | Me (derivation of the sqrt(1+s^2) factor) | Guided the derivation with hints; wrote `slope_stats` at my request; ran it; wrote the notes text from my derivation and our decisions |
| 0cc0be7 | Status report `docs/lidar_simulator_status.md` | n/a | Wrote the report |
| 2c4582e | Checkpoint 5: `sensor.py` (OS1-32 / VLP-16 presets), `frames.py` (sensor -> body -> world), 3 tests | AI (assigned to AI in the revised plan; I review) | Implemented the presets from the datasheets, the rotation and ray transforms, and tests: axis conventions, scan symmetric about heading, scan tilts with the robot |
| 36a31c7 | Checkpoint 6: `husky.py` (dimensions with sources, wheel contacts, least-squares roll/pitch), `simulate.py` (sampling mask, positions, headings, pose noise, scan generation, dropping non-open hits), brute-force `stub_cast`, 2 tests | AI (assigned to AI in the revised plan; I review) | Implemented all of it; tests: Husky on a tilted plane (body z = plane normal) and on flat ground. `stub_cast` is a placeholder until my marcher is vectorized |
| 9e3ba49 | Checkpoint 3: `march_ray` and `bisect_hit` | Me | Wrote the tests (checked against a throwaway reference), reviewed five rounds of my code with hints, applied two lint-only fixes at my request (moved a comment; step uses the stored gap `f` instead of re-evaluating it, same value). Same commit: AI-written `SlopeTiles` (per-tile slope bound, checkpoint 4) |
| e3b529d | Checkpoint 4: vectorized `march_rays` (all rays of a scan at once, per-tile slope bound, early miss above the highest terrain), 4 tests | AI (assigned to AI in the revised plan; it vectorizes my `march_ray` / `bisect_hit` algorithm) | Implemented it; tests: agrees with my single-ray marcher on 300 rays, tilted plane, narrow bump with and without a step cap. Benchmarked: 12.3k rays/s (global L) -> 33.6k rays/s (per-tile L) |
| 417576b | Checkpoint 8 code: random azimuth phase per scan (my decision, AI's recommendation), `scripts/simulate_scans.py` (generator CLI, saved arrays, summary stats), `scripts/plot_scans.py` (figure) | AI (assigned to AI in the revised plan) | Implemented all of it |
| 418d479 | Checkpoint 8 outputs: ran the pipeline (both sets in data/processed/, not committed), `figures/lidar_scans.pdf`/`.png`, figure styling fixes | AI | Ran the generator and figure script, inspected the figure, adjusted its styling |
| 6d65c60 | Study regions: `regions.py` (score 60 x 60 m windows by relief and slope, pick flat / bumpy / green / sloped; OSM greens), region position sampling in `simulate.py`, `scripts/simulate_regions.py` | AI (requested change to the sampling plan; I approved the four regions from a preview) | Implemented it, previewed the regions on the DTM and orthophoto, flagged that "sloped" is only 3.5 deg and near the clubhouse |
| 9de01fe | Ran the region generation, `scripts/plot_regions.py` and `figures/study_regions.pdf`, status report update | AI | Ran it, wrote the figure script, reported coverage |
| 543a37c | E1 harness: `maps.py` (region loading with noisy poses, `GridMap` baseline, `NeuralHeightField` interface stub), `evaluate.py` (height/slope error by distance to nearest mapping position), `scripts/e1_map_quality.py` (results + figure), 3 tests | AI (non-core parts, as requested; the neural model and loss are mine to write) | Implemented it, ran it on the four regions, found that distance-to-position is confounded with the sensor's 1.8 m blind ring |
| d989ff2 | E1: bin by points per 0.25 m cell instead of distance; mapping-density sweep (5 / 10 / 20 m position spacing, same subsets for every map), fitted-map cache, primary (error vs spacing) and secondary (error vs points per cell) figures | AI (non-core, as requested) | Implemented and ran it; hid density bins with < 100 points after finding the ">200" bin is a few steep bank cells |
| 7a9c2fe | Add torch; `tests/test_neural_field.py` (6 interface tests on synthetic terrain at UTM-sized coordinates, skipped until `fit` is written) | n/a (tests; the model and loss are mine to write) | Wrote the tests; checked them with throwaway non-neural stand-ins outside the repo (exact answer passes all 6; a float32-UTM stand-in fails the finite-difference test) |

Skipped: checkpoint 7 (Open3D validation), dropped in the revised plan; noted as future work.
