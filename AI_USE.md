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
| (cp3) | Checkpoint 3: `march_ray` and `bisect_hit` | Me | Wrote the tests (checked against a throwaway reference), reviewed five rounds of my code with hints, applied two lint-only fixes at my request (moved a comment; step uses the stored gap `f` instead of re-evaluating it, same value). Same commit: AI-written `SlopeTiles` (per-tile slope bound, checkpoint 4) |
