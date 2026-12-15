# Handoff: E2 (scan-to-map registration)

Paste this into a fresh session to continue. Written 2026-12-13, evening ET.

You're picking up a course project mid-stream: terrain-relative localization for a
ground robot on a golf course, repo at the current directory (uv, ruff, pytest;
package in src/terrain_localization/). The paper is due Monday 2026-12-14, 11:59 pm ET.

## Rules (from the user's course AI policy; follow strictly)
- The user writes the CORE logic: the neural height field's model and loss (E1, done),
  and the registration residual and pose optimization (E2, next). For those you write
  tests and scaffolding, review their code like a careful reviewer, and give hints
  (hint first, then a smaller hint, the answer only if asked). Never write that logic
  yourself.
- You may build supporting code (loading, baselines, evaluation, plots, CLIs).
- Never write paper text.
- Log every commit in AI_USE.md (commit, change, who wrote the core logic, what the AI
  did). Fill in the hash after committing.
- Work on a branch, small commits with readable messages, ending with
  "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>". Don't merge unless asked.
- After each step: commit, then report in at most 5 lines (what was built, anything
  surprising, what in the diff to look at). Keep going unless a decision is needed.
- If the user asks you to explain part of a diff, keep it plain and short.

## State
- main has the LiDAR simulator (PR #7, merged).
- Branch `e1-map-quality` (pushed, not merged, no PR yet) has E1 complete. Branch E2
  from it, since E2 needs the neural field. Ask the user whether to open a PR for E1.
- Read docs/lidar_simulator_status.md (simulator results and parameters, and the E1
  section), AI_USE.md, and notes.txt sections 10-11. A shared copy of the status
  report is a Claude Doc: https://claude.ai/artifact/RFVerDCTURx6PDv6iefYfy
- A `paper` branch is checked out as a worktree in .claude/worktrees/paper. Leave it alone.
- Tests: `uv run pytest` (42 pass, ~30 s). Lint: ruff via pre-commit.

## Data (gitignored, in data/processed/regions/)
- `{flat,bumpy,green,sloped}_{mapping,localization}.npz`: four 60 x 60 m study regions.
  The course-wide sets data/processed/scans_*.npz are superseded; don't use them.
- Mapping: 5 m position grid, 2 headings, noisy poses (0.02 m, 0.1 deg).
  `maps.load_region(name)` returns the world points (noisy poses), cropped to the region
  plus 2 m (`MAP_MARGIN`).
- Localization: 30 positions per region, >= 1.5 m from mapping positions, 1 heading,
  TRUE poses only (no noise added). Keys: `poses_true` (30, 6: x, y, z, roll, pitch,
  yaw), `points_sensor` (sensor frame, ~16k points per scan), `scan_offsets` (31,),
  `ranges`, `beam_index`, `azimuth_index`, `params_json` (Husky, region). Sensor ->
  world: `maps.scan_to_world(s, poses, Husky(**params["husky"]))`.

## E1 results (done)
- Maps: `GridMap` (0.25 m cells, bicubic) and `NeuralHeightField` (SIREN by the user,
  w0 15, 64 x 2, 3000 Adam steps, ~9 s per fit on CPU; region-local inputs in [-1, 1];
  `height(x, y)`, `gradient(x, y)` in world units, gradient by autograd).
- `scripts/e1_map_quality.py` (spacing sweep 5/10/20 m; fits cached in
  data/processed/e1/cache/, keyed by parameters and input points; seed 0) and
  `scripts/e1_memory.py` (error vs. memory).
- Neural vs grid: slope error lower everywhere (2-3x at 10 m spacing); height about
  equal at 5 m, better at 10 m, mixed at 20 m (sloped 20 m: 5.7 vs 4.5 cm). The 64-wide
  network is 33.5 KiB vs 256 KiB for the 0.25 m grid.
- Open decision for the user: E1 compares against the 0.25 m grid, but at 10 m spacing
  a 1 m grid is more accurate (1.4-1.9 vs 2.0-2.5 cm). Keep 0.25 m or use the best
  cell size per spacing?

## Findings to keep in mind
- Error is binned by mapping points per 0.25 m cell, not distance to the nearest mapping
  position: the OS1-32's lowest beam reaches the ground 1.8 m out, so ground near a robot
  is the least observed.
- The grid's slope error at low density is driven by noisy 1-2 point cells.
- Patch uniqueness (notes.txt section 10): no aliasing within +-20 m, lobes ~2:1
  elongated, ~8-9% of locations ridge-like (one direction weakly constrained).
  Relevant to E2's x-y observability.
- Simulator limitations (for the paper's conclusion; the user writes it): no Open3D
  validation; trees don't block rays; the 1 cm minimum step can skip contacts shorter
  than 1 cm; the OS1-32 beam layout is assumed uniform.

## Next: E2
Scan-to-map registration of the localization scans against each map (grid and neural):
from a perturbed initial pose, recover the true pose. The residual and the pose
optimization are the user's; agree the design with them first (which pose parameters
are estimated, e.g. x, y, yaw with z/roll/pitch from the terrain, or all 6).

Supporting pieces the AI may build (confirm the list with the user before starting):
- Loading localization scans per region; initial-pose perturbations (seeded; e.g.
  several magnitudes in x-y and yaw) for each of the 30 scans.
- A `register(map, scan_points_sensor, initial_pose)` interface stub for the user, the
  same way `NeuralHeightField` was stubbed, plus tests on synthetic terrain (a plane is
  unobservable in x-y; a bump is not), checked against throwaway stand-ins outside the repo.
- Evaluation: position and yaw error after registration, convergence rate (threshold to
  agree with the user), time per scan; grid vs. neural, per region and mapping spacing.
- Script and figures, following scripts/e1_map_quality.py (cache, results JSON, same
  colors and panel style).
