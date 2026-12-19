# cgai-terrain-localization

Terrain-relative localization for a ground robot on a golf course. The project compares two maps
of the ground, a **neural height field** (a small SIREN MLP, `h(x, y)`) and a **0.25 m bicubic
height grid**. Each one serves as the map for 4-DoF scan-to-map registration (x, y, z, yaw; roll
and pitch come from the IMU). The registration minimizes `Σ (z' − h(x', y'))²` with a
gradient-based optimizer, so it depends on how well the map represents the slope `∇h`.

Everything runs in simulation. An Ouster OS1-32 on a Clearpath Husky is ray-marched over the
Midnight Sun Golf Course 0.25 m aerial DTM, with 3 cm range noise and noisy mapping poses. There
are four 60 × 60 m study regions: **flat**, **bumpy**, **green** and **sloped**. The robot maps
each region from a 5 m grid of positions, and 10 m and 20 m spacings are subsets of those
positions. Each region is localized against with 30 scans.

![Study regions](figures/study_regions.png)

## Findings

The full write-up is in the paper (`paper/`, built by CI; see [below](#getting-the-pdf-from-ci)).

**Map quality: height is about equal, and the neural field's slope is much better once mapping is sparse.**
At 5 m spacing both maps have about 1 cm height RMSE. At 10 m the grid's slope error doubles to
1.8–2.2°, while the neural field's stays below 0.9°. At 20 m the height error is mixed: the two
maps are within a few mm on flat and green, and the neural field is worse on sloped (5.7 vs
4.5 cm).

![Error vs mapping spacing](figures/e1_spacing.png)

**Why: sparse cells.** The grid's slope error peaks at 1–2 mapping points per cell (2.6–3.4°) and
only matches the neural field above about 50 points per cell. The neural field's slope error stays
between 0.5° and 1.3° at every density, empty cells included. Sparse cells are common because the
sensor sees no ground within 1.8 m and its returns thin out quickly with range.

![Error vs points per cell](figures/e1_density.png)

**Memory: better at about 1/8 the size.** At 10 m spacing the default network (34 KiB) beats the
default 0.25 m grid (256 KiB) on both height and slope. Smaller grid cells make slope *worse*
(8–10° at 0.125 m), because each cell holds fewer points.

![Error vs memory](figures/e1_memory.png)

**Registration: the neural field converges far more reliably.** With the neural field, at least 97%
of trials succeed in every region, at both spacings and all five initial offsets. With the grid,
success drops as the offset grows. At 20 m spacing and the largest offset (4 m, 20°) it reaches
53% on flat and 23% on sloped. The neural field also converges faster: a median of 10–17
iterations (0.03–0.05 s), against 20–74 for the grid (0.10–0.35 s).

![Registration success vs initial offset](figures/e2_registration.png)

**Accuracy: about the same, and limited by the IMU.** When both maps converge, the grid is about
1 cm more accurate at 5 m spacing. At 20 m the neural field is more accurate on three of four
regions. The table gives the median translation error (cm) against the true pose, with exact roll
and pitch:

| Region | Grid, 5 m | Neural, 5 m | Grid, 20 m | Neural, 20 m |
|---|---|---|---|---|
| Flat   | 4.4 | 5.2 | 15.8 | 10.0 |
| Bumpy  | 1.9 | 2.7 | 13.1 | 9.5 |
| Green  | 4.2 | 5.5 | 11.5 | 9.2 |
| Sloped | 8.6 | 9.8 | 29.5 | 30.7 |

Adding 0.1° of roll and pitch noise raises the error to 7–22 cm at 5 m spacing for both maps. In
practice, IMU tilt error sets the accuracy, not the map.

**Terrain: bumpy is the easiest to localize against and uniformly sloped is the hardest.** A plain
slope constrains z but leaves translation along the contour nearly free. On sloped ground the
smallest eigenvalue of JᵀJ is lowest, and the grid fails most often. Noise in the grid's gradients
adds slope that the terrain doesn't have, which likely causes many of its failures.

![Observability](figures/e2_observability.png)

**Limitations and future work.** The project uses simulated scans with Gaussian noise only, so the
next step is real scans with real sensor noise. Two other directions: initialize the map from
survey data (the DTM) and update it from the robot's own scans, and use the map likelihood in a
particle filter that fuses odometry, IMU and GNSS (as in LocNDF).

### Reproducing

The data is gitignored and goes to `data/raw/` and `data/processed/`. Run in order:

```sh
uv run scripts/download_ground_truth.py   # Midnight Sun DTM + point cloud
uv run scripts/drivable_area.py           # open, drivable ground mask
uv run scripts/simulate_scans.py          # course-wide scans
uv run scripts/plot_scans.py              # -> figures/lidar_scans
uv run scripts/simulate_regions.py        # four study regions
uv run scripts/plot_regions.py            # -> figures/study_regions
uv run scripts/e1_map_quality.py          # -> figures/e1_spacing, e1_density
uv run scripts/e1_memory.py               # -> figures/e1_memory
uv run scripts/e2_registration.py         # -> figures/e2_registration, e2_observability (~9 min)
```

## Layout

```
.
├── pyproject.toml        # project metadata, dependencies, ruff config (managed by uv)
├── uv.lock               # exact pinned versions of every dependency (commit this)
├── src/terrain_localization/  # importable Python package
├── scripts/              # data download, simulation, experiments and figures
├── tests/                # pytest suite (uv run pytest)
├── docs/                 # status reports and notes
├── notebooks/            # marimo notebooks (plain .py files)
├── figures/              # generated figures; committed, included by the paper
├── data/raw/             # raw data; gitignored
├── paper/
│   ├── main.tex          # document skeleton: title, abstract, \input of sections
│   ├── preamble.tex      # package loading and settings
│   ├── macros.tex        # notation macros
│   ├── snippets.tex      # copy-paste LaTeX examples (not part of the paper)
│   ├── sections/         # one .tex file per section
│   ├── refs.bib          # bibliography database
│   └── latexmkrc         # latexmk build settings (output to paper/build/)
├── .github/workflows/    # CI: paper.yml (build PDF), lint.yml (ruff)
├── .pre-commit-config.yaml
└── Makefile
```

## Quickstart

Requires [uv](https://docs.astral.sh/uv/). Building the paper locally also needs a TeX
distribution with `latexmk` and `biber` (e.g. MacTeX / TeX Live); otherwise rely on CI.

```sh
make setup      # install Python 3.12 env + dev tools, install git pre-commit hook
make notebook   # open notebooks/hello.py in marimo
make paper      # build paper/build/main.pdf
make lint       # ruff check + format check (same as CI)
make format     # auto-fix lint issues and format code
make clean      # remove LaTeX build outputs
```

## Getting the PDF from CI

Every push and pull request builds the paper in the **paper** workflow.

1. Open the repo's **Actions** tab and click the latest **paper** run (or click the check on a PR).
2. The run summary shows the page count (with a warning if it exceeds 4 pages).
3. Under **Artifacts** at the bottom of the summary, download **paper-pdf** (a zip containing
   `main.pdf`).

With the GitHub CLI: `gh run download --name paper-pdf`.
