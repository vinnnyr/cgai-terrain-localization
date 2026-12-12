# cgai-terrain-localization

## Layout

```
.
├── pyproject.toml        # project metadata, dependencies, ruff config (managed by uv)
├── uv.lock               # exact pinned versions of every dependency (commit this)
├── src/terrain_localization/  # importable Python package
├── scripts/              # analysis scripts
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
