.PHONY: setup lint format paper clean notebook

setup:
	uv sync --group dev
	uv run pre-commit install

lint:
	uv run ruff check .
	uv run ruff format --check .

format:
	uv run ruff check --fix .
	uv run ruff format .

paper:
	cd paper && latexmk main.tex

clean:
	cd paper && latexmk -C main.tex
	rm -rf paper/build

notebook:
	uv run marimo edit notebooks/hello.py
