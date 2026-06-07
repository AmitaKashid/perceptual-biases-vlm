.PHONY: install test generate run report clean

install:
	pip install -e .[dev]

test:
	pytest

generate:
	pbias generate --config configs/benchmark.yaml

run:
	pbias run --config configs/benchmark.yaml --mode replay

report:
	pbias report --trials data/results/reference_trials.csv --out reports/reference_report.md

clean:
	rm -rf .pytest_cache .ruff_cache build dist *.egg-info
