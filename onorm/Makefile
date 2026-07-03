main: coverage benchmark

typecheck:
	poetry run pyright src/

lint:
	poetry run ruff check --fix && poetry run ruff format

test:
	PYTHONPATH=src poetry run pytest tests

coverage:
	PYTHONPATH=src poetry run coverage run --source=onorm -m pytest tests && poetry run coverage report -m && poetry run coverage html

build_readme: README.ipynb
	PYTHONPATH=src poetry run jupyter nbconvert --to markdown README.ipynb
	pandoc --from=markdown --to=rst --output=README README.md

benchmark: simulation/benchmark_results.md
	poetry run python simulation/benchmark_performance.py
