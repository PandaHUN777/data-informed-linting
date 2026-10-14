build_run: build run

build:
	uv build
	uv pip install --python .venv/bin/python ./dist/dille-0.12.0.tar.gz

run:
	uv run pylint --load-plugins=dille --enable=non-unique-returns ./dille/tests/resources/simple_svm.py

lint:
	# Runs black checker
	uv run black --check dille tests
	# Runs flake8 using the config file
	uv run flake8 dille tests --count --select=E9,F63,F7,F82 --show-source --statistics
	uv run flake8 dille tests --count --exit-zero --statistics

profile:
	uv run pytest tests --profile-svg

test:
	uv run pytest .

metrics:
	uv run python ./scripts/project_complexity/update_complexity_metrics.py

clean:
	uv run isort dille tests
	uv run black dille tests
