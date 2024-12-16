build_run: build run_linter

build:
	poetry build
	pip install ./dist/dille-0.1.0.tar.gz

run_linter:
	pylint --load-plugins=dille --enable=non-unique-returns ./dille/tests/resources/simple_svm.py

test:
	poetry run pytest .
