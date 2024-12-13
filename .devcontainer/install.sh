#!/bin/bash

pip install --upgrade pip
pip install poetry

poetry lock --no-update
poetry install

poetry build
pip install ./dist/dille-0.1.0.tar.gz

poetry run pytest .
