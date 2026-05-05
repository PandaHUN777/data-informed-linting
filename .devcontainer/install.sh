#!/bin/bash
set -e

sudo rm -f /etc/apt/sources.list.d/yarn.list

sudo apt-get update
sudo apt-get install -y graphviz socat


pip install --upgrade pip
pip install poetry

poetry config virtualenvs.in-project true

poetry lock
poetry install --no-interaction
