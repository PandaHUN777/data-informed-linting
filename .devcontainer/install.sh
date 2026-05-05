#!/bin/bash

pip install --upgrade pip
pip install poetry

poetry lock
poetry install

sudo apt-get update
sudo apt-get install graphviz -y
