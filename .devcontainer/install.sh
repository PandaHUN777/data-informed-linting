#!/bin/bash

pip install --upgrade pip
pip install poetry

poetry lock
poetry install
