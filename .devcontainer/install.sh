#!/bin/bash
set -e

sudo rm -f /etc/apt/sources.list.d/yarn.list

sudo apt-get update

# Packages used by vscode plugins (i.e., dev-dependencies).
sudo apt-get install -y graphviz socat default-jre

# The project uses uv for dependency management.
pip install --upgrade pip
pip install uv

# Installs project dependencies.
uv sync --dev

# .ssh setup.
sudo chown -R vscode:vscode /home/vscode/.ssh
chmod 700 /home/vscode/.ssh
chmod 400 /home/vscode/.ssh/id_ed25519

echo Done!
