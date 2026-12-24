#!/usr/bin/env bash
# Rebuild the Python environment (Python 3.12) from the pins in requirements.txt.
set -e
cd "$(dirname "$0")"
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt
