#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
export PYTHONPATH=phase2/adaptstack/src
runner="${PHASE2_PYTHON:-.venv/bin/python}"
"$runner" -u phase2/week31/run.py
"$runner" phase2/week31/validate_week31.py --scope complete
"$runner" -m unittest discover -s phase2/week31/tests -q
