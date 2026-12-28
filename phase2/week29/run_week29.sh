#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
export PYTHONPATH=phase2/adaptstack/src
runner="${PHASE2_PYTHON:-.venv/bin/python}"
"$runner" -u phase2/week29/run.py
"$runner" phase2/week29/validate_week29.py --scope complete
"$runner" -m unittest discover -s phase2/week29/tests -q
