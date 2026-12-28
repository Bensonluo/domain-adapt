#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
export PYTHONPATH=phase2/adaptstack/src
runner="${PHASE2_PYTHON:-.venv/bin/python}"
"$runner" phase2/adaptstack/demo/app.py "$@"
"$runner" phase2/week32/validate_week32.py --scope complete
"$runner" -m unittest discover -s phase2/week32/tests -q
