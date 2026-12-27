#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
export PYTHONPATH="phase2/adaptstack/src"
runner="${PHASE2_PYTHON:-.venv/bin/python}"
"$runner" -u phase2/week23/run.py "$@"
"$runner" phase2/week23/validate_week23.py --scope complete
