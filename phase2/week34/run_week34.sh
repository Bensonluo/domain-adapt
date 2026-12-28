#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
export PYTHONPATH=phase2/adaptstack/src
runner="${PHASE2_PYTHON:-.venv/bin/python}"
for w in {25..33}; do
  "$runner" "phase2/week$w/validate_week$w.py" --scope complete
done
"$runner" phase2/week34/validate_week34.py --scope complete
"$runner" -m unittest discover -s phase2/week34/tests -q
