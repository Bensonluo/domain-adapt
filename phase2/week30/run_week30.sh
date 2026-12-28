#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
export PYTHONPATH=phase2/adaptstack/src
runner="${PHASE2_PYTHON:-.venv/bin/python}"
if [[ "${1:-}" == --rerun ]]; then
  "$runner" -u -m adaptstack.training.distill.trials
  "$runner" -u -m adaptstack.training.distill.trials --reselect
  "$runner" -u phase2/week27/rotation.py
fi
"$runner" phase2/week30/validate_week30.py --scope complete
"$runner" -m unittest discover -s phase2/week30/tests -q
