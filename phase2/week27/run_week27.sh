#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
export PYTHONPATH=phase2/adaptstack/src
runner="${PHASE2_PYTHON:-.venv/bin/python}"
if [[ "${1:-}" != --rotation-only ]]; then
  "$runner" -u -m adaptstack.training.distill.trials
  "$runner" -u -m adaptstack.training.distill.trials --reselect
  "$runner" -u -m adaptstack.training.distill.trajectories
fi
"$runner" -u phase2/week27/rotation.py
"$runner" phase2/week27/validate_week27.py --scope complete
"$runner" -m unittest discover -s phase2/week27/tests -q
