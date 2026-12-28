#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
export PYTHONPATH=phase2/adaptstack/src
runner="${PHASE2_PYTHON:-.venv/bin/python}"
if [[ "${1:-}" == --rerun ]]; then
  "$runner" -u -m adaptstack.training.distill.trajectories
fi
"$runner" phase2/week28/validate_week28.py --scope complete
"$runner" -m unittest discover -s phase2/week28/tests -q
