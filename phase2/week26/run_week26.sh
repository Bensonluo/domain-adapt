#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
export PYTHONPATH=runs/adaptstack/verl-lib:phase2/adaptstack/src
export RAY_USAGE_STATS_ENABLED=0 WANDB_MODE=disabled ADAPTSTACK_VERL=1
runner="${PHASE2_PYTHON:-.venv/bin/python}"
"$runner" phase2/week26/run.py
"$runner" phase2/week26/validate_week26.py --scope complete
"$runner" -m unittest discover -s phase2/week26/tests -q
