#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
export PYTHONPATH="phase2/adaptstack/src"
runner="${PHASE2_PYTHON:-.venv/bin/python}"
"$runner" -u -m adaptstack.training.distill.opd "$@"
"$runner" phase2/week24/validate_week24.py --scope complete
