#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
export PYTHONPATH=phase2/adaptstack/src
runner="${PHASE2_PYTHON:-.venv/bin/python}"
"$runner" -m adaptstack.inference.vllm_deploy.runner "$@"
"$runner" phase2/week25/validate_week25.py --scope complete
"$runner" -m unittest discover -s phase2/week25/tests -q
