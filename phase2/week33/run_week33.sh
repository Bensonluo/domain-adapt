#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
export PYTHONPATH=phase2/adaptstack/src
runner="${PHASE2_PYTHON:-.venv/bin/python}"
export MPLCONFIGDIR="$PWD/runs/adaptstack/mpl" XDG_CACHE_HOME="$PWD/runs/adaptstack/cache"
"$runner" phase2/paper/figures/plot.py
work="$PWD/runs/adaptstack/paper"
mkdir -p "$work"
cp phase2/paper/{main.tex,references.bib} "$work"
(
  export TEXINPUTS="$PWD/phase2/paper//:"
  cd "$work"
  pdflatex -halt-on-error -interaction=nonstopmode main.tex
  bibtex main
  pdflatex -halt-on-error -interaction=nonstopmode main.tex
  pdflatex -halt-on-error -interaction=nonstopmode main.tex
)
cp "$work/main.pdf" phase2/paper/main.pdf
"$runner" phase2/week33/validate_week33.py --scope complete
"$runner" -m unittest discover -s phase2/week33/tests -q
