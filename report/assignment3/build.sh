#!/usr/bin/env bash
# Build the Assignment #3 report: regenerate every number and table from results/, then compile.
# Run from anywhere; requires the project venv (../../venv) and a TeX Live installation with latexmk.
set -euo pipefail
cd "$(dirname "$0")"
PY=../../venv/bin/python
"$PY" scripts/build_tables.py
if [[ "${1:-}" == "--figures" ]]; then
  "$PY" -W ignore scripts/make_report_figures.py
fi
latexmk -pdf main.tex
