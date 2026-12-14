PY := ../../venv/bin/python

.PHONY: all figures tables pdf clean
all: tables pdf

tables:
	$(PY) scripts/build_tables.py

figures:
	$(PY) -W ignore scripts/make_report_figures.py

pdf:
	latexmk -pdf main.tex

clean:
	latexmk -C
