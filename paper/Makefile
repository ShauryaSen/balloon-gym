# make            build main.pdf
# make figures    redraw the figures from the data
# make tables     print the numbers in Tables 3-8
PYTHON ?= ../.venv/bin/python
FIGURES = figures/fidelity-transfer.pdf figures/training-winds.pdf figures/throughput.pdf
DATA = tables.py $(wildcard scores/*.csv benchmark/*.json)

.PHONY: all figures tables
all: main.pdf

main.pdf: main.tex references.bib rlj.sty rlj.bst $(FIGURES) $(wildcard figures/*.pdf)
	latexmk -pdf -halt-on-error -interaction=nonstopmode -outdir=.build main.tex
	cp .build/main.pdf $@

figures: $(FIGURES)

$(FIGURES): %.pdf: %.py $(DATA)
	$(PYTHON) $<

tables:
	$(PYTHON) tables.py
