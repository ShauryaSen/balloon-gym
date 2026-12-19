PYTHON ?= ../.venv/bin/python
INPUTS = main.tex missions.tex references.bib rlj.sty rlj.bst
.PHONY: all evidence
all: outline.pdf balloongym-overleaf.zip

outline.pdf: $(INPUTS)
	latexmk -pdf -halt-on-error -interaction=nonstopmode -outdir=.build main.tex
	cp .build/main.pdf $@

balloongym-overleaf.zip: $(INPUTS)
	rm -f $@.tmp
	zip -q $@.tmp $(INPUTS)
	mv $@.tmp $@

evidence:
	$(PYTHON) layers/layers.py
	$(PYTHON) evidence/station.py
	$(PYTHON) pilot/build.py
	$(PYTHON) transfer/build.py
	$(PYTHON) transfer/hours.py
	$(PYTHON) fidelity/build.py
