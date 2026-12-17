PYTHON ?= ../.venv/bin/python
INPUTS = main.tex references.bib rlj.sty rlj.bst layers/layers.pdf evidence/station.pdf pilot/pilot.tex transfer/transfer.tex transfer/hours.pdf
INPUTS += fidelity/appendix.tex fidelity/planner.csv fidelity/learner.csv fidelity/README.md
INPUTS += weather/README.md weather/era5_train.json weather/era5_val.json weather/era5_test_coarse.json weather/july-resolution.json
INPUTS += sondes/README.md sondes/fetch.py sondes/compare.py sondes/data/sondes.csv sondes/data/matched.csv sondes/data/summary.txt
INPUTS += missions/july.json annual/steps.csv annual/hours.pdf annual/results.csv annual/README.md annual/annual.tex annual/analyze.py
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
