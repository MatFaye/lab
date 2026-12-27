# One-command reviewer checks. Run from the repository root after
#   pip install -r requirements.txt
#   make verify      -> 801/801 numerical entries matched (Tables 1-10, S1-S7 incl. S6 & Arm A/B 5-model)
#   make test        -> 190 + 63 + 52 = 305 passed
#   make figures     -> regenerate vector Figures 2-6 from archived outputs
#   make verify-pdf  -> rebuild manuscript PDF and verify digest/claims/fonts
# Override the interpreter with, e.g., make test PYTHON=python3.12

PYTHON ?= python3
MSR := methods/multi-source-regression

.PHONY: verify test figures verify-pdf all check-python

check-python:
	@$(PYTHON) -c 'import sys; sys.exit(0 if sys.version_info >= (3, 10) else "error: Python >= 3.10 required, found " + sys.version.split()[0] + "; rerun with make PYTHON=/path/to/python3.10+")'

verify: check-python
	$(PYTHON) $(MSR)/reviewer/verify_tables.py --strict

test: check-python
	PYTHONPATH=$(MSR)/sap_evaluator/src $(PYTHON) -m pytest -q $(MSR)/sap_evaluator/tests
	PYTHONPATH=methods/tabular-audit $(PYTHON) -m pytest -q methods/tabular-audit/tests
	PYTHONPATH=methods/sirna-audit $(PYTHON) -m pytest -q methods/sirna-audit/tests

figures: check-python
	$(PYTHON) $(MSR)/manuscript/generate_figures_v120.py

verify-pdf: check-python
	$(PYTHON) $(MSR)/reviewer/verify_pdf.py

all: verify test figures verify-pdf
