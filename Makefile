# One-command reviewer checks. Run from the repository root after
#   pip install -r requirements.txt
#   make verify   -> 538/538 numerical entries matched
#   make test     -> 190 + 63 + 52 = 305 passed
# Override the interpreter with, e.g., make test PYTHON=python3.12

PYTHON ?= python3
MSR := methods/multi-source-regression

.PHONY: verify test check-python

check-python:
	@$(PYTHON) -c 'import sys; sys.exit(0 if sys.version_info >= (3, 10) else "error: Python >= 3.10 required, found " + sys.version.split()[0] + "; rerun with make PYTHON=/path/to/python3.10+")'

verify: check-python
	$(PYTHON) $(MSR)/reviewer/verify_tables.py --strict

test: check-python
	PYTHONPATH=$(MSR)/sap_evaluator/src $(PYTHON) -m pytest -q $(MSR)/sap_evaluator/tests
	PYTHONPATH=methods/tabular-audit $(PYTHON) -m pytest -q methods/tabular-audit/tests
	PYTHONPATH=methods/sirna-audit $(PYTHON) -m pytest -q methods/sirna-audit/tests
