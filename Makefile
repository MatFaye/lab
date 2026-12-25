PYTHON ?= python3

.PHONY: verify test

verify:
	$(PYTHON) methods/multi-source-regression/reviewer/verify_tables.py --strict

test:
	PYTHONPATH=methods/multi-source-regression $(PYTHON) -m pytest -q methods/multi-source-regression/sap_evaluator/tests
	PYTHONPATH=methods/tabular-audit $(PYTHON) -m pytest -q methods/tabular-audit/tests
	PYTHONPATH=methods/sirna-audit $(PYTHON) -m pytest -q methods/sirna-audit/tests
