# One-command reviewer checks. Run from the repository root after
#   pip install -r requirements.txt
#   make verify      -> 879 historical entries + rebuilt-panel rankings and paired estimates
#   make test        -> 200 + 63 + 52 = 315 passed
#   make replay-oof  -> check frozen predictions against outer test rosters
#   make figures     -> optional regeneration of Figures S2-S6 (matplotlib)
#   make verify-pdf  -> rebuild manuscript PDF and verify digest/claims/fonts
#   make notebooks   -> optional reviewer walkthroughs (see methods/multi-source-regression/REPRODUCIBILITY.md)
# Override the interpreter with, e.g., make test PYTHON=python3.12

PYTHON ?= python3
MSR := methods/multi-source-regression

.PHONY: verify test figures verify-pdf all check-python replay-oof notebooks

check-python:
	@$(PYTHON) -c 'import sys; sys.exit(0 if sys.version_info >= (3, 10) else "error: Python >= 3.10 required, found " + sys.version.split()[0] + "; rerun with make PYTHON=/path/to/python3.10+")'

verify: check-python
	$(PYTHON) $(MSR)/reviewer/verify_tables.py --strict
	$(PYTHON) $(MSR)/reviewer/verify_arm_c.py

test: check-python
	PYTHONPATH=$(MSR)/sap_evaluator/src $(PYTHON) -m pytest -q $(MSR)/sap_evaluator/tests
	PYTHONPATH=methods/tabular-audit $(PYTHON) -m pytest -q methods/tabular-audit/tests
	PYTHONPATH=methods/sirna-audit $(PYTHON) -m pytest -q methods/sirna-audit/tests

replay-oof: check-python
	PYTHONPATH=$(MSR)/sap_evaluator/src $(PYTHON) $(MSR)/reviewer/replay_public_oof.py

figures: check-python
	$(PYTHON) $(MSR)/manuscript/generate_figures_v120.py

verify-pdf: check-python
	$(PYTHON) $(MSR)/reviewer/verify_pdf.py

# Optional Jupyter and benchlint dependencies. Keep the checked-in outputs intact.
notebooks: check-python
	@set -e; for n in 01 02 03 04 05; do \
		set -- $(MSR)/reviewer/$${n}_*.ipynb; \
		if [ "$$#" -ne 1 ] || [ ! -f "$$1" ]; then echo "Expected one notebook for $$n" >&2; exit 1; fi; \
		$(PYTHON) -m nbconvert --execute --to notebook --stdout \
			--ExecutePreprocessor.timeout=600 "$$1" > /dev/null; \
	done

# Verification uses the archived vector figures and does not rewrite them.
all: verify test replay-oof verify-pdf
