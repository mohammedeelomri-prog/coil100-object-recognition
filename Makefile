PYTHON := .venv/bin/python

.PHONY: prepare eda quick test lint app environment
prepare:
	PYTHONPATH=. $(PYTHON) scripts/prepare_dataset.py
eda: prepare
	PYTHONPATH=. $(PYTHON) scripts/analyze_dataset.py
quick: prepare
	PYTHONPATH=. $(PYTHON) scripts/train_all.py --mode quick
test:
	PYTHONPATH=. $(PYTHON) -m pytest -q
lint:
	PYTHONPATH=. $(PYTHON) -m ruff check src scripts app tests
app:
	PYTHONPATH=. $(PYTHON) -m streamlit run app/streamlit_app.py
environment:
	PYTHONPATH=. $(PYTHON) scripts/check_environment.py
