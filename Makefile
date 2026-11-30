PY := .venv/bin/python

.PHONY: setup data transform test

setup:            ## create virtualenv and install the project in editable mode
	python3 -m venv .venv
	$(PY) -m pip install --upgrade pip
	$(PY) -m pip install -r requirements.txt
	$(PY) -m pip install -e .

data:             ## run the full simulation -> data/raw/
	$(PY) scripts/generate_data.py --out data/raw --sample-out data/sample

transform:        ## stage 2: checks + cleaning + star schema -> data/processed/
	$(PY) scripts/build_model.py --raw data/raw --out data/processed --report reports/data_quality_report.md

test:             ## run unit tests
	$(PY) -m pytest -q
