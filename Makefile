PY := .venv/bin/python

.PHONY: setup data transform marts train all test

setup:            ## create virtualenv and install the project in editable mode
	python3 -m venv .venv
	$(PY) -m pip install --upgrade pip
	$(PY) -m pip install -r requirements.txt
	$(PY) -m pip install -e .

data:             ## run the full simulation -> data/raw/
	$(PY) scripts/generate_data.py --out data/raw --sample-out data/sample

transform:        ## stage 2: checks + cleaning + star schema -> data/processed/
	$(PY) scripts/build_model.py --raw data/raw --out data/processed --report reports/data_quality_report.md

marts:            ## Tableau tables (bags + flights) -> data/marts/  (run after `train`)
	$(PY) scripts/build_marts.py --processed data/processed --out data/marts

train:            ## stage 4: train + evaluate the risk model, export December scores
	$(PY) scripts/train_model.py --processed data/processed

all: data transform train marts   ## everything from scratch

test:             ## run unit tests
	$(PY) -m pytest -q
