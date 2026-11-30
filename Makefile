PYTHON ?= python

.PHONY: install reproduce test prompts clean

install:            ## install pinned dependencies and the package
	$(PYTHON) -m pip install -r requirements.txt
	$(PYTHON) -m pip install --no-deps -e .

reproduce:          ## rebuild results/ from data/ (offline, about 1 minute)
	$(PYTHON) -m naranjo_bo.reproduce --out results

test:               ## check data integrity, prompts and that results/ is reproduced exactly
	$(PYTHON) -m pytest -q

prompts:            ## regenerate src/naranjo_bo/prompts.py from the notebook
	$(PYTHON) scripts/extract_prompts.py

clean:
	rm -rf .pytest_cache src/*.egg-info
