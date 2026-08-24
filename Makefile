.PHONY: install lint format test download-data zero-shot linear-probe lora results reproduce clean

PYTHON := python
DATA_DIR := data/proteingym
CONFIG_DATA := configs/data/starter_10.yaml
CONFIG_MODEL := configs/model/esm2_150m.yaml

install:
	pip install -e ".[dev]"
	pre-commit install

lint:
	ruff check src/ scripts/ tests/ app/
	black --check src/ scripts/ tests/ app/

format:
	ruff check --fix src/ scripts/ tests/ app/
	black src/ scripts/ tests/ app/

test:
	pytest tests/ -v

download-data:
	$(PYTHON) scripts/download_data.py --config $(CONFIG_DATA) --output-dir $(DATA_DIR)

zero-shot:
	$(PYTHON) scripts/run_zero_shot.py --config $(CONFIG_DATA) --model facebook/esm2_t30_150M_UR50D --data-dir $(DATA_DIR)

linear-probe:
	$(PYTHON) scripts/run_linear_probe.py \
		--data-config $(CONFIG_DATA) \
		--model-config $(CONFIG_MODEL) \
		--train-config configs/training/linear_probe.yaml

lora:
	$(PYTHON) scripts/run_lora.py \
		--data-config $(CONFIG_DATA) \
		--model-config $(CONFIG_MODEL) \
		--train-config configs/training/lora.yaml

results:
	$(PYTHON) scripts/make_results_table.py --results-dir results/

# Full pipeline from downloaded data to results table.
# Assumes make download-data has been run and data is present.
reproduce:
	$(PYTHON) -c "import torch, random, numpy; torch.manual_seed(42); random.seed(42); numpy.random.seed(42)"
	$(MAKE) zero-shot
	$(MAKE) linear-probe
	$(MAKE) lora
	$(MAKE) results

clean:
	find . -type d -name __pycache__ -exec rm -rf {} +
	find . -type f -name "*.pyc" -delete
	rm -rf .pytest_cache .ruff_cache
