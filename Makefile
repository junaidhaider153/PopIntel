# Windows note: `make` is not installed by default. Use WSL2 (recommended) or run the commands in each target directly.
.PHONY: download-un install install-min install-ml lint format type test test-fast test-eval check gate ingest build-sample benchmark serve ui demo mcp cov clean

PYTHON ?= python

download-un:        ## check the URLs first, then download (resumable)
	$(PYTHON) scripts/download_un_wpp.py --check
	$(PYTHON) scripts/download_un_wpp.py

install:            ## everything (fresh clone / CI)
	$(PYTHON) -m pip install -e ".[all]"

install-min:        ## Slices 1-2 only: base + dev (+ api/ui when you reach Slice 2)
	$(PYTHON) -m pip install -e ".[dev]"

install-ml:
	$(PYTHON) -m pip install -e ".[ml,dev]"

lint:
	ruff check src tests scripts
	ruff format --check src tests scripts

format:
	ruff format src tests scripts

type:
	mypy src

check:              ## cross-file consistency (configs, SQL, docs, skills, rules)
	$(PYTHON) scripts/check_consistency.py

test:
	pytest tests/unit tests/integration -m "not needs_llm"

test-fast:
	pytest tests/unit -m "not slow and not needs_data and not needs_llm"

test-eval:
	pytest tests/evals -m "eval"

gate:               ## the standard phase exit gate
	$(MAKE) check
	$(MAKE) lint
	$(MAKE) type
	$(MAKE) test-fast

cov:
	pytest tests/unit tests/integration -m "not needs_llm and not needs_data" --cov=popintel --cov-report=term-missing

ingest:
	popintel ingest --sample

build-sample:       ## run once after a --full ingest; commit data/sample/
	popintel build-sample

benchmark:
	popintel benchmark --config configs/modeling.yaml

serve:
	popintel serve --host 127.0.0.1 --port 8000

ui:
	streamlit run src/popintel/ui/app.py

demo:               ## API + UI together (convenience wrapper added in Slice 2)
	popintel demo

mcp:
	popintel mcp

clean:
	rm -rf .pytest_cache .mypy_cache .ruff_cache htmlcov .coverage dist build *.egg-info
