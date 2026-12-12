# MovieMatch commands. Full data: CONFIG=configs/ml32m.yaml (default).
# Data goes to $MOVIEMATCH_DATA_DIR (default ~/moviematch-data), never into this repo.
CONFIG ?= configs/ml32m.yaml
PY := uv run python
MM := $(PY) -m moviematch.cli
FIXTURE_DIR ?= /tmp/moviematch-fixture

.PHONY: setup data validate etl sessions split-stats split baselines phase1 test-eval \
        test test-fast lint format fixture fixture-e2e clean-fixture

setup:            ## create the pinned Python 3.12 environment from uv.lock
	uv sync --frozen

data:             ## download ml-32m.zip, verify MD5s, extract outside the repo
	$(MM) download --config $(CONFIG)

validate:         ## schema, range, duplicate and join-coverage checks
	$(MM) validate --config $(CONFIG)

etl:              ## cleaned, partitioned Parquet + manifest
	$(MM) etl --config $(CONFIG)

sessions:         ## how much of the data arrives in rating bursts
	$(MM) sessions --config $(CONFIG)

split-stats:      ## monthly counts and the cutoffs the current config would use
	$(MM) split-stats --config $(CONFIG)

split:            ## queries and labels for the rank, val and test windows
	$(MM) split --config $(CONFIG)

baselines:        ## popularity and item-item on the validation window
	$(MM) baselines --config $(CONFIG) --window val

phase1: validate etl sessions split baselines

test-eval:        ## the one-off run on the test window, for the frozen configuration
	$(MM) baselines --config $(CONFIG) --window test --final

test:
	uv run pytest

test-fast:        ## unit tests without Spark
	uv run pytest -m "not spark"

lint:
	uv run ruff check src tests scripts
	uv run ruff format --check src tests scripts
	uv run mypy

format:
	uv run ruff format src tests scripts
	uv run ruff check --fix src tests scripts

fixture:          ## synthetic MovieLens-format data (no real rows)
	$(PY) scripts/make_fixture.py $(FIXTURE_DIR)/raw/ml-32m

fixture-e2e: fixture  ## whole Phase 1 pipeline on the synthetic fixture
	MOVIEMATCH_DATA_DIR=$(FIXTURE_DIR) $(MAKE) phase1 CONFIG=configs/fixture.yaml

clean-fixture:
	rm -rf /tmp/moviematch-fixture
