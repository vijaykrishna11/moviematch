# MovieMatch commands. Full data: CONFIG=configs/ml32m.yaml (default).
# Data goes to $MOVIEMATCH_DATA_DIR (default ~/moviematch-data), never into this repo.
CONFIG ?= configs/ml32m.yaml
PY := uv run python
MM := $(PY) -m moviematch.cli
FIXTURE_DIR ?= /tmp/moviematch-fixture
MOVIEMATCH_DATA_DIR ?= $(HOME)/moviematch-data
SERVING_DIR ?= $(MOVIEMATCH_DATA_DIR)/artifacts/serving
WORKERS ?= 1

.PHONY: setup data validate etl sessions split-stats split baselines phase1 test-eval \
        tune-als retrieval candidates candidates-all phase2 train-ranker rank phase3 test-eval-phase2 \
        phase5 experiment export-serving check-serving api demo load-test docker-up docker-down \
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

tune-als:         ## ALS grid on the validation window (never on test)
	$(MM) tune-als --config $(CONFIG) --window val

retrieval:        ## Spark ALS variants on the validation window
	$(MM) retrieval --config $(CONFIG) --window val

candidates:       ## candidate union on the validation window, evaluated and saved
	$(MM) candidates --config $(CONFIG) --window val

candidates-all: candidates  ## also the rank window, which trains the Phase 3 ranker
	$(MM) candidates --config $(CONFIG) --window rank

phase2: retrieval candidates-all

train-ranker:     ## LambdaRank on the rank window's candidates
	$(MM) train-ranker --config $(CONFIG)

rank:             ## re-rank the validation candidates and evaluate the order
	$(MM) rank --config $(CONFIG) --window val

phase3: train-ranker rank

test-eval-phase2: ## the one-off Phase 2 run on the test window
	$(MM) retrieval --config $(CONFIG) --window test --final
	$(MM) candidates --config $(CONFIG) --window test --final

phase5:           ## Phase 5 experiments on validation; needs `uv sync --group stretch`
	$(MM) diversity --config $(CONFIG)
	$(MM) stretch-retrieval --config $(CONFIG) --tune
	$(MM) stretch-retrieval --config $(CONFIG)
	$(MM) signals --config $(CONFIG)
	$(PY) scripts/ann_benchmark.py --config $(CONFIG)

experiment:       ## Phase 6 simulated A/B test on validation; needs Phases 1 to 3
	$(MM) experiment --config $(CONFIG)

export-serving:   ## fit the models at the serving cutoff and write the API's bundle
	$(MM) export-serving --config $(CONFIG)

check-serving:    ## the serving path against the offline pipeline, for the demo users
	$(MM) check-serving --config $(CONFIG)

api:              ## the API on http://127.0.0.1:8000 (docs at /docs)
	OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 uv run uvicorn --factory \
		moviematch.serving.api:create_app --port 8000 --workers $(WORKERS)

demo:             ## the demo page on http://127.0.0.1:8501; needs the API
	uv run streamlit run app/streamlit_app.py --server.address 127.0.0.1 --server.port 8501

load-test:        ## latency and throughput of the running API
	$(PY) scripts/load_test.py --label $(WORKERS)-worker --out results/ml32m/serving

docker-up:        ## API and demo page in containers
	MOVIEMATCH_SERVING_DIR=$(SERVING_DIR) docker compose up --build --detach --wait

docker-down:
	MOVIEMATCH_SERVING_DIR=$(SERVING_DIR) docker compose down

test:
	uv run pytest

test-fast:        ## unit tests without Spark
	uv run pytest -m "not spark"

lint:
	uv run ruff check src tests scripts app
	uv run ruff format --check src tests scripts app
	uv run mypy

format:
	uv run ruff format src tests scripts app
	uv run ruff check --fix src tests scripts app

fixture:          ## synthetic MovieLens-format data (no real rows)
	$(PY) scripts/make_fixture.py $(FIXTURE_DIR)/raw/ml-32m

fixture-e2e: fixture  ## Phase 1 and Phase 2 pipelines on the synthetic fixture
	MOVIEMATCH_DATA_DIR=$(FIXTURE_DIR) $(MAKE) phase1 phase2 CONFIG=configs/fixture.yaml

clean-fixture:
	rm -rf /tmp/moviematch-fixture
