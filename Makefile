# ═══════════════════════════════════════════════════════════
#  Borehole Georeferencer — Makefile
# ═══════════════════════════════════════════════════════════
.DEFAULT_GOAL := help
.PHONY: help install install-dev test test-fast test-all lint format \
        serve inspect batch clean docker-build docker-up docker-down

PYTHON  := python3
PIP     := pip3
PROJECT := borehole_georef
PORT    := 8000

# ── Setup ────────────────────────────────────────────────

help:            ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) \
	  | awk 'BEGIN{FS=":.*?## "}{printf "  \033[36m%-18s\033[0m %s\n",$$1,$$2}'

install:         ## Install production dependencies
	$(PIP) install -r requirements.txt

install-dev:     ## Install dev dependencies (includes pytest, black, ruff)
	$(PIP) install -r requirements.txt
	$(PIP) install pytest pytest-asyncio black ruff httpx

# ── Testing ──────────────────────────────────────────────

test-fast:       ## Run fast unit tests only (no fixtures, no API)
	pytest tests/test_transform.py tests/test_north_arrow.py \
	       tests/test_footprint.py -v --tb=short

test:            ## Run all offline tests (requires drawing fixtures)
	pytest tests/ -m "not api" -v --tb=short

test-all:        ## Run full test suite including API tests
	pytest tests/ -v --tb=short

test-cov:        ## Run tests with coverage report
	pytest tests/ -m "not api" --cov=$(PROJECT) \
	  --cov-report=html --cov-report=term-missing

# ── Code quality ─────────────────────────────────────────

lint:            ## Run ruff linter
	ruff check . --ignore E501

format:          ## Auto-format with black
	black . --line-length 100

# ── Running ──────────────────────────────────────────────

serve:           ## Start web UI server on PORT (default: 8000)
	$(PYTHON) -m $(PROJECT) serve --port $(PORT) --reload

inspect:         ## Inspect a drawing (set DRAWING= env var)
	$(PYTHON) -m $(PROJECT) inspect $(DRAWING)

gcp:             ## Interactive GCP picker (set DRAWING=)
	$(PYTHON) -m $(PROJECT) gcp $(DRAWING) --output gcps.json

batch:           ## Batch process drawings (set DIR= and CITY=)
	$(PYTHON) -m $(PROJECT) batch $(DIR) --city "$(CITY)" --output data/outputs/

# ── Docker ───────────────────────────────────────────────

docker-build:    ## Build Docker image
	docker build -t borehole-georef:latest .

docker-up:       ## Start services with docker-compose
	docker compose up -d

docker-down:     ## Stop docker-compose services
	docker compose down

docker-logs:     ## Tail docker-compose logs
	docker compose logs -f app

# ── Cleanup ──────────────────────────────────────────────

clean:           ## Remove caches, outputs, tile cache
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	find . -name "*.pyc" -delete 2>/dev/null || true
	rm -rf data/tile_cache data/outputs .pytest_cache htmlcov .coverage

clean-tiles:     ## Remove only tile cache (preserves outputs)
	rm -rf data/tile_cache

setup-dirs:      ## Create required data directories
	mkdir -p data/raw data/processed data/outputs data/tile_cache \
	         data/tile_cache/overpass data/tile_cache/drawing
