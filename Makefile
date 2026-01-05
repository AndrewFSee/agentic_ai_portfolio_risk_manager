# =============================================================================
# Makefile for Portfolio Risk Agent
# =============================================================================

.PHONY: help install install-dev lint format test test-unit test-integration \
        test-cov clean data backtest run typecheck docs

# Default target
help:
	@echo "Portfolio Risk Agent - Available Commands"
	@echo "=========================================="
	@echo ""
	@echo "Setup:"
	@echo "  install        Install production dependencies with uv"
	@echo "  install-dev    Install all dependencies including dev"
	@echo "  install-research Install research dependencies (gpt-researcher)"
	@echo ""
	@echo "Code Quality:"
	@echo "  lint           Run ruff linter"
	@echo "  format         Format code with ruff"
	@echo "  typecheck      Run mypy type checking"
	@echo ""
	@echo "Testing:"
	@echo "  test           Run all tests"
	@echo "  test-unit      Run unit tests only"
	@echo "  test-integration Run integration tests only"
	@echo "  test-cov       Run tests with coverage report"
	@echo ""
	@echo "Data & Pipeline:"
	@echo "  data           Download and process data"
	@echo "  features       Generate features from processed data"
	@echo ""
	@echo "Backtesting:"
	@echo "  backtest       Run full backtest with default config"
	@echo "  backtest-quick Run quick backtest (last 1 year)"
	@echo ""
	@echo "Misc:"
	@echo "  clean          Remove build artifacts and cache"
	@echo "  docs           Generate documentation"

# =============================================================================
# SETUP
# =============================================================================

install:
	uv sync

install-dev:
	uv sync --all-extras

install-research:
	uv sync --extra research

# =============================================================================
# CODE QUALITY
# =============================================================================

lint:
	uv run ruff check src/ tests/

format:
	uv run ruff format src/ tests/
	uv run ruff check --fix src/ tests/

typecheck:
	uv run mypy src/

# =============================================================================
# TESTING
# =============================================================================

test:
	uv run pytest tests/ -v

test-unit:
	uv run pytest tests/ -v -m "unit"

test-integration:
	uv run pytest tests/ -v -m "integration"

test-cov:
	uv run pytest tests/ -v --cov=src --cov-report=html --cov-report=term

# =============================================================================
# DATA PIPELINE
# =============================================================================

data:
	uv run python -m src.main data download --config config/default.yaml
	uv run python -m src.main data process --config config/default.yaml

features:
	uv run python -m src.main data features --config config/default.yaml

# =============================================================================
# BACKTESTING
# =============================================================================

backtest:
	uv run python -m src.main backtest run --config config/default.yaml

backtest-quick:
	uv run python -m src.main backtest run --config config/default.yaml --quick

# =============================================================================
# MISC
# =============================================================================

clean:
	rm -rf build/
	rm -rf dist/
	rm -rf *.egg-info/
	rm -rf .pytest_cache/
	rm -rf .mypy_cache/
	rm -rf .ruff_cache/
	rm -rf htmlcov/
	rm -rf .coverage
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true

docs:
	@echo "Documentation is in docs/ folder (markdown)"
	@echo "For rendered docs, consider using mkdocs or sphinx"
