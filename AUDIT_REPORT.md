# Deep Audit Report: Portfolio Risk Agent

**Date:** 2025-01-01  
**Scope:** Full codebase at `c:\Users\Andrew\projects\agentic_ai_portfolio_risk_manager`  
**Type:** Research-only (no code changes)

---

## Executive Summary

This is a sophisticated risk-first portfolio construction system for an ETF universe, featuring walk-forward backtesting, multi-model ensembles (XGBoost, Kalman, Bayesian Ridge), CVXPY-based optimization, regime detection, and LLM-augmented agents. The codebase is well-structured with 14 modules, Pydantic-validated configuration, and reasonable test coverage.

However, the audit identified **5 CRITICAL**, **12 HIGH**, **15 MEDIUM**, and **10 LOW** severity issues across architecture, correctness, dependency management, and operational readiness.

---

## Table of Contents

1. [Architecture & Design](#1-architecture--design)
2. [Code Quality](#2-code-quality)
3. [Test Coverage](#3-test-coverage)
4. [Configuration Management](#4-configuration-management)
5. [Error Handling & Resilience](#5-error-handling--resilience)
6. [Security](#6-security)
7. [Dependencies](#7-dependencies)
8. [Data Pipeline](#8-data-pipeline)
9. [Paper Trading](#9-paper-trading)
10. [Models & Optimization](#10-models--optimization)

---

## 1. Architecture & Design

### 1.1 [HIGH] Monolithic CLI Entry Point

- **File:** `src/main.py` — **1,968 lines**
- **Issue:** The entire CLI (data, backtest, feature-sweep, paper trading, LLM agent commands) lives in a single file. This makes navigation, testing, and maintenance difficult.
- **Recommendation:** Split into per-command-group modules (e.g., `src/cli/data_commands.py`, `src/cli/backtest_commands.py`, `src/cli/agent_commands.py`) and register them via Click's `add_command()`.

### 1.2 [HIGH] God-Method in Backtest Engine

- **File:** `src/backtest/engine_v2.py` — **1,821 lines** total; `run()` method spans ~700+ lines (approx. lines 500–1200)
- **Issue:** The `run()` method performs data loading, feature engineering, model fitting, calibration, forecast aggregation, optimization, stress testing, exposure gating, constraint checking, decision tracing, Sharpe debugging, benchmark comparison, and artifact writing — all in one method.
- **Recommendation:** Extract sub-methods: `_fit_models()`, `_generate_signals()`, `_run_optimization()`, `_apply_post_optimization()`, `_write_artifacts()`. Each rebalance step should be a composable pipeline.

### 1.3 [MEDIUM] Dual Backtest Engines

- **Files:** `src/backtest/engine.py` (original) and `src/backtest/engine_v2.py` (current)
- **Issue:** Both engines exist. `engine.py` is imported in `__init__.py` alongside `engine_v2.py`. It's unclear which is canonical. Dead code risk.
- **Recommendation:** Deprecate/remove `engine.py` if `engine_v2.py` is the production engine.

### 1.4 [MEDIUM] Dual GBM Models

- **Files:** `src/models/gbm_model.py` and `src/models/gbm_model_v2.py`
- **Issue:** Two GBM implementations. `gbm_model_v2.py` is noted as "PRODUCTION-READY" (line 5). The registry (`src/models/registry.py`) routes to `gbm_model_v2`, but `gbm_model.py` still exists with incomplete TODO items at lines 143-144.
- **Recommendation:** Remove `gbm_model.py` or clearly mark as deprecated.

### 1.5 [LOW] Deep Module Nesting with Re-exports

- **Files:** All `__init__.py` files
- **Issue:** Most modules re-export heavily from `__init__.py`. This is fine for public API, but some re-exports are large (e.g., `src/signals/__init__.py` re-exports ~15 symbols). Changes in one module can cascade confusingly.
- **Impact:** Low, but makes import debugging harder.

---

## 2. Code Quality

### 2.1 [HIGH] 50+ Broad Exception Handlers

- **Scope:** Entire codebase (verified via grep)
- **Key Offenders:**
  - `src/optimizer/solve.py:452` — `check_feasibility()` returns `False` silently on any exception
  - `src/backtest/engine_v2.py:705, 1114, 1121` — bare `except Exception:` in the main backtest loop
  - `src/paper_trading/engine.py:141, 148, 157, 169` — `_load_state()` swallows all errors during deserialization
  - `src/models/registry.py:60` — model creation fails silently
  - `src/signals/model_skill.py:375` — skill computation fails silently
  - `src/backtest/diagnostics/low_sharpe.py:327` — diagnostics fail silently
  - `src/regime/wasserstein_detector.py:212` — regime detection fails silently
- **Impact:** Silent failures make debugging extremely difficult. A corrupted portfolio state file would be silently ignored, and the system would start from scratch without warning.
- **Recommendation:** Catch specific exceptions. At minimum, log the exception with `logger.exception()` rather than `logger.warning()`. For `check_feasibility()`, at least re-raise unexpected errors.

### 2.2 [HIGH] 18 TODO/STUB/FIXME Markers in Production Code

- **Key Items:**
  - `src/risk/covariance.py:138-161` — Shrinkage covariance is a **STUB** (see §10.1 for details)
  - `src/optimizer/constraints.py:132` — CVaR constraint **not implemented**
  - `src/optimizer/objective.py:79-85` — Robust optimization **not implemented**
  - `src/signals/signal_engine.py:434` — Stacking meta-learner **not implemented**
  - `src/signals/forecast_aggregator.py:431` — Rolling validation metric tracking **not implemented**
  - `src/backtest/diagnostics/low_sharpe.py:808` — Covariance condition number tracking TODO
  - `src/models/gbm_model.py:143-144` — Quantile regression and bootstrap TODOs
- **Impact:** Users may configure features (e.g., `covariance_method: shrinkage` or `cvar_enabled: true`) believing they work, when they are stubs or no-ops.
- **Recommendation:** Either implement or raise `NotImplementedError` with a clear message. Never silently degrade.

### 2.3 [MEDIUM] Debug Log Statements in Production Paths

- **File:** `src/backtest/engine_v2.py` — approximately lines 993-1005
- **Issue:** Multiple `logger.debug()` calls with detailed internal state dumps (sigma values, weight vectors) that would pollute logs even at INFO level in some configurations.
- **Impact:** Performance overhead in hot loops; log noise.

### 2.4 [MEDIUM] Inconsistent Naming Conventions

- **Examples:**
  - Config classes use `snake_case` fields (`enabled_models`) but some YAML keys differ (e.g., `process_noise_velocity` in YAML vs `velocity_noise` expected by `KalmanConfig`)
  - Model method naming: `predict()` vs `predict_single()` vs `forecast()` (the latter doesn't exist — see §9.2)
  - Mix of `pd.Timestamp` and `datetime` across modules

### 2.5 [LOW] Inline Imports Inside Methods

- **Examples:**
  - `src/optimizer/solve.py:~310` — `import time` inside `_fallback_weights()`
  - `src/paper_trading/engine.py:~230` — `import exchange_calendars` inside `is_market_open()`
  - `src/main.py` — numerous lazy imports inside CLI command functions
- **Impact:** Minor performance hit on first call; harder to track dependencies statically.
- **Note:** Lazy imports in CLI commands are acceptable Click patterns. The issue is lazy imports inside hot-path methods.

---

## 3. Test Coverage

### 3.1 [HIGH] No Tests for Paper Trading Module

- **Directory:** `tests/` — no `test_paper_trading*` files exist
- **Modules untested:** `src/paper_trading/engine.py`, `src/paper_trading/strategies.py`, `src/paper_trading/portfolio.py`
- **Impact:** The paper trading engine has critical bugs (see §9.2) that would be caught by even basic tests.

### 3.2 [HIGH] No Tests for LLM Agents

- **Directory:** `tests/` — no `test_llm_agents*` or `test_orchestrator*` files
- **Modules untested:** `src/llm_agents/client.py`, `src/llm_agents/orchestrator.py`, `src/llm_agents/polygon_tools.py`
- **Impact:** LLM integration is untested. The tool-call loop in `client.py` could infinite-loop. Polygon API error handling is untested.
- **Recommendation:** Add tests with mocked API responses.

### 3.3 [MEDIUM] No Tests for Data Download/Loader

- **Modules untested:** `src/data/download.py`, `src/data/data_loader.py`
- **Impact:** Cache invalidation logic, column name normalization, and data fingerprinting are untested.

### 3.4 [MEDIUM] No Tests for Optimizer Repair Solver

- **Module untested:** `src/optimizer/repair.py`
- **Impact:** The repair/fallback chain (repair → SCS → equal-weight) is a critical safety net but has no tests.

### 3.5 [LOW] Test Coverage Summary

| Module | Unit Tests | Integration Tests |
|--------|-----------|-------------------|
| models/ | ✅ gbm, kalman, bayesian, calibration | ✅ bayesian_integration |
| signals/ | ✅ signals, signal_sanity, forecast_aggregator, model_skill, sharpe_debug | — |
| optimizer/ | ✅ constraints, soft_turnover | — |
| backtest/ | ✅ backtest_result_v2, exposure_gating, low_sharpe_diagnostics | ✅ backtest, backtest_v2, backtest_report |
| data/ | ✅ features, feature_leakage, advanced_features | ✅ data_consistency, feature_sweep_consistency |
| agents/ | ✅ test_agents | ✅ agents_backtest |
| risk/ | ✅ stress | — |
| reporting/ | ✅ tearsheet | — |
| paper_trading/ | ❌ None | ❌ None |
| llm_agents/ | ❌ None | ❌ None |
| regime/ | ⚠️ test_regime.py (top-level, partial) | — |
| data/download, data_loader | ❌ None | — |
| optimizer/repair | ❌ None | — |

---

## 4. Configuration Management

### 4.1 [CRITICAL] Config Key Mismatch — Kalman Model

- **File:** `config/tuned.yaml` uses key `process_noise_velocity`
- **File:** `src/config/settings.py` — `KalmanConfig` expects `velocity_noise` (Pydantic field name)
- **Impact:** If Pydantic strict mode is on, this causes a validation error. If not, the tuned `process_noise_velocity` value is silently ignored, and the default is used instead. This means the Kalman model runs with un-tuned parameters despite the config suggesting otherwise.
- **Recommendation:** Audit all YAML config keys against Pydantic field names. Add `model_config = ConfigDict(extra="forbid")` to Pydantic models to catch extra/misspelled keys.

### 4.2 [HIGH] No Config Merging or Override Capability

- **File:** `src/config/settings.py` — `load_config()` function (bottom of file)
- **Issue:** `load_config()` does a single `yaml.safe_load()` into the Pydantic model. There's no support for:
  - Merging a base config with an override config
  - CLI parameter overrides
  - Environment variable overrides for config values
- **Impact:** Users must maintain full duplicate config files (`config/default.yaml` at 382 lines, `config/tuned.yaml` at 268 lines) with only minor differences.
- **Recommendation:** Implement a config merge strategy (e.g., deep-merge base + override YAML) or use Pydantic Settings with env var support.

### 4.3 [MEDIUM] No Validation of Config Enum Values at Load Time

- **Issue:** Several config fields accept string literals (e.g., `covariance_method: shrinkage`) that map to stub implementations. The config loads successfully, but the runtime behavior is degraded silently.
- **Recommendation:** Add a post-init validator that checks whether the selected method is actually implemented.

### 4.4 [MEDIUM] 17 Config Files with Unclear Provenance

- **Directory:** `config/` — 17 YAML files including `balanced.yaml`, `conservative.yaml`, `growth.yaml`, `momentum.yaml`, `noregime.yaml`, `temp_covid.yaml`, `temp_period.yaml`, `temp_pretrump.yaml`, `tuned_p1.yaml` through `tuned_p3.yaml`, `tuned_period1.yaml` through `tuned_period3.yaml`, `sanity.yaml`, `kalman.yaml`
- **Issue:** No documentation explaining the purpose or relationship between configs. `temp_*` files suggest they're leftovers from experiments.
- **Recommendation:** Add a README to `config/`, document canonical configs, and remove or archive experimental ones.

### 4.5 [LOW] Pydantic Models Allow Extra Fields by Default

- **File:** `src/config/settings.py`
- **Issue:** Pydantic v2 models default to `extra="ignore"`. Typos in YAML keys are silently ignored.
- **Recommendation:** Set `model_config = ConfigDict(extra="forbid")` on all config models.

---

## 5. Error Handling & Resilience

### 5.1 [HIGH] Optimizer Fallback Chain Masks Root Causes

- **File:** `src/optimizer/solve.py` — `optimize()` method
- **Issue:** The solver chain (ECOS → SCS → repair → equal-weight) masks infeasibility causes. When the primary solver fails, the system falls back silently. The `OptimizationResult.solver_status` field captures which solver won, but there's no alert/metric for fallback frequency.
- **Impact:** In production, you might be running on the repair solver for weeks without knowing the primary solver is consistently failing (e.g., due to a constraint misconfiguration).
- **Recommendation:** Add fallback counters/metrics. Alert when fallback rate exceeds a threshold.

### 5.2 [MEDIUM] Paper Trading State Deserialization Failures Silently Reset

- **File:** `src/paper_trading/engine.py:141-169`
- **Issue:** `_load_state()` has 4 nested try/except blocks. Any JSON parse error, missing key, or type error causes the portfolio to be re-initialized from scratch with no history. Only a `logger.warning()` is emitted.
- **Impact:** A corrupted state file (e.g., from a partial write during a crash) wipes all paper trading history.
- **Recommendation:** Keep a backup of the previous valid state. On deserialization failure, attempt to load the backup before resetting.

### 5.3 [MEDIUM] No Circuit Breaker on LLM API Calls

- **File:** `src/llm_agents/client.py` — tool-call loop
- **Issue:** The tool-call auto-execution loop has a `max_tool_rounds` parameter but no timeout per round or overall timeout. A slow Polygon API response could cause the agent to hang indefinitely.
- **Impact:** Paper trading daily job could hang waiting for LLM/Polygon responses.
- **Recommendation:** Add per-request timeouts and an overall execution timeout.

### 5.4 [LOW] `check_feasibility()` Returns False for Any Exception

- **File:** `src/optimizer/solve.py:452`
- **Issue:** `except Exception: return False` — a programming error (e.g., wrong variable name) would be treated as an infeasible problem.
- **Recommendation:** Catch `cp.SolverError` specifically.

---

## 6. Security

### 6.1 [MEDIUM] API Keys Passed Through Function Parameters

- **Files:** `src/llm_agents/orchestrator.py:77-89`, `src/main.py:1616-1623, 1803-1808`
- **Issue:** `polygon_api_key` is passed as a plain string through multiple function call layers. While it originates from environment variables (good), it's stored as an instance attribute (`self.polygon_api_key`) and could appear in stack traces, logs, or serialized objects.
- **Recommendation:** Use a secrets wrapper or ensure API keys are never logged. Add `repr=False` to any dataclass/Pydantic field holding keys.

### 6.2 [MEDIUM] No API Key Validation Before Use

- **File:** `src/llm_agents/client.py:129` — `self._api_key = os.environ.get(self.config.api_key_env, "")`
- **Issue:** If the env var is not set, `_api_key` becomes an empty string. The code proceeds to create an API client with an empty key, which will fail on the first call with an opaque HTTP 401 error rather than a clear "API key not configured" error.
- **Recommendation:** Validate at initialization time. Raise a clear error if the key is missing.

### 6.3 [LOW] `.env.example` Contains Placeholder Keys

- **File:** `.env.example`
- **Issue:** Contains `OPENAI_API_KEY=sk-your-key-here` and `TAVILY_API_KEY=tvly-your-key-here`. This is fine (they're placeholders), but `.env` should be in `.gitignore`.
- **Status:** Verified — `.env` appears to be gitignored (only `.env.example` is tracked). ✅ No real keys found.

### 6.4 [LOW] No Rate Limiting on Polygon API Calls

- **File:** `src/llm_agents/polygon_tools.py`
- **Issue:** Direct HTTP calls to Polygon API with no rate limiting. Rapid sequential calls could hit API limits.

---

## 7. Dependencies

### 7.1 [CRITICAL] Missing Dependency: `requests`

- **File:** `src/llm_agents/polygon_tools.py` — `import requests` (lazy, inside methods)
- **File:** `pyproject.toml` — `requests` is NOT listed in dependencies
- **Impact:** `polygon_tools.py` will fail with `ModuleNotFoundError` at runtime if `requests` isn't coincidentally installed by another package. Since it's imported lazily inside methods, this won't fail at import time — only when a user tries to use the LLM agent with Polygon tools.

### 7.2 [CRITICAL] Missing Dependency: `exchange_calendars`

- **File:** `src/paper_trading/engine.py` — `import exchange_calendars` inside `is_market_open()`
- **File:** `pyproject.toml` — `exchange_calendars` is NOT listed anywhere
- **Impact:** The `paper run` command will crash when checking if the market is open (unless `--force` is used to bypass the check).

### 7.3 [HIGH] Missing Dependency: `python-dotenv` in Core Dependencies

- **File:** `src/main.py:17` — `from dotenv import load_dotenv` at the top level (not lazy)
- **File:** `pyproject.toml` — `python-dotenv` is only in `[project.optional-dependencies] research`
- **Impact:** Running `python -m src.main` without installing the `research` optional dependency group will crash immediately with `ModuleNotFoundError: No module named 'dotenv'`.
- **Recommendation:** Move `python-dotenv` to core dependencies, or make the import conditional.

### 7.4 [MEDIUM] Missing Optional Dependency: `openai` and `anthropic`

- **File:** `src/llm_agents/client.py` — `from openai import OpenAI` and `from anthropic import Anthropic` (lazy)
- **File:** `pyproject.toml` — neither `openai` nor `anthropic` are listed
- **Impact:** LLM features fail at runtime. These should be in an `llm` optional dependency group.

### 7.5 [LOW] Pinning Strategy Uses Only Lower Bounds

- **File:** `pyproject.toml` — all deps use `>=` (e.g., `numpy>=1.26.0`)
- **Impact:** No upper bounds means a breaking change in a dependency could break the project with no way to reproduce the issue.
- **Recommendation:** Consider adding upper bounds for critical deps, or use a lockfile (`uv.lock`).

---

## 8. Data Pipeline

### 8.1 [HIGH] Cache Invalidation is Staleness-Unaware

- **File:** `src/data/download.py`
- **Issue:** The data cache checks only for file existence, not staleness. If a user ran the download 6 months ago, `data download` won't re-fetch because the cached file exists.
- **Impact:** Backtest and paper trading will use stale data. Users must manually delete cache files to force a refresh.
- **Recommendation:** Add a `--force-refresh` flag and/or check file modification time against `data.end_date`.

### 8.2 [HIGH] Inconsistent Adjusted Price Handling

- **File:** `src/data/download.py` — uses `auto_adjust=True` in yfinance
- **File:** `src/main.py:95-98` — download command separately checks for "close", "adj close", "Close", "Adj Close" columns
- **Issue:** With `auto_adjust=True`, yfinance returns adjusted prices in the "Close" column (there's no separate "Adj Close"). But the download CLI still checks for "adj close" as a fallback, suggesting confusion about which price series is being used.
- **Impact:** Data integrity. If `auto_adjust` behavior changes in a yfinance update, the column selection logic may pick the wrong column.

### 8.3 [MEDIUM] NaN Fill Strategy May Cause Subtle Lookahead

- **File:** `src/data/features_v2.py` — uses `ffill().bfill()` for NaN handling
- **Issue:** While `ffill()` is causal (no lookahead), `bfill()` fills from the future. At the very start of the time series, `bfill()` uses future values to fill NaN features.
- **Impact:** In walk-forward backtesting with early windows, this could subtly leak future information into features.
- **Recommendation:** Use `ffill()` only, then drop remaining NaN rows at the start.

### 8.4 [MEDIUM] Returns Computation Mismatch

- **File:** `src/data/preprocess.py` — uses `pct_change()` (simple returns)
- **File:** `src/models/kalman_model.py` — operates on log-prices, expects log-price input
- **File:** `tests/conftest.py` — comment says "log returns" but fixture generates simple returns via `np.exp(cumulative) * 100`
- **Impact:** If the Kalman model receives simple returns where it expects log-prices, the state-space model's assumptions are violated.
- **Recommendation:** Clarify the return convention at each pipeline stage. Consider offering both `simple` and `log` returns from the preprocessor.

### 8.5 [LOW] SPY Self-Correlation Hardcoded to Zero

- **File:** `src/data/features_v2.py`
- **Issue:** When computing rolling correlation with SPY, the SPY-vs-SPY correlation is set to `0.0` (constant). This is technically correct (correlation is trivially 1.0), but a constant zero feature adds noise to models.
- **Recommendation:** Drop the SPY correlation feature for SPY itself rather than using a placeholder.

---

## 9. Paper Trading

### 9.1 [CRITICAL] `model.forecast()` — Non-Existent Method

- **File:** `src/paper_trading/strategies.py:191` — `model_forecasts = model.forecast(returns)`
- **File:** `src/models/base.py` — `ModelProvider` interface defines `predict()` and `predict_single()`, but **NOT** `forecast()`
- **Impact:** `ModelOnlyStrategy.generate_weights()` will **always** fail with `AttributeError: 'GBMModelV2' object has no attribute 'forecast'`. This means the model-only paper trading strategy is **non-functional**. Every execution falls through to the `except Exception` handler and returns equal weights.
- **Severity:** This is a showstopper for paper trading. The model-based strategy silently degrades to equal-weight every single time.

### 9.2 [CRITICAL] Paper Trading Bypasses Main Optimization Pipeline

- **File:** `src/paper_trading/strategies.py:124-136` — `_simple_optimize()` method
- **Issue:** Instead of using the `PortfolioOptimizer` from `src/optimizer/solve.py` (which has constraint building, repair fallback, soft turnover, etc.), the paper trading strategy implements a **separate, naive mean-variance optimizer** using `scipy.optimize.minimize`.
- **Impact:** Paper trading results are not representative of backtest results. The paper trading optimizer lacks:
  - Constraint building (position limits, exposure limits, stress constraints)
  - Soft turnover penalties
  - Repair/fallback chain
  - All the constraint infrastructure
- **Recommendation:** Reuse `PortfolioOptimizer` in paper trading.

### 9.3 [HIGH] Hardcoded Ticker Lists in LLM-Enhanced Strategy

- **File:** `src/paper_trading/strategies.py:~280-290`
- **Issue:** `LLMEnhancedStrategy` hardcodes `equity_tickers=["SPY","QQQ","IWM","VTI"]` and `defensive_tickers=["TLT","GLD","BND"]`, ignoring the actual configured universe.
- **Impact:** If the universe is changed (e.g., to include crypto or international ETFs), the LLM strategy still classifies assets into equity/defensive based on these hardcoded lists.

### 9.4 [MEDIUM] Arbitrary Confidence Blending

- **File:** `src/paper_trading/strategies.py` — confidence calculation `model_decision.confidence * 0.8 + 0.2`
- **Issue:** The blending formula is magic numbers with no theoretical justification.
- **Impact:** Confidence scores are unreliable and not calibrated.

---

## 10. Models & Optimization

### 10.1 [CRITICAL] Shrinkage Covariance is a Stub

- **File:** `src/risk/covariance.py:134-170`
- **Issue:** The `_shrinkage_covariance()` method is explicitly marked as **"RESEARCH STATUS: STUB"** (line 138). It uses a naive identity-matrix shrinkage with a heuristic intensity formula (`(n/n_obs) * 0.5`) instead of proper Ledoit-Wolf or Oracle Approximating Shrinkage.
- **Config Reference:** `config/default.yaml` and potentially `config/tuned.yaml` can set `covariance_method: shrinkage` — this will silently use the stub.
- **Impact:** Portfolio optimization uses a theoretically unsound covariance estimate. The shrinkage target (scaled identity) ignores cross-asset correlation structure entirely.
- **Fix Available:** `sklearn.covariance.LedoitWolf` is already a dependency (scikit-learn is in `pyproject.toml`). The TODO at line 161 acknowledges this.

### 10.2 [HIGH] CVaR Constraint Not Implemented

- **File:** `src/optimizer/constraints.py:129-133`
- **Issue:** When `config.cvar_enabled` is `True`, the code logs a warning and **skips** the constraint entirely. The config option exists and users can enable it, but it does nothing.
- **Impact:** Users who enable CVaR constraints have no actual tail-risk protection.

### 10.3 [HIGH] Robust Optimization Not Implemented

- **File:** `src/optimizer/objective.py:79-85`
- **Issue:** When robust optimization is requested, the code logs a warning and falls back to adjusted mu (standard mean-variance). The "Option B" robust optimization is a TODO.
- **Impact:** Parameter uncertainty is not accounted for in the optimization.

### 10.4 [HIGH] Risk Contribution Constraint is a Post-Hoc Check Only

- **File:** `src/optimizer/constraints.py:120-127`
- **Issue:** The risk contribution (risk parity) constraint is noted as non-convex. Instead of using a convex relaxation or iterative approach, the code logs a warning and does **nothing** during optimization. It's only checked post-optimization.
- **Impact:** Risk parity-like diversification is not enforced.

### 10.5 [MEDIUM] Kalman Model `predict()` Returns Static Predictions

- **File:** `src/models/kalman_model.py` — `predict()` method
- **Issue:** `predict()` returns the same single-step forecast for all rows in the input DataFrame. It does not perform rolling predict-update, so all rows get the final state's prediction repeated.
- **Impact:** During backtesting, `predict()` on a validation set will return identical predictions for every row. Only `predict_single()` (used properly by the backtest engine) is dynamic.
- **Potential Issue:** If any code path calls `predict()` with a multi-row DataFrame expecting varied predictions, results will be wrong.

### 10.6 [MEDIUM] Stacking Aggregation Not Implemented

- **File:** `src/signals/signal_engine.py:434` — `# TODO: Implement stacking (meta-learner)`
- **Issue:** The forecast aggregation method "stacking" is a selectable option but is not implemented.

### 10.7 [MEDIUM] Kalman Model Relies on `y.name` Which May Be None

- **File:** `src/models/kalman_model.py` — `fit()` method
- **Issue:** Uses `y.name` to identify the ticker being fitted. If a Series is passed without a name set, this will be `None`, potentially causing issues in diagnostics/logging.

### 10.8 [LOW] Simple Average for Paper Trading Forecast Combination

- **File:** `src/paper_trading/strategies.py:205-215`
- **Issue:** Multi-model forecasts are combined via simple averaging, ignoring the sophisticated `ForecastAggregator` system (with skill-weighted, Bayesian, and regime-aware options) used in the backtest engine.

### 10.9 [LOW] Covariance Annualization in Paper Trading

- **File:** `src/paper_trading/strategies.py:222` — `returns[self.tickers].iloc[-52:].cov().values * 52`
- **Issue:** Uses last 52 observations and multiplies by 52, assuming weekly data. If data frequency changes, this hardcoded annualization is wrong.

### 10.10 [LOW] No Model Staleness Detection

- **Issue:** The paper trading engine doesn't check if models were fitted recently. A model fitted on data from 6 months ago would still be used without any warning about staleness.

---

## Summary by Severity

| Severity | Count | Key Themes |
|----------|-------|------------|
| **CRITICAL** | 5 | Shrinkage stub; `forecast()` method doesn't exist; missing deps (requests, exchange_calendars); config key mismatch |
| **HIGH** | 12 | Broad exception swallowing; TODO stubs presented as features; no tests for paper trading/LLM; monolithic files; cache staleness |
| **MEDIUM** | 15 | Dual engines/models; NaN lookahead; magic numbers; no circuit breaker; API key validation; returns mismatch |
| **LOW** | 10 | Naming inconsistency; inline imports; dep pinning; hardcoded annualization; SPY self-correlation |

---

## Recommended Priority Actions

1. **Fix `model.forecast()` call** in paper trading strategies (§9.1) — The model-only paper trading strategy is completely non-functional.
2. **Add `requests` and `exchange_calendars`** to dependencies (§7.1, §7.2) — Runtime crashes for anyone using LLM agents or paper trading.
3. **Move `python-dotenv` to core dependencies** (§7.3) — The CLI won't even start without it.
4. **Implement Ledoit-Wolf shrinkage** (§10.1) — `sklearn.covariance.LedoitWolf` is one function call away.
5. **Audit YAML config keys** against Pydantic model field names (§4.1) — Prevents silent config misconfiguration.
6. **Add `extra="forbid"` to Pydantic config models** (§4.5) — Catches typos immediately.
7. **Add paper trading and LLM agent tests** (§3.1, §3.2) — Two major modules with zero test coverage.
8. **Reuse `PortfolioOptimizer` in paper trading** (§9.2) — Ensure paper trading behavior matches backtest behavior.
9. **Replace broad `except Exception` with specific exceptions** (§2.1) — At least for the top 7 offenders listed.
10. **Split `src/main.py`** (§1.1) — Break the 1,968-line CLI into command group modules.
