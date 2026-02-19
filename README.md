# Agentic AI Portfolio Risk Manager

> **A multi-agent system for institutional-grade portfolio construction and risk management, combining quantitative models with LLM-powered reasoning.**

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

## Overview

This project implements a **production-quality portfolio construction system** built on a **risk-first philosophy**: predictive models generate return forecasts with uncertainty, which feed into a constrained convex optimizer. Allocations are stress-tested, regime-aware, and optionally refined by LLM agents. A paper trading engine with automated scheduling validates everything forward.

### Key Features

- **Precision-Weighted Ensemble**: Kalman Filter + GBM (XGBoost) combined by inverse-variance weighting with automatic sigma calibration
- **BOCPD Regime Detection**: Bayesian Online Changepoint Detection with dynamic hazard rates, plus HMM and Wasserstein detectors via consensus voting
- **Risk-First Optimization**: CVXPY optimizer with volatility, CVaR, drawdown, turnover, and group exposure constraints
- **LLM Multi-Agent System**: 4 specialized agents (market context, portfolio reasoning, risk analysis, strategy tuning) with circuit breaker and RAG-enhanced context
- **RAG Knowledge Base**: Two-layer retrieval — vector-indexed finance books + ChromaDB decision trace store
- **Paper Trading with Degradation Alerts**: Forward simulation with 5 benchmarks, automated scheduling, and 5-check alert system
- **10-ETF Universe**: SPY, QQQ, VEA, EEM, IWM, GLD, DBC, TLT, IEF, TIP with cash (T-bill yield)
- **33 Test Files**: 23 unit + 10 integration tests covering models, optimizer, agents, and paper trading

## Backtest Results

### Performance Summary (Jan 2019 - Dec 2024, Kalman+GBM Ensemble)

| Metric | Model Portfolio | Equal Weight | 60/40 | Risk Parity | SPY B&H |
|--------|----------------|--------------|-------|-------------|---------|
| **Sharpe Ratio** | **1.15** | 0.95 | 0.73 | 0.78 | 0.90 |
| **Sortino Ratio** | **1.78** | 1.38 | 0.99 | 1.18 | 1.15 |
| **CAGR** | 5.7% | 8.5% | 9.3% | 7.0% | 16.9% |
| **Max Drawdown** | **-11.5%** | -19.9% | -26.9% | -22.6% | -31.8% |
| **Volatility** | **5.0%** | 9.0% | 12.9% | 9.0% | 18.8% |

### Key Observations

- **Best risk-adjusted returns**: Highest Sharpe (1.15) and Sortino (1.78) across all strategies
- **Drawdown protection**: -11.5% max drawdown vs -19.9% to -31.8% for benchmarks
- **Low volatility**: 5.0% annualized — roughly a quarter of SPY
- **Regime-adaptive**: 63.6% risk-on, 17.8% sideways, 10.2% risk-off, 8.5% stress
- **Ensemble weights**: GBM 62.1%, Kalman 37.9% (precision-weighted)
- **Zero failures**: 0 infeasible solves, 0 optimizer repairs, 0 fallbacks across 118 rebalances

## Architecture

```
┌───────────────────────────────────────────────────────────────────────────────┐
│                         ADAPTIVE REBALANCE LOOP                               │
├───────────────────────────────────────────────────────────────────────────────┤
│                                                                               │
│  ┌──────────────┐    ┌───────────────────┐    ┌────────────────────────────┐  │
│  │ Data Pipeline │───>│  Signal Engine     │───>│   Portfolio Optimizer      │  │
│  │              │    │                   │    │                            │  │
│  │ - 10 ETFs    │    │ - Kalman Filter   │    │ - Objective: risk-adj mu   │  │
│  │ - Features   │    │ - GBM (XGBoost)   │    │ - Vol, CVaR, drawdown     │  │
│  │ - Covariance │    │ - Precision-       │    │ - Turnover, group limits   │  │
│  │ - VIX proxy  │    │   weighted ensemble│    │ - Stress test repair       │  │
│  └──────────────┘    └───────────────────┘    └────────────────────────────┘  │
│                                                            |                  │
│  ┌───────────────────────────────┐                         v                  │
│  │    BOCPD Regime Detection     │    ┌────────────────────────────────────┐  │
│  │                               │    │       Stress Testing               │  │
│  │ - Bayesian changepoint        │    │                                    │  │
│  │ - HMM + Wasserstein consensus │    │ - Equity crash scenario            │  │
│  │ - Dynamic hazard rates        │───>│ - Bond crash scenario              │  │
│  │ - 4 regimes: risk_on,         │    │ - Inflation shock scenario         │  │
│  │   sideways, risk_off, stress  │    │ - Proportional repair if violated  │  │
│  └───────────────────────────────┘    └────────────────────────────────────┘  │
│                                                            |                  │
│  ┌───────────────────────────────┐                         v                  │
│  │   LLM Multi-Agent System      │    ┌────────────────────────────────────┐  │
│  │                               │    │   Paper Trading Engine             │  │
│  │ - Market Context Agent        │    │                                    │  │
│  │ - Portfolio Reasoning Agent   │───>│ - Model-only vs LLM-enhanced       │  │
│  │ - Risk Analysis Agent         │    │ - 5 benchmarks (EW, 60/40, SPY,   │  │
│  │ - Strategy Tuning Agent       │    │   Risk Parity, Momentum)           │  │
│  │ - Circuit breaker protection  │    │ - Performance tracker & alerts     │  │
│  │ - RAG context (books+traces)  │    │ - Automated scheduling (Wed+Fri)  │  │
│  └───────────────────────────────┘    └────────────────────────────────────┘  │
└───────────────────────────────────────────────────────────────────────────────┘
```

## Quick Start

### Installation

```bash
# Clone the repository
git clone https://github.com/AndrewFSee/agentic_ai_portfolio_risk_manager.git
cd agentic_ai_portfolio_risk_manager

# Create virtual environment
python -m venv .venv
source .venv/bin/activate  # Linux/macOS
# or: .venv\Scripts\activate  # Windows

# Install dependencies
pip install -e ".[dev]"

# For LLM agents (optional)
pip install -e ".[llm]"

# For everything
pip install -e ".[all]"
```

### Configuration

```bash
# Set API keys (optional — only needed for LLM agents)
# OPENAI_API_KEY=...     (GPT-4o-mini for agents)
# POLYGON_API_KEY=...    (market news via Polygon.io)
```

### Run Demo Backtest

```bash
# Run complete backtest with real market data (downloads via yfinance)
python -m src.main demo \
    --config config/tuned.yaml \
    --start 2019-01-01 \
    --end 2024-12-31 \
    --output-dir runs/demo

# View the HTML tearsheet
start runs/demo/demo/tearsheet.html  # Windows
open runs/demo/demo/tearsheet.html   # macOS
```

## Project Structure

```
agentic_ai_portfolio_risk_manager/
├── config/                          # Strategy configurations
│   ├── default.yaml                # Base configuration
│   ├── tuned.yaml                  # Production-tuned (Kalman+GBM, 10 ETFs)
│   ├── agent_test.yaml             # LLM agent-enabled config
│   ├── conservative.yaml           # Risk-averse settings
│   ├── balanced.yaml               # Balanced risk/return
│   └── growth.yaml                 # Growth-oriented
├── src/
│   ├── backtest/                   # Walk-forward backtest engine (V2)
│   │   ├── engine_v2.py           # Main engine with calibration & ensemble
│   │   ├── benchmarks.py          # Benchmark portfolio strategies
│   │   └── metrics.py             # Sharpe, Sortino, drawdown, etc.
│   ├── config/                     # Pydantic configuration models
│   ├── data/                       # Data pipeline
│   │   ├── data_loader.py         # Yahoo Finance downloader
│   │   ├── features.py            # Feature engineering
│   │   └── advanced_features.py   # Cross-asset, macro, drawdown features
│   ├── llm_agents/                 # LLM-powered agents
│   │   ├── market_context_agent.py     # News & sentiment analysis
│   │   ├── portfolio_reasoning_agent.py # Investment memo generation
│   │   ├── risk_agent.py               # Risk assessment & constraint tuning
│   │   ├── strategy_agent.py           # Strategy improvement suggestions
│   │   ├── orchestrator.py             # Multi-agent coordination
│   │   ├── circuit_breaker.py          # Failure protection (5-fail trip)
│   │   └── polygon_tools.py            # Polygon.io market data tools
│   ├── models/                     # Predictive models
│   │   ├── gbm_model.py           # XGBoost gradient boosted model
│   │   └── gbm_model_v2.py        # V2 with asset screening
│   ├── optimizer/                  # CVXPY portfolio optimization
│   │   ├── solve.py               # Main solver
│   │   ├── objective.py           # Risk-adjusted return objective
│   │   ├── constraints.py         # Vol, CVaR, drawdown, group constraints
│   │   └── repair.py              # Stress-test violation repair
│   ├── paper_trading/              # Paper trading simulation
│   │   ├── engine.py              # Trading engine with auto-scheduling
│   │   ├── portfolio.py           # Portfolio state management
│   │   ├── strategies.py          # BacktestEngineStrategy wrapper
│   │   ├── benchmarks.py          # 5 benchmark implementations
│   │   └── tracker.py             # Performance tracker & degradation alerts
│   ├── rag/                        # Retrieval-Augmented Generation
│   │   ├── retriever.py           # Parallel query of books + decisions
│   │   ├── decision_store.py      # ChromaDB decision trace storage
│   │   ├── context_builder.py     # Rich context for LLM prompts
│   │   └── ingest.py              # Backtest trace ingestion
│   ├── regime/                     # Market regime detection
│   │   ├── bocpd_detector.py      # Bayesian Online Changepoint Detection
│   │   ├── hmm_detector.py        # Hidden Markov Model
│   │   ├── wasserstein_detector.py # Distribution shift detection
│   │   ├── consensus_detector.py  # Multi-detector consensus voting
│   │   └── adaptive_rebalance.py  # Trigger-based rebalance scheduling
│   ├── risk/                       # Risk management
│   │   └── covariance.py          # Shrinkage covariance estimation
│   ├── reporting/                  # Tearsheet generation
│   └── main.py                    # CLI entrypoint (Click)
├── scripts/                        # Utility & research scripts
│   ├── run_paper_trading.ps1      # Scheduled paper trading runner
│   ├── setup_paper_trading_schedule.ps1  # Windows Task Scheduler setup
│   ├── ensemble_comparison.py     # Compare ensemble methods
│   ├── regime_detector_comparison.py    # Compare regime detectors
│   └── ablation_test.py           # Model ablation studies
├── tests/
│   ├── unit/                      # 23 unit test files
│   └── integration/               # 10 integration test files
├── apps/
│   └── trace_viewer.py            # Streamlit decision trace viewer
├── AUDIT_REPORT.md                # Comprehensive system audit
└── pyproject.toml                 # Dependencies & build config
```

## Constraint System

| Constraint | Value | Description |
|------------|-------|-------------|
| Volatility Target | 16% ann. | Portfolio volatility cap |
| CVaR | alpha=5%, max=-5% | Conditional Value at Risk |
| Drawdown Proxy | >= -10% | Max scenario loss floor |
| Turnover | <= 18% | Per-rebalance turnover cap |
| Position Bounds | [0%, 35%] | Per-asset allocation range |
| Gross Leverage | <= 1.5 | Maximum gross exposure |
| Equity Group | <= 60% | SPY+QQQ+VEA+EEM+IWM combined |
| Bond Group | <= 50% | TLT+IEF+TIP combined |
| Commodity Group | <= 30% | GLD+DBC combined |
| Risk Contribution | <= 50% | Per-asset risk budget (monitoring) |

## Regime Detection

The system uses **BOCPD** (Bayesian Online Changepoint Detection) as the primary regime detector, with optional consensus from HMM and Wasserstein detectors.

| Regime | Description | Action |
|--------|-------------|--------|
| `risk_on` | Low volatility, positive momentum | Full exposure |
| `sideways` | Mixed signals, moderate vol | Reduced exposure |
| `risk_off` | Elevated volatility, negative trend | Defensive positioning |
| `stress` | Extreme volatility, drawdown | Maximum protection |

**Consensus policies**: "Conservative" (always pick the more defensive regime) or "Agreement" (only upgrade when both detectors agree).

**Adaptive rebalancing triggers**: Trend reversal, volatility spike, drawdown breach, allocation drift — each independently configurable.

## LLM Multi-Agent System

Four specialized agents coordinate through an orchestrator:

| Agent | Role | Output |
|-------|------|--------|
| **Market Context** | Analyzes news, sentiment, macro conditions | Market state summary |
| **Portfolio Reasoning** | Generates investment memos explaining decisions | Natural language rationale |
| **Risk Analysis** | Assesses portfolio risks, suggests constraint adjustments | Risk assessment + recommendations |
| **Strategy Tuning** | Proposes parameter changes based on recent performance | Config modification suggestions |

**Reliability features**:
- **Circuit breaker**: Trips after 5 consecutive LLM failures, 60s cooldown, auto-recovery
- **RAG context**: Agents receive relevant passages from finance books + historical decision traces
- **Graceful fallback**: System runs fully without LLM agents — they only augment, never block

```bash
# Agent CLI commands
python -m src.main agent market-context --tickers SPY,QQQ,TLT,GLD
python -m src.main agent memo --weights '{"SPY": 0.4, "TLT": 0.3, "GLD": 0.3}'
python -m src.main agent analyze --tickers SPY,QQQ,TLT,GLD --weights '{"SPY": 0.4, "QQQ": 0.2, "TLT": 0.25, "GLD": 0.15}'
python -m src.main agent suggest --config config/tuned.yaml --sharpe 1.15 --max-dd 0.115
```

## Paper Trading

The paper trading engine wraps the full `BacktestEngineV2` pipeline and runs it forward in simulation mode, comparing the model portfolio against 5 benchmarks.

```bash
# Run a paper trading session
python -m src.main paper run --force

# Check portfolio status
python -m src.main paper status

# View performance history
python -m src.main paper history --days 30

# Run performance tracker with degradation alerts
python -m src.main paper tracker

# Reset all paper trading data
python -m src.main paper reset
```

### Automated Scheduling

Paper trading runs automatically via Windows Task Scheduler (Wednesday + Friday at 5:30 PM):

```powershell
# Set up scheduled tasks
powershell -ExecutionPolicy Bypass -File scripts/setup_paper_trading_schedule.ps1
```

### Performance Tracker & Degradation Alerts

The tracker automatically runs after each session and checks for 5 degradation signals:

| Alert | Trigger | Severity |
|-------|---------|----------|
| `UNDERPERFORM` | Model trails SPY by >3% over trailing 8 sessions | WARNING |
| `CONFIDENCE_DECLINE` | Confidence score drops for 3+ consecutive sessions | WARNING |
| `REGIME_INSTABILITY` | >3 regime flips in trailing 8 sessions | WARNING |
| `DRAWDOWN` | Peak-to-trough exceeds 10% | CRITICAL |
| `BENCHMARK_LAG` | Model trails ALL 5 benchmarks simultaneously | CRITICAL |

Results are saved to `data/paper_trading/tracker_report.txt` and `tracker_alerts.json`.

## CLI Commands Reference

| Command | Description |
|---------|-------------|
| `data download` | Download historical price data via yfinance |
| `data process` | Process raw data to weekly frequency |
| `data features` | Engineer features from price data |
| `backtest run` | Run walk-forward backtest |
| `backtest v2` | Run enhanced V2 backtest with calibration |
| `demo` | Run complete demo (download + process + backtest + tearsheet) |
| `paper run` | Run paper trading session (`--force` to skip market check) |
| `paper status` | Show current portfolio state |
| `paper history` | View session history (`--days N`) |
| `paper tracker` | Run performance tracker and show alerts |
| `paper report` | Generate HTML paper trading report |
| `paper reset` | Reset all paper trading data |
| `agent market-context` | Analyze market sentiment for tickers |
| `agent memo` | Generate investment memo for given weights |
| `agent analyze` | Run full multi-agent analysis |
| `agent suggest` | Get LLM strategy improvement suggestions |
| `report show/weights/tearsheet` | Reporting commands |

## Configuration

Key options in `config/tuned.yaml` (production configuration):

```yaml
universe:
  tickers: [SPY, QQQ, VEA, EEM, IWM, GLD, DBC, TLT, IEF, TIP]
  reference_asset: SPY

models:
  enabled_models: [kalman, gbm]
  ensemble_method: precision_weighted

regime:
  detector: bocpd
  bocpd:
    hazard_range: [0.019, 0.125]  # 1/52 to 1/8 weeks

constraints:
  volatility_target_annual: 0.16
  drawdown_limit: 0.10
  turnover_max: 0.18
  position_min: 0.0
  position_max: 0.35
  cvar_enabled: true

optimization:
  gamma_risk: 1.0
  robust_optimization: true
  robust_kappa: 0.3
  slippage_bps: 3
```

## Development

```bash
# Run all tests
pytest tests/ -v

# Run with coverage
pytest tests/ --cov=src --cov-report=html

# Lint
ruff check src/

# Type checking
mypy src/
```

### Dependencies

**Core**: numpy, pandas, scipy, cvxpy, scikit-learn, xgboost, yfinance, hmmlearn, pydantic, click, rich, loguru, matplotlib

**Optional groups**:
- `llm`: openai, anthropic
- `dev`: pytest, pytest-cov, mypy, ruff
- `viewer`: streamlit
- `features`: pywavelets
- `all`: everything

## License

MIT License - see [LICENSE](LICENSE) file.

## Acknowledgments

- Yahoo Finance for market data via `yfinance`
- Polygon.io for news and sentiment data
- OpenAI / Anthropic for LLM capabilities
- CVXPY for convex optimization
- ChromaDB for vector storage in the RAG system
