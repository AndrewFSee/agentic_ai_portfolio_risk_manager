# 🤖 Agentic AI Portfolio Risk Manager

> **An LLM-powered multi-agent system for institutional-grade portfolio construction and risk management.**

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

## 🎯 Overview

This project implements a **production-quality portfolio construction agent** that combines quantitative models with LLM-powered reasoning. The system uses a **risk-first philosophy** where predictive models are inputs (with uncertainty) into a constrained optimizer, producing allocations that respect hard risk constraints and are stress-tested.

### Key Features

- **Multi-Model Ensemble**: GBM, Kalman Filter, and Bayesian models with automatic calibration
- **Risk-First Optimization**: CVXPY-based optimizer with volatility, drawdown, and turnover constraints
- **LLM Multi-Agent System**: Market context, portfolio reasoning, risk analysis, and strategy tuning agents
- **Paper Trading Simulation**: Forward simulation comparing model-only vs LLM-enhanced strategies
- **Regime Detection**: HMM-based market regime identification with adaptive rebalancing
- **Comprehensive Backtesting**: Walk-forward engine with decision tracing and tearsheet generation

## 📊 Backtest Results

### Performance Summary (Jan 2019 - Dec 2024)

| Metric | Model Portfolio | Equal Weight | 60/40 | Risk Parity |
|--------|----------------|--------------|-------|-------------|
| **Sharpe Ratio** | **1.03** | 0.95 | 0.73 | 0.78 |
| **Sortino Ratio** | **1.49** | 1.38 | 0.99 | 1.18 |
| **CAGR** | 6.2% | 8.5% | 9.3% | 7.0% |
| **Max Drawdown** | **-12.5%** | -19.9% | -26.9% | -22.6% |
| **Volatility** | **6.0%** | 9.0% | 12.9% | 9.0% |

### Key Observations

✅ **Superior Risk-Adjusted Returns**: Highest Sharpe (1.03) and Sortino (1.49) ratios among all strategies  
✅ **Drawdown Protection**: Maximum drawdown of only -12.5% vs -19.9% to -26.9% for benchmarks  
✅ **Low Volatility**: 6.0% annualized volatility - nearly half of the 60/40 benchmark  
✅ **Adaptive Positioning**: Dynamic allocation responds to market regimes (52.6% risk-on, 43.1% sideways, 4.3% risk-off)

### Portfolio Characteristics

- **Average Turnover**: 18.93% per rebalance
- **Rebalances**: 118 over 6 years (adaptive scheduling)
- **Average Cash Allocation**: 56.3% (defensive positioning)
- **Constraint Violations**: 0 (all optimizations feasible)

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                           WEEKLY REBALANCE LOOP                              │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                              │
│  ┌──────────────┐     ┌──────────────┐     ┌──────────────────────────────┐ │
│  │ Data Pipeline│────▶│ Signal Engine│────▶│    Portfolio Optimizer       │ │
│  │              │     │              │     │                              │ │
│  │ • Prices     │     │ • Kalman     │     │ • Objective: risk-adj μ     │ │
│  │ • Returns    │     │ • GBM        │     │ • Constraints: leverage,    │ │
│  │ • Features   │     │ • Bayesian   │     │   vol, drawdown, turnover   │ │
│  │ • Covariance │     │ • Calibration│     │ • Output: weights w         │ │
│  └──────────────┘     └──────────────┘     └──────────────────────────────┘ │
│                                                           │                 │
│  ┌─────────────────────────────────────┐                  ▼                 │
│  │       LLM Multi-Agent System        │   ┌──────────────────────────────┐ │
│  │                                     │   │      Stress Testing          │ │
│  │ • Market Context Agent (news/sent.) │   │                              │ │
│  │ • Portfolio Reasoning Agent (memo)  │──▶│ • 2008 crash scenario       │ │
│  │ • Risk Analysis Agent (assessment)  │   │ • Inflation shock           │ │
│  │ • Strategy Tuning Agent (optimize)  │   │ • Rate spike                │ │
│  └─────────────────────────────────────┘   └──────────────────────────────┘ │
│                                                           │                 │
│                                                           ▼                 │
│                                            ┌──────────────────────────────┐ │
│                                            │   Paper Trading / Logging    │ │
│                                            │                              │ │
│                                            │ • Model-only portfolio      │ │
│                                            │ • LLM-enhanced portfolio    │ │
│                                            │ • Benchmark comparison      │ │
│                                            └──────────────────────────────┘ │
└─────────────────────────────────────────────────────────────────────────────┘
```

## 🚀 Quick Start

### Installation

```bash
# Clone the repository
git clone https://github.com/yourusername/agentic_ai_portfolio_risk_manager.git
cd agentic_ai_portfolio_risk_manager

# Create virtual environment
python -m venv .venv
source .venv/bin/activate  # Linux/macOS
# or: .venv\Scripts\activate  # Windows

# Install dependencies
pip install -e ".[dev]"
```

### Configuration

```bash
# Copy environment template
cp .env.example .env

# Edit .env with your API keys
# OPENAI_API_KEY=sk-...
# POLYGON_API_KEY=...  (for market news)
```

### Run Demo Backtest

```bash
# Run complete backtest with real market data
python -m src.main demo \
    --config config/tuned.yaml \
    --start 2019-01-01 \
    --end 2024-12-31 \
    --output-dir runs/demo

# View the HTML tearsheet
start runs/demo/demo/tearsheet.html  # Windows
open runs/demo/demo/tearsheet.html   # macOS
```

## 📁 Project Structure

```
agentic_ai_portfolio_risk_manager/
├── config/                     # Strategy configurations
│   ├── default.yaml           # Base configuration
│   ├── tuned.yaml             # Production-tuned parameters
│   └── conservative.yaml      # Risk-averse settings
├── src/
│   ├── agents/                # Base agent infrastructure
│   ├── backtest/              # Walk-forward backtest engine
│   ├── config/                # Pydantic configuration models
│   ├── data/                  # Data pipeline (download, process, features)
│   ├── evaluation/            # Feature sweeps and evaluation
│   ├── llm_agents/            # LLM-powered agents
│   │   ├── market_context_agent.py    # News & sentiment analysis
│   │   ├── portfolio_reasoning_agent.py  # Investment memo generation
│   │   ├── risk_agent.py              # Risk assessment
│   │   ├── strategy_agent.py          # Strategy improvement
│   │   └── orchestrator.py            # Multi-agent coordination
│   ├── logging/               # Artifact logging
│   ├── models/                # Predictive models (GBM, Kalman, Bayesian)
│   ├── optimizer/             # CVXPY portfolio optimization
│   ├── paper_trading/         # Paper trading simulation
│   │   ├── portfolio.py       # Portfolio state management
│   │   ├── strategies.py      # Trading strategies
│   │   ├── benchmarks.py      # Benchmark portfolios
│   │   └── engine.py          # Paper trading engine
│   ├── regime/                # HMM regime detection
│   ├── reporting/             # Tearsheet generation
│   ├── risk/                  # Covariance & stress testing
│   └── main.py                # CLI entrypoint
├── apps/
│   └── trace_viewer.py        # Streamlit decision trace viewer
├── tests/                     # Unit and integration tests
├── docs/                      # Documentation
└── artifacts/                 # Run outputs
```

## 🤖 LLM Agent Commands

### Market Context Analysis
```bash
# Analyze market sentiment for specific tickers
python -m src.main agent market-context --tickers SPY,QQQ,TLT,GLD
```

### Investment Memo Generation
```bash
# Generate investment memo for portfolio weights
python -m src.main agent memo --weights '{"SPY": 0.4, "TLT": 0.3, "GLD": 0.3}'
```

### Full Multi-Agent Analysis
```bash
# Run complete multi-agent pipeline
python -m src.main agent analyze \
    --tickers SPY,QQQ,TLT,GLD \
    --weights '{"SPY": 0.4, "QQQ": 0.2, "TLT": 0.25, "GLD": 0.15}'
```

### Strategy Improvement Suggestions
```bash
# Get LLM suggestions for strategy tuning
python -m src.main agent suggest --config config/tuned.yaml --sharpe 1.05 --max-dd 0.12
```

## 📈 Paper Trading

The system supports forward paper trading simulation comparing model-only vs LLM-enhanced strategies:

```bash
# Run daily paper trading update
python -m src.main paper run

# Force run (even when market is closed)
python -m src.main paper run --force

# Check portfolio status
python -m src.main paper status

# View performance history
python -m src.main paper history --days 30

# Generate HTML report
python -m src.main paper report

# Reset all paper trading data
python -m src.main paper reset
```

### Paper Trading Features

- **Dual Portfolio Tracking**: Compare model-only vs LLM-enhanced strategies
- **5 Benchmarks**: Equal Weight, 60/40, SPY, Risk Parity, Momentum
- **Daily Updates**: Designed for scheduled daily execution
- **State Persistence**: JSON-based state saving/loading
- **Performance Metrics**: Daily returns, Sharpe ratio, max drawdown

## ⚙️ Constraint System

| Constraint | Default | Description |
|------------|---------|-------------|
| Net Exposure | sum(w) = 1.0 | Fully invested |
| Gross Leverage | sum(\|w\|) ≤ 1.5 | Max 50% leverage |
| Position Bounds | [0.0, 0.6] | Long-only by default |
| Volatility Target | ≤ 10% ann. | Portfolio vol cap |
| Drawdown Proxy | ≥ -8% | Max scenario loss |
| Turnover | ≤ 18% | Weekly turnover cap |
| Risk Contribution | ≤ 45% per asset | Concentration limit |

## 🧪 Development

```bash
# Run tests
pytest tests/ -v

# Run with coverage
pytest tests/ --cov=src --cov-report=html

# Format code
black src/ tests/
isort src/ tests/

# Type checking
mypy src/

# Lint
ruff check src/
```

## 📋 CLI Commands Reference

| Command | Description |
|---------|-------------|
| `data download` | Download historical price data |
| `data process` | Process raw data to weekly frequency |
| `data features` | Engineer features from price data |
| `backtest run` | Run walk-forward backtest |
| `backtest v2` | Run enhanced backtest with calibration |
| `demo` | Run complete demo with real data |
| `feature-sweep` | Compare feature set configurations |
| `paper run/status/history/reset/report` | Paper trading commands |
| `agent market-context/memo/analyze/suggest` | LLM agent commands |
| `report show/weights/tearsheet` | Reporting commands |

## 🔧 Configuration

Key configuration options in `config/tuned.yaml`:

```yaml
universe:
  tickers: [SPY, QQQ, GLD, TLT, IEF]

models:
  enabled_models: [kalman]
  kalman:
    observation_noise: 0.01
    process_noise: 0.001

constraints:
  volatility_target_annual: 0.10
  drawdown_limit: 0.08
  turnover_max: 0.18
  position_min: 0.0
  position_max: 0.6

optimization:
  gamma_risk: 2.0
  gamma_turnover: 0.5
```

## 📄 License

MIT License - see [LICENSE](LICENSE) file.

## 🙏 Acknowledgments

- Yahoo Finance for market data via `yfinance`
- Polygon.io for news and sentiment data
- OpenAI/Anthropic for LLM capabilities
- CVXPY for convex optimization
