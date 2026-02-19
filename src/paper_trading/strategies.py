"""
Trading strategies for paper trading.

Provides:
- BacktestEngineStrategy: Uses full BacktestEngineV2 pipeline (K+G ensemble, BOCPD)
- ModelOnlyStrategy: Uses quantitative model signals (simpler fallback)
- LLMEnhancedStrategy: Model signals + LLM agent recommendations
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from loguru import logger

from src.agents.base import AgentContext
from src.paper_trading.portfolio import Portfolio


@dataclass
class StrategyDecision:
    """Decision from a trading strategy."""
    timestamp: datetime
    target_weights: dict[str, float]
    reasoning: str
    confidence: float
    model_weights: dict[str, float] | None = None
    llm_adjustments: dict[str, float] | None = None
    market_context: str | None = None
    risk_assessment: str | None = None
    
    def to_dict(self) -> dict[str, Any]:
        return {
            "timestamp": self.timestamp.isoformat(),
            "target_weights": self.target_weights,
            "reasoning": self.reasoning,
            "confidence": self.confidence,
            "model_weights": self.model_weights,
            "llm_adjustments": self.llm_adjustments,
            "market_context": self.market_context,
            "risk_assessment": self.risk_assessment,
        }


class TradingStrategy(ABC):
    """Base class for trading strategies."""
    
    def __init__(self, name: str, tickers: list[str]):
        self.name = name
        self.tickers = tickers
        self.decisions: list[StrategyDecision] = []
    
    @abstractmethod
    def generate_weights(
        self,
        prices: pd.DataFrame,
        current_weights: dict[str, float],
        **kwargs: Any,
    ) -> StrategyDecision:
        """
        Generate target weights for portfolio.
        
        Args:
            prices: Historical price data.
            current_weights: Current portfolio weights.
            **kwargs: Additional strategy-specific data.
            
        Returns:
            StrategyDecision with target weights.
        """
        pass
    
    def record_decision(self, decision: StrategyDecision) -> None:
        """Record a strategy decision."""
        self.decisions.append(decision)


class BacktestEngineStrategy(TradingStrategy):
    """
    Strategy using the full BacktestEngineV2 pipeline.

    Runs the precision-weighted K+G ensemble with BOCPD regime
    detection and the tuned optimizer — identical to the backtest
    engine that produced the validated Sharpe results.
    """

    def __init__(
        self,
        tickers: list[str],
        config_path: str = "config/tuned.yaml",
        backtest_start: str = "2024-01-01",
        warmup_years: int = 3,
        enable_agents: bool = False,
    ):
        super().__init__("backtest_engine", tickers)
        self.config_path = config_path
        self.backtest_start = backtest_start
        self.warmup_years = warmup_years
        self.enable_agents = enable_agents
        self._last_regime: str | None = None
        self._last_confidence: float | None = None

    def generate_weights(
        self,
        prices: pd.DataFrame,
        current_weights: dict[str, float],
        **kwargs: Any,
    ) -> StrategyDecision:
        """Generate weights using the full BacktestEngineV2 pipeline."""
        from src.config import load_config
        from src.data import DataPreprocessor, FeatureEngine, download_and_process
        from src.backtest import BacktestEngineV2

        settings = load_config(self.config_path)
        tickers = list(settings.universe.tickers)

        end_date = pd.Timestamp.now().strftime("%Y-%m-%d")
        data_start = (
            pd.Timestamp(self.backtest_start)
            - pd.DateOffset(years=self.warmup_years)
        )
        data_start_str = data_start.strftime("%Y-%m-%d")

        output_path = Path("runs/paper_trading_engine")
        output_path.mkdir(parents=True, exist_ok=True)
        processed_dir = output_path / "data" / "processed"

        logger.info(f"BacktestEngineStrategy: downloading data {data_start_str} → {end_date}")
        weekly_prices, weekly_returns, fingerprint = download_and_process(
            tickers=tickers,
            start_date=data_start_str,
            end_date=end_date,
            cache_dir=processed_dir,
            force_adj_close=True,
        )

        # Configure settings
        settings.universe.tickers = list(weekly_prices.columns)
        settings.data.start_date = self.backtest_start
        settings.data.end_date = end_date
        settings.data.raw_dir = output_path / "data" / "raw"
        settings.data.processed_dir = processed_dir
        settings.logging.artifacts_dir = output_path
        settings.evaluation.enable_decision_trace = True
        settings.evaluation.enable_benchmarks = False

        if not self.enable_agents:
            settings.evaluation.agents.enable_llm_agents = False

        preprocessor = DataPreprocessor(
            universe_config=settings.universe,
            data_config=settings.data,
        )
        feature_engine = FeatureEngine(
            universe_config=settings.universe,
            feature_config=settings.features,
            processed_dir=processed_dir,
            kalman_config=settings.models.kalman,
        )
        engine = BacktestEngineV2(
            settings=settings,
            preprocessor=preprocessor,
            feature_engine=feature_engine,
        )

        result = engine.run(
            start_date=pd.Timestamp(self.backtest_start),
            end_date=pd.Timestamp(end_date),
        )

        if not result.rebalance_records:
            logger.warning("BacktestEngineV2 produced no rebalance records, equal weight fallback")
            weight = 1.0 / len(tickers)
            return StrategyDecision(
                timestamp=datetime.now(),
                target_weights={t: weight for t in tickers},
                reasoning="BacktestEngineV2 produced no rebalance records",
                confidence=0.3,
            )

        last_record = result.rebalance_records[-1]
        target_weights = {t: w for t, w in last_record.weights.items() if w > 0.001}

        # Extract regime info from decision trace
        reasoning_parts = [f"BacktestEngineV2 ({len(result.rebalance_records)} rebalances)"]
        confidence = 0.80

        if result.decision_trace_records:
            trace = result.decision_trace_records[-1]
            regime = trace.regime_state or {}
            regime_label = regime.get("regime_label", "unknown")
            self._last_regime = regime_label
            reasoning_parts.append(f"regime={regime_label}")
            if trace.confidence_score is not None:
                cs = trace.confidence_score
                self._last_confidence = cs if cs <= 1 else cs / 100.0
                confidence = self._last_confidence
                reasoning_parts.append(f"conf={cs:.1f}%")

        # Metrics summary
        sharpe = result.metrics.get("sharpe_ratio", 0.0)
        cagr = result.metrics.get("annualized_return", 0.0)
        reasoning_parts.append(f"sharpe={sharpe:.2f}")
        reasoning_parts.append(f"cagr={cagr:.1%}")

        decision = StrategyDecision(
            timestamp=datetime.now(),
            target_weights=target_weights,
            reasoning=" | ".join(reasoning_parts),
            confidence=confidence,
            model_weights=target_weights,
        )
        self.record_decision(decision)
        return decision


class ModelOnlyStrategy(TradingStrategy):
    """
    Strategy using only quantitative model signals.
    
    Uses the same multi-model ensemble and optimization
    as the backtest engine.
    """
    
    def __init__(
        self,
        tickers: list[str],
        config_path: str = "config/tuned.yaml",
    ):
        super().__init__("model_only", tickers)
        self.config_path = config_path
        self._config = None
        self._models = None
        self._optimizer = None
    
    def _load_components(self) -> None:
        """Lazy load model components."""
        if self._config is not None:
            return
        
        from src.config import load_config
        from src.models import create_model
        from src.models.registry import get_model_input_type
        
        self._config = load_config(self.config_path)
        
        # create_model expects the full ModelConfig, not individual sub-configs
        self._models = {}
        for model_name in self._config.models.enabled_models:
            try:
                self._models[model_name] = create_model(model_name, self._config.models)
            except Exception as e:
                logger.warning(f"Failed to create model {model_name}: {e}")
        
        logger.info(f"Loaded model components from {self.config_path}: {list(self._models.keys())}")
    
    def _simple_optimize(
        self,
        expected_returns: dict[str, float],
        covariance: np.ndarray,
        tickers: list[str],
        risk_aversion: float = 2.0,
        max_weight: float = 0.40,
        min_weight: float = 0.02,
    ) -> dict[str, float]:
        """
        Simple mean-variance optimization.
        
        Uses closed-form solution with constraints applied via projection.
        """
        n = len(tickers)
        mu = np.array([expected_returns.get(t, 0.0) for t in tickers])
        
        # Simple inverse variance weighting adjusted by expected returns
        try:
            # Regularize covariance
            cov_reg = covariance + np.eye(n) * 0.001
            inv_cov = np.linalg.inv(cov_reg)
            
            # Mean-variance optimal weights (unconstrained)
            raw_weights = (1 / risk_aversion) * inv_cov @ mu
            
            # Apply constraints - ensure non-negative first
            weights = np.maximum(raw_weights, min_weight)
            
            # Cap at max
            weights = np.minimum(weights, max_weight)
            
            # Normalize to sum to 1
            if weights.sum() > 0:
                weights = weights / weights.sum()
            else:
                weights = np.ones(n) / n
            
        except np.linalg.LinAlgError as e:
            logger.warning(f"Optimization failed ({e}), using equal weight")
            weights = np.ones(n) / n
        
        return {t: float(w) for t, w in zip(tickers, weights)}
    
    def generate_weights(
        self,
        prices: pd.DataFrame,
        current_weights: dict[str, float],
        **kwargs: Any,
    ) -> StrategyDecision:
        """Generate weights using quantitative models."""
        self._load_components()
        from src.models.registry import get_model_input_type
        
        # Calculate returns
        returns = prices.pct_change().dropna()
        
        if len(returns) < 52:
            logger.warning("Insufficient history for model, using equal weight")
            weight = 1.0 / len(self.tickers)
            return StrategyDecision(
                timestamp=datetime.now(),
                target_weights={t: weight for t in self.tickers},
                reasoning="Insufficient history, using equal weight",
                confidence=0.3,
            )
        
        # Compute log prices for Kalman-type models
        log_prices = np.log(prices.dropna())
        
        # Generate forecasts from each model
        forecasts: dict[str, dict[str, tuple[float, float]]] = {}
        for name, model in self._models.items():
            try:
                input_type = get_model_input_type(name)
                ticker_forecasts: dict[str, tuple[float, float]] = {}
                
                for ticker in self.tickers:
                    if ticker not in prices.columns:
                        continue
                    
                    if input_type == "log_prices":
                        # Kalman: fit with log-prices, predict
                        y = log_prices[ticker].dropna()
                        if len(y) < 52:
                            continue
                        model.fit(pd.DataFrame(), y)
                        output = model.predict_single(pd.DataFrame())
                    else:
                        # Feature-based (GBM, Bayesian): use returns as simple features
                        ticker_returns = returns[ticker].dropna()
                        if len(ticker_returns) < 52:
                            continue
                        # Build simple lagged features
                        X = pd.DataFrame({
                            f"{ticker}_lag1": ticker_returns.shift(1),
                            f"{ticker}_lag2": ticker_returns.shift(2),
                            f"{ticker}_lag4": ticker_returns.shift(4),
                        }).dropna()
                        y = ticker_returns.loc[X.index]
                        if len(X) < 52:
                            continue
                        model.fit(X, y)
                        output = model.predict_single(X.iloc[[-1]])
                    
                    ticker_forecasts[ticker] = (output.mu, output.sigma)
                
                if ticker_forecasts:
                    forecasts[name] = ticker_forecasts
            except Exception as e:
                logger.warning(f"Model {name} failed: {e}")
        
        if not forecasts:
            weight = 1.0 / len(self.tickers)
            return StrategyDecision(
                timestamp=datetime.now(),
                target_weights={t: weight for t in self.tickers},
                reasoning="All models failed, using equal weight",
                confidence=0.3,
            )
        
        # Combine forecasts (simple average across models)
        combined: dict[str, tuple[float, float]] = {}
        for ticker in self.tickers:
            mus = []
            sigmas = []
            for model_name, model_fc in forecasts.items():
                if ticker in model_fc:
                    mu, sigma = model_fc[ticker]
                    mus.append(mu)
                    sigmas.append(sigma)
            
            if mus:
                combined[ticker] = (sum(mus) / len(mus), sum(sigmas) / len(sigmas))
        
        # Estimate covariance
        cov_matrix = returns[self.tickers].iloc[-52:].cov().values * 52  # Annualized
        
        # Optimize using simple mean-variance
        try:
            target_weights = self._simple_optimize(
                expected_returns={t: combined[t][0] for t in combined},
                covariance=cov_matrix,
                tickers=self.tickers,
            )
            reasoning = f"Model optimization: {', '.join(forecasts.keys())}"
            confidence = 0.75
        except Exception as e:
            logger.error(f"Optimization failed: {e}")
            weight = 1.0 / len(self.tickers)
            target_weights = {t: weight for t in self.tickers}
            reasoning = f"Optimization failed ({e}), using equal weight"
            confidence = 0.3
        
        decision = StrategyDecision(
            timestamp=datetime.now(),
            target_weights=target_weights,
            reasoning=reasoning,
            confidence=confidence,
            model_weights=target_weights,
        )
        
        self.record_decision(decision)
        return decision


class LLMEnhancedStrategy(TradingStrategy):
    """
    Strategy using model signals enhanced by LLM agent recommendations.
    
    Flow:
    1. Generate weights from quantitative model
    2. Get market context from LLM agent
    3. Get risk assessment from LLM agent
    4. LLM can suggest adjustments based on qualitative factors
    5. Apply adjustments within constraints
    """
    
    def __init__(
        self,
        tickers: list[str],
        config_path: str = "config/tuned.yaml",
        max_llm_adjustment: float = 0.10,  # Max 10% adjustment per position
        llm_provider: str = "openai",
    ):
        super().__init__("llm_enhanced", tickers)
        self.config_path = config_path
        self.max_llm_adjustment = max_llm_adjustment
        self.llm_provider = llm_provider
        
        self._model_strategy = ModelOnlyStrategy(tickers, config_path)
        self._orchestrator = None
    
    def _load_orchestrator(self) -> None:
        """Lazy load LLM orchestrator."""
        if self._orchestrator is not None:
            return
        
        import os
        from src.llm_agents import create_orchestrator
        
        self._orchestrator = create_orchestrator(
            polygon_api_key=os.environ.get("POLYGON_API_KEY"),
            enable_strategy_tuning=False,  # Don't tune during trading
            provider=self.llm_provider,
        )
        
        logger.info("Loaded LLM orchestrator")
    
    def generate_weights(
        self,
        prices: pd.DataFrame,
        current_weights: dict[str, float],
        **kwargs: Any,
    ) -> StrategyDecision:
        """Generate weights using model + LLM enhancement."""
        # Step 1: Get model weights
        model_decision = self._model_strategy.generate_weights(
            prices, current_weights, **kwargs
        )
        model_weights = model_decision.target_weights
        
        # Step 2: Get LLM recommendations
        self._load_orchestrator()
        
        # Build context for LLM
        returns = prices.pct_change().dropna()
        
        context = AgentContext(
            date=pd.Timestamp.now(),
            tickers=self.tickers,
            returns_history=returns,
            prev_weights=current_weights,
        )
        
        # Run orchestrator
        try:
            result = self._orchestrator.run(
                context,
                new_weights=model_weights,
                decision_trace=model_decision.reasoning,
            )
            
            market_context = None
            risk_assessment = None
            llm_adjustments = {}
            
            if result.success:
                # Extract market context
                if result.market_context and result.market_context.success:
                    market_context = result.market_context.outputs.get("analysis", "")[:500]
                    sentiment = result.market_context.outputs.get("sentiment", "neutral")
                
                # Extract risk assessment
                if result.risk_analysis and result.risk_analysis.success:
                    risk_level = result.risk_analysis.outputs.get("risk_level", "moderate")
                    risk_score = result.risk_analysis.outputs.get("risk_score", 5)
                    risk_assessment = f"Risk: {risk_level} ({risk_score}/10)"
                    
                    # Check for constraint overrides
                    overrides = result.risk_analysis.outputs.get("constraint_overrides", [])
                    
                    # If risk is elevated, reduce equity exposure
                    if risk_level in ("elevated", "high"):
                        logger.info(f"LLM flagged {risk_level} risk, adjusting weights")
                        
                        # Reduce high-beta positions
                        equity_tickers = ["SPY", "QQQ", "IWM", "VTI"]
                        for ticker in equity_tickers:
                            if ticker in model_weights:
                                adjustment = -self.max_llm_adjustment * (risk_score / 10)
                                llm_adjustments[ticker] = adjustment
                        
                        # Increase defensive positions
                        defensive_tickers = ["TLT", "GLD", "BND"]
                        for ticker in defensive_tickers:
                            if ticker in model_weights:
                                adjustment = self.max_llm_adjustment * (risk_score / 10) / 2
                                llm_adjustments[ticker] = adjustment
            
            # Apply adjustments
            adjusted_weights = model_weights.copy()
            for ticker, adj in llm_adjustments.items():
                if ticker in adjusted_weights:
                    adjusted_weights[ticker] = max(0, min(1, adjusted_weights[ticker] + adj))
            
            # Renormalize
            total = sum(adjusted_weights.values())
            if total > 0:
                adjusted_weights = {t: w / total for t, w in adjusted_weights.items()}
            
            reasoning = f"Model + LLM: {model_decision.reasoning}"
            if llm_adjustments:
                reasoning += f" | LLM adjustments: {llm_adjustments}"
            
            confidence = model_decision.confidence * 0.8 + 0.2  # Boost from LLM validation
            
        except Exception as e:
            logger.error(f"LLM orchestrator failed: {e}")
            adjusted_weights = model_weights
            market_context = None
            risk_assessment = None
            llm_adjustments = None
            reasoning = f"Model only (LLM failed): {model_decision.reasoning}"
            confidence = model_decision.confidence
        
        decision = StrategyDecision(
            timestamp=datetime.now(),
            target_weights=adjusted_weights,
            reasoning=reasoning,
            confidence=confidence,
            model_weights=model_weights,
            llm_adjustments=llm_adjustments,
            market_context=market_context,
            risk_assessment=risk_assessment,
        )
        
        self.record_decision(decision)
        return decision
