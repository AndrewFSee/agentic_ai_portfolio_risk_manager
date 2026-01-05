"""
Trading strategies for paper trading.

Provides:
- ModelOnlyStrategy: Uses quantitative model signals
- LLMEnhancedStrategy: Model signals + LLM agent recommendations
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from datetime import datetime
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
        
        self._config = load_config(self.config_path)
        
        # Create each model from config
        self._models = {}
        for model_name in self._config.models.enabled_models:
            try:
                model_cfg = getattr(self._config.models, model_name, None)
                if model_cfg:
                    self._models[model_name] = create_model(model_name, model_cfg)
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
            
        except Exception as e:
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
        
        # Generate forecasts from each model
        forecasts = {}
        for name, model in self._models.items():
            try:
                model_forecasts = model.forecast(returns)
                forecasts[name] = model_forecasts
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
        
        # Combine forecasts (simple average for now)
        combined = {}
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
