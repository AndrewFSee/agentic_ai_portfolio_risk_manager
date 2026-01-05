"""
Stress testing module.

Generates historical stress scenarios and tests portfolio allocations
against them to ensure robustness.
"""

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from loguru import logger

from src.config import StressTestConfig, ConstraintConfig


@dataclass
class StressScenario:
    """
    A single stress scenario.
    
    Attributes:
        name: Scenario identifier.
        returns: Return vector for each asset in the scenario.
        source_date: Original date if from historical data.
        description: Human-readable description.
    """
    name: str
    returns: dict[str, float]
    source_date: pd.Timestamp | None = None
    description: str = ""
    
    def to_array(self, tickers: list[str]) -> np.ndarray:
        """Convert to numpy array in ticker order."""
        return np.array([self.returns.get(t, 0.0) for t in tickers])


@dataclass
class StressTestResult:
    """
    Result from stress testing a portfolio.
    
    Attributes:
        portfolio_returns: Return for each scenario.
        worst_return: Minimum portfolio return across scenarios.
        worst_scenario: Name of the worst scenario.
        passes_floor: Whether all scenarios pass the floor constraint.
        violations: List of scenarios that violate the floor.
    """
    portfolio_returns: dict[str, float]
    worst_return: float
    worst_scenario: str
    passes_floor: bool
    violations: list[str] = field(default_factory=list)


class StressTester:
    """
    Stress testing for portfolio allocations.
    
    Generates scenarios from historical data and tests allocations:
    - Equity crash scenarios (worst SPY weeks)
    - Bond crash scenarios (worst TLT weeks)
    - Inflation shock scenarios (GLD up, TLT down)
    
    Provides a repair mechanism to scale down exposure if constraints fail.
    
    Attributes:
        config: Stress testing configuration.
        constraint_config: Constraint configuration.
        scenarios: Generated stress scenarios.
    """
    
    def __init__(
        self,
        config: StressTestConfig,
        constraint_config: ConstraintConfig,
    ) -> None:
        """
        Initialize the stress tester.
        
        Args:
            config: Stress testing configuration.
            constraint_config: Constraint configuration.
        """
        self.config = config
        self.constraint_config = constraint_config
        self._scenarios: list[StressScenario] = []
        self._tickers: list[str] = []
    
    def generate_scenarios(
        self,
        returns: pd.DataFrame,
    ) -> list[StressScenario]:
        """
        Generate stress scenarios from historical data.
        
        Args:
            returns: Historical weekly returns DataFrame.
            
        Returns:
            List of StressScenario objects.
        """
        self._tickers = list(returns.columns)
        self._scenarios = []
        
        scenario_configs = self.config.scenarios
        
        # Equity crash scenarios
        if "equity_crash" in scenario_configs and scenario_configs["equity_crash"].enabled:
            equity_config = scenario_configs["equity_crash"]
            ref_asset = equity_config.reference_asset or "SPY"
            n_worst = equity_config.n_worst_weeks
            
            if ref_asset in returns.columns:
                scenarios = self._generate_worst_scenarios(
                    returns=returns,
                    reference_asset=ref_asset,
                    n_scenarios=n_worst,
                    name_prefix="equity_crash",
                )
                self._scenarios.extend(scenarios)
        
        # Bond crash scenarios
        if "bond_crash" in scenario_configs and scenario_configs["bond_crash"].enabled:
            bond_config = scenario_configs["bond_crash"]
            ref_asset = bond_config.reference_asset or "TLT"
            n_worst = bond_config.n_worst_weeks
            
            if ref_asset in returns.columns:
                scenarios = self._generate_worst_scenarios(
                    returns=returns,
                    reference_asset=ref_asset,
                    n_scenarios=n_worst,
                    name_prefix="bond_crash",
                )
                self._scenarios.extend(scenarios)
        
        # Inflation shock scenarios
        if "inflation_shock" in scenario_configs and scenario_configs["inflation_shock"].enabled:
            scenarios = self._generate_inflation_scenarios(returns)
            self._scenarios.extend(scenarios)
        
        logger.info(f"Generated {len(self._scenarios)} stress scenarios")
        
        return self._scenarios
    
    def _generate_worst_scenarios(
        self,
        returns: pd.DataFrame,
        reference_asset: str,
        n_scenarios: int,
        name_prefix: str,
    ) -> list[StressScenario]:
        """
        Generate scenarios from worst weeks for a reference asset.
        
        Args:
            returns: Returns DataFrame.
            reference_asset: Asset to sort by (worst returns).
            n_scenarios: Number of worst weeks to use.
            name_prefix: Prefix for scenario names.
            
        Returns:
            List of stress scenarios.
        """
        # Sort by reference asset returns (ascending = worst first)
        sorted_returns = returns.sort_values(reference_asset, ascending=True)
        worst_weeks = sorted_returns.head(n_scenarios)
        
        scenarios = []
        for i, (date, row) in enumerate(worst_weeks.iterrows()):
            scenario = StressScenario(
                name=f"{name_prefix}_{i+1}",
                returns=row.to_dict(),
                source_date=pd.Timestamp(date),
                description=f"Week of {date}: {reference_asset} = {row[reference_asset]:.2%}",
            )
            scenarios.append(scenario)
        
        return scenarios
    
    def _generate_inflation_scenarios(
        self,
        returns: pd.DataFrame,
    ) -> list[StressScenario]:
        """
        Generate inflation shock scenarios.
        
        Selects weeks where GLD is up and TLT is down significantly.
        
        Args:
            returns: Returns DataFrame.
            
        Returns:
            List of stress scenarios.
        """
        scenarios = []
        
        if "GLD" not in returns.columns or "TLT" not in returns.columns:
            logger.warning("GLD or TLT not in universe, skipping inflation scenarios")
            return scenarios
        
        # Find weeks where GLD > 0 and TLT < -2%
        inflation_weeks = returns[
            (returns["GLD"] > 0) & (returns["TLT"] < -0.02)
        ]
        
        # Take up to 10 worst for TLT
        if len(inflation_weeks) > 0:
            inflation_weeks = inflation_weeks.sort_values("TLT", ascending=True).head(10)
            
            for i, (date, row) in enumerate(inflation_weeks.iterrows()):
                scenario = StressScenario(
                    name=f"inflation_shock_{i+1}",
                    returns=row.to_dict(),
                    source_date=pd.Timestamp(date),
                    description=f"Week of {date}: GLD={row['GLD']:.2%}, TLT={row['TLT']:.2%}",
                )
                scenarios.append(scenario)
        
        return scenarios
    
    def test_portfolio(
        self,
        weights: dict[str, float] | np.ndarray,
        tickers: list[str] | None = None,
    ) -> StressTestResult:
        """
        Test a portfolio allocation against all scenarios.
        
        Args:
            weights: Portfolio weights (dict or array).
            tickers: Ticker order if weights is array.
            
        Returns:
            StressTestResult with pass/fail and details.
        """
        if len(self._scenarios) == 0:
            logger.warning("No scenarios generated. Call generate_scenarios first.")
            return StressTestResult(
                portfolio_returns={},
                worst_return=0.0,
                worst_scenario="none",
                passes_floor=True,
            )
        
        # Convert to array
        if isinstance(weights, dict):
            tickers = list(weights.keys())
            w = np.array([weights[t] for t in tickers])
        else:
            w = weights
            if tickers is None:
                tickers = self._tickers
        
        floor = self.constraint_config.scenario_floor
        
        portfolio_returns = {}
        violations = []
        
        for scenario in self._scenarios:
            r = scenario.to_array(tickers)
            portfolio_return = float(np.dot(w, r))
            portfolio_returns[scenario.name] = portfolio_return
            
            if portfolio_return < floor:
                violations.append(scenario.name)
        
        worst_return = min(portfolio_returns.values())
        worst_scenario = min(portfolio_returns, key=portfolio_returns.get)
        
        return StressTestResult(
            portfolio_returns=portfolio_returns,
            worst_return=worst_return,
            worst_scenario=worst_scenario,
            passes_floor=len(violations) == 0,
            violations=violations,
        )
    
    def repair_portfolio(
        self,
        weights: np.ndarray,
        tickers: list[str],
    ) -> tuple[np.ndarray, bool]:
        """
        Repair a portfolio that fails stress tests.
        
        Uses proportional scaling to reduce exposure until constraints pass.
        
        Args:
            weights: Original portfolio weights.
            tickers: Ticker order.
            
        Returns:
            Tuple of (repaired_weights, success).
        """
        if not self.config.repair.enabled:
            return weights, True
        
        repair_config = self.config.repair
        scale_factor = repair_config.scale_factor
        max_iter = repair_config.max_iterations
        
        current_weights = weights.copy()
        
        for iteration in range(max_iter):
            result = self.test_portfolio(current_weights, tickers)
            
            if result.passes_floor:
                if iteration > 0:
                    logger.info(f"Repair succeeded after {iteration} iterations")
                return current_weights, True
            
            # Scale down exposure
            # Move weights toward equal weight
            n = len(current_weights)
            equal_weight = np.ones(n) / n
            
            current_weights = (
                scale_factor * current_weights + 
                (1 - scale_factor) * equal_weight
            )
            
            # Re-normalize to sum to 1
            current_weights = current_weights / current_weights.sum()
        
        # Final check
        result = self.test_portfolio(current_weights, tickers)
        
        if result.passes_floor:
            logger.info(f"Repair succeeded after {max_iter} iterations")
            return current_weights, True
        else:
            logger.warning(
                f"Repair failed after {max_iter} iterations. "
                f"Worst return: {result.worst_return:.2%}"
            )
            return current_weights, False
    
    @property
    def scenarios(self) -> list[StressScenario]:
        """Get generated scenarios."""
        return self._scenarios
    
    def get_scenario_matrix(self, tickers: list[str]) -> np.ndarray:
        """
        Get scenario returns as a matrix.
        
        Args:
            tickers: Ticker order.
            
        Returns:
            Matrix of shape (n_scenarios, n_assets).
        """
        if len(self._scenarios) == 0:
            return np.array([]).reshape(0, len(tickers))
        
        return np.array([s.to_array(tickers) for s in self._scenarios])
