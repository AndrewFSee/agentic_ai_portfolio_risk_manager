"""
Rolling Model Skill Tracking.

Computes and tracks rolling model skill metrics using ONLY validation data.
This ensures no lookahead bias when computing model performance metrics.

Key Metrics:
1. Information Coefficient (IC): Correlation between predicted and actual returns
2. Directional Accuracy: Proportion of correct sign predictions
3. RMSE: Root Mean Squared Error of predictions

Design Principles:
- VALIDATION ONLY: All metrics computed on validation window, never on test/backtest
- PER-MODEL-PER-ASSET: Track skill separately for each model-asset combination
- ROLLING WINDOW: Use last K validation periods for recent skill estimate
- GATING: Models with IC < threshold over recent windows can be zeroed out
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
from loguru import logger


@dataclass
class SkillRecord:
    """
    A single skill measurement from one validation period.
    
    Attributes:
        date: Date of the validation period end.
        ic: Information coefficient (correlation) for this period.
        directional_accuracy: Fraction of correct sign predictions.
        rmse: Root mean squared error of predictions.
        n_observations: Number of observations in this validation period.
    """
    date: Any  # pd.Timestamp
    ic: float
    directional_accuracy: float
    rmse: float
    n_observations: int = 0


@dataclass
class ModelSkillTracker:
    """
    Tracks rolling skill metrics for multiple models across multiple assets.
    
    Structure:
        _skill_history[model_name][asset] = list[SkillRecord]
    
    Each rebalance, after validation, call:
        tracker.update_skill(model_name, asset, predictions, actuals, date)
    
    To get current skill for gating/weighting:
        tracker.get_rolling_skill(model_name, asset, lookback=20)
    
    Attributes:
        lookback_periods: Number of validation periods for rolling window.
        ic_threshold: Minimum IC to keep model active (for gating).
        min_periods_for_gating: Minimum periods before applying gating rule.
    """
    lookback_periods: int = 20
    ic_threshold: float = 0.0
    min_periods_for_gating: int = 5
    
    # Skill history: {model_name: {asset: [SkillRecord, ...]}}
    _skill_history: dict[str, dict[str, list[SkillRecord]]] = field(
        default_factory=dict
    )
    
    def update_skill(
        self,
        model_name: str,
        asset: str,
        predictions: np.ndarray,
        actuals: np.ndarray,
        date: Any,
    ) -> SkillRecord:
        """
        Record skill metrics for one model-asset pair from one validation period.
        
        Args:
            model_name: Name of the model.
            asset: Asset ticker.
            predictions: Model predictions for this validation period.
            actuals: Actual returns for this validation period.
            date: Date of validation period end.
            
        Returns:
            SkillRecord with computed metrics.
        """
        # Ensure history structure exists
        if model_name not in self._skill_history:
            self._skill_history[model_name] = {}
        if asset not in self._skill_history[model_name]:
            self._skill_history[model_name][asset] = []
        
        # Compute metrics
        ic = self._compute_ic(predictions, actuals)
        da = self._compute_directional_accuracy(predictions, actuals)
        rmse = self._compute_rmse(predictions, actuals)
        
        record = SkillRecord(
            date=date,
            ic=ic,
            directional_accuracy=da,
            rmse=rmse,
            n_observations=len(predictions),
        )
        
        self._skill_history[model_name][asset].append(record)
        
        logger.debug(
            f"Model skill update: {model_name}/{asset} at {date}: "
            f"IC={ic:.3f}, DA={da:.2%}, RMSE={rmse:.4f}"
        )
        
        return record
    
    def update_skill_from_validation_residuals(
        self,
        model_name: str,
        asset: str,
        mu_predicted: float,
        sigma_predicted: float,
        validation_returns: np.ndarray,
        date: Any,
    ) -> SkillRecord:
        """
        Update skill from a single prediction vs validation window returns.
        
        This is the common case: model gives (mu, sigma) and we have
        a window of validation returns to compare against.
        
        Args:
            model_name: Name of the model.
            asset: Asset ticker.
            mu_predicted: Predicted expected return.
            sigma_predicted: Predicted volatility.
            validation_returns: Actual returns in validation window.
            date: Date of validation period end.
            
        Returns:
            SkillRecord with computed metrics.
        """
        # Create prediction array (same value for whole window)
        predictions = np.full_like(validation_returns, mu_predicted)
        actuals = validation_returns
        
        return self.update_skill(model_name, asset, predictions, actuals, date)
    
    def get_rolling_skill(
        self,
        model_name: str,
        asset: str,
        lookback: int | None = None,
    ) -> dict[str, float]:
        """
        Get rolling skill metrics for a model-asset pair.
        
        Args:
            model_name: Name of the model.
            asset: Asset ticker.
            lookback: Number of periods to look back (default: lookback_periods).
            
        Returns:
            Dictionary with average IC, directional accuracy, RMSE over window.
        """
        if lookback is None:
            lookback = self.lookback_periods
        
        # Check if we have history
        if model_name not in self._skill_history:
            return {"ic": np.nan, "directional_accuracy": np.nan, "rmse": np.nan, "n_periods": 0}
        
        if asset not in self._skill_history[model_name]:
            return {"ic": np.nan, "directional_accuracy": np.nan, "rmse": np.nan, "n_periods": 0}
        
        records = self._skill_history[model_name][asset]
        if len(records) == 0:
            return {"ic": np.nan, "directional_accuracy": np.nan, "rmse": np.nan, "n_periods": 0}
        
        # Get last K records
        recent = records[-lookback:] if len(records) > lookback else records
        
        ics = [r.ic for r in recent if not np.isnan(r.ic)]
        das = [r.directional_accuracy for r in recent if not np.isnan(r.directional_accuracy)]
        rmses = [r.rmse for r in recent if not np.isnan(r.rmse)]
        
        return {
            "ic": float(np.mean(ics)) if ics else np.nan,
            "directional_accuracy": float(np.mean(das)) if das else np.nan,
            "rmse": float(np.mean(rmses)) if rmses else np.nan,
            "n_periods": len(recent),
        }
    
    def get_model_skill_all_assets(
        self,
        model_name: str,
        lookback: int | None = None,
    ) -> dict[str, float]:
        """
        Get aggregate skill for a model across all assets.
        
        Returns average IC, directional accuracy, RMSE across all tracked assets.
        """
        if lookback is None:
            lookback = self.lookback_periods
        
        if model_name not in self._skill_history:
            return {"ic": np.nan, "directional_accuracy": np.nan, "rmse": np.nan}
        
        asset_skills = []
        for asset in self._skill_history[model_name]:
            skill = self.get_rolling_skill(model_name, asset, lookback)
            if not np.isnan(skill["ic"]):
                asset_skills.append(skill)
        
        if not asset_skills:
            return {"ic": np.nan, "directional_accuracy": np.nan, "rmse": np.nan}
        
        return {
            "ic": float(np.mean([s["ic"] for s in asset_skills])),
            "directional_accuracy": float(np.mean([s["directional_accuracy"] for s in asset_skills])),
            "rmse": float(np.mean([s["rmse"] for s in asset_skills])),
        }
    
    def should_gate_model(
        self,
        model_name: str,
        asset: str,
    ) -> bool:
        """
        Check if a model should be gated (zeroed out) for an asset.
        
        Gating rule: If IC over last K validations < threshold, gate the model.
        Only applies if we have at least min_periods_for_gating observations.
        
        Args:
            model_name: Name of the model.
            asset: Asset ticker.
            
        Returns:
            True if model should be gated (excluded), False otherwise.
        """
        skill = self.get_rolling_skill(model_name, asset)
        
        # Not enough history - don't gate
        if skill["n_periods"] < self.min_periods_for_gating:
            return False
        
        # Check IC against threshold
        if np.isnan(skill["ic"]):
            return False
        
        return skill["ic"] < self.ic_threshold
    
    def compute_adaptive_weights(
        self,
        model_names: list[str],
        asset: str,
        method: Literal["softmax", "proportional", "pick_best"] = "softmax",
        temperature: float = 1.0,
    ) -> dict[str, float]:
        """
        Compute adaptive model weights based on rolling skill.
        
        Args:
            model_names: List of model names to weight.
            asset: Asset ticker.
            method: Weighting method:
                - "softmax": softmax over IC values
                - "proportional": proportional to max(IC, 0)
                - "pick_best": 1 for best, 0 for others
            temperature: Temperature for softmax (lower = more concentrated).
            
        Returns:
            Dictionary mapping model names to weights (sum to 1).
        """
        if not model_names:
            return {}
        
        # Collect ICs
        ics = {}
        for name in model_names:
            skill = self.get_rolling_skill(name, asset)
            
            # Apply gating
            if self.should_gate_model(name, asset):
                ics[name] = -np.inf  # Will get zero weight
            elif np.isnan(skill["ic"]):
                ics[name] = 0.0  # No data - use neutral weight
            else:
                ics[name] = skill["ic"]
        
        if method == "pick_best":
            # All weight to best model
            best = max(ics, key=lambda k: ics[k])
            return {name: 1.0 if name == best else 0.0 for name in model_names}
        
        elif method == "proportional":
            # Proportional to max(IC, 0)
            positive_ics = {k: max(v, 0) for k, v in ics.items()}
            total = sum(positive_ics.values())
            if total <= 0:
                # All gated or negative - use equal weights
                return {name: 1.0 / len(model_names) for name in model_names}
            return {k: v / total for k, v in positive_ics.items()}
        
        else:  # softmax
            # Softmax over ICs
            ic_arr = np.array([ics[name] for name in model_names])
            
            # Handle -inf (gated models)
            ic_arr = np.where(np.isinf(ic_arr), -1e10, ic_arr)
            
            # Softmax
            exp_ic = np.exp((ic_arr - ic_arr.max()) / temperature)
            weights = exp_ic / exp_ic.sum()
            
            return {name: float(w) for name, w in zip(model_names, weights)}
    
    def get_all_skill_history(self) -> dict[str, dict[str, list[dict[str, Any]]]]:
        """
        Get complete skill history for export/analysis.
        
        Returns:
            Nested dict: {model_name: {asset: [record_dicts, ...]}}
        """
        result = {}
        for model_name, assets in self._skill_history.items():
            result[model_name] = {}
            for asset, records in assets.items():
                result[model_name][asset] = [
                    {
                        "date": str(r.date),
                        "ic": r.ic,
                        "directional_accuracy": r.directional_accuracy,
                        "rmse": r.rmse,
                        "n_observations": r.n_observations,
                    }
                    for r in records
                ]
        return result
    
    def reset(self) -> None:
        """Clear all skill history."""
        self._skill_history.clear()
    
    @staticmethod
    def _compute_ic(predictions: np.ndarray, actuals: np.ndarray) -> float:
        """
        Compute information coefficient (rank correlation).
        
        Uses Spearman correlation for robustness to outliers.
        """
        if len(predictions) < 2 or len(actuals) < 2:
            return np.nan
        
        if len(predictions) != len(actuals):
            return np.nan
        
        # Check for constant arrays
        if np.std(predictions) < 1e-10 or np.std(actuals) < 1e-10:
            return np.nan
        
        try:
            from scipy.stats import spearmanr
            ic, _ = spearmanr(predictions, actuals)
            return float(ic) if not np.isnan(ic) else 0.0
        except Exception:
            # Fallback to Pearson if scipy not available
            return float(np.corrcoef(predictions, actuals)[0, 1])
    
    @staticmethod
    def _compute_directional_accuracy(
        predictions: np.ndarray, 
        actuals: np.ndarray
    ) -> float:
        """
        Compute directional accuracy (sign agreement).
        
        Returns fraction of predictions with correct sign.
        """
        if len(predictions) == 0 or len(actuals) == 0:
            return np.nan
        
        if len(predictions) != len(actuals):
            return np.nan
        
        correct = np.sign(predictions) == np.sign(actuals)
        return float(np.mean(correct))
    
    @staticmethod
    def _compute_rmse(predictions: np.ndarray, actuals: np.ndarray) -> float:
        """
        Compute root mean squared error.
        """
        if len(predictions) == 0 or len(actuals) == 0:
            return np.nan
        
        if len(predictions) != len(actuals):
            return np.nan
        
        return float(np.sqrt(np.mean((predictions - actuals) ** 2)))


def create_skill_tracker(
    lookback_periods: int = 20,
    ic_threshold: float = 0.0,
    min_periods_for_gating: int = 5,
) -> ModelSkillTracker:
    """
    Factory function to create a ModelSkillTracker.
    
    Args:
        lookback_periods: Number of validation periods for rolling window.
        ic_threshold: Minimum IC to keep model active.
        min_periods_for_gating: Minimum periods before applying gating rule.
        
    Returns:
        Configured ModelSkillTracker.
    """
    return ModelSkillTracker(
        lookback_periods=lookback_periods,
        ic_threshold=ic_threshold,
        min_periods_for_gating=min_periods_for_gating,
    )
