"""
Unit tests for model skill tracking.

Tests the ModelSkillTracker and related functions.
"""

import numpy as np
import pytest

from src.signals.model_skill import (
    ModelSkillTracker,
    SkillRecord,
    create_skill_tracker,
)


class TestModelSkillTracker:
    """Test the ModelSkillTracker class."""
    
    def test_tracker_initialization(self) -> None:
        """Test tracker initializes with correct defaults."""
        tracker = create_skill_tracker()
        
        assert tracker.lookback_periods == 20
        assert tracker.ic_threshold == 0.0
        assert tracker.min_periods_for_gating == 5
    
    def test_update_skill_creates_record(self) -> None:
        """Test that updating skill creates a SkillRecord."""
        tracker = create_skill_tracker()
        
        predictions = np.array([0.01, 0.02, -0.01, 0.005])
        actuals = np.array([0.015, 0.018, -0.005, 0.003])
        
        record = tracker.update_skill(
            model_name="test_model",
            asset="AAPL",
            predictions=predictions,
            actuals=actuals,
            date="2024-01-01",
        )
        
        assert isinstance(record, SkillRecord)
        assert not np.isnan(record.ic)
        assert not np.isnan(record.directional_accuracy)
        assert not np.isnan(record.rmse)
        assert record.n_observations == 4
    
    def test_ic_positive_correlation(self) -> None:
        """Test IC is positive for positively correlated predictions."""
        tracker = create_skill_tracker()
        
        # Perfect positive correlation
        predictions = np.array([1, 2, 3, 4, 5])
        actuals = np.array([1, 2, 3, 4, 5])
        
        record = tracker.update_skill(
            "model", "AAPL", predictions.astype(float), actuals.astype(float), "2024-01-01"
        )
        
        assert record.ic > 0.9  # Should be close to 1.0
    
    def test_ic_negative_correlation(self) -> None:
        """Test IC is negative for negatively correlated predictions."""
        tracker = create_skill_tracker()
        
        # Perfect negative correlation
        predictions = np.array([1, 2, 3, 4, 5])
        actuals = np.array([5, 4, 3, 2, 1])
        
        record = tracker.update_skill(
            "model", "AAPL", predictions.astype(float), actuals.astype(float), "2024-01-01"
        )
        
        assert record.ic < -0.9  # Should be close to -1.0
    
    def test_directional_accuracy_perfect(self) -> None:
        """Test directional accuracy is 1.0 for perfect sign prediction."""
        tracker = create_skill_tracker()
        
        predictions = np.array([0.1, -0.1, 0.2, -0.2])
        actuals = np.array([0.05, -0.05, 0.15, -0.15])
        
        record = tracker.update_skill(
            "model", "AAPL", predictions, actuals, "2024-01-01"
        )
        
        assert record.directional_accuracy == 1.0
    
    def test_directional_accuracy_half_correct(self) -> None:
        """Test directional accuracy is 0.5 for half correct."""
        tracker = create_skill_tracker()
        
        predictions = np.array([0.1, -0.1, 0.2, -0.2])
        actuals = np.array([0.05, 0.05, -0.15, -0.15])  # Only last two match
        
        record = tracker.update_skill(
            "model", "AAPL", predictions, actuals, "2024-01-01"
        )
        
        assert record.directional_accuracy == 0.5
    
    def test_rmse_zero_for_perfect_predictions(self) -> None:
        """Test RMSE is zero for perfect predictions."""
        tracker = create_skill_tracker()
        
        predictions = np.array([0.1, 0.2, 0.3])
        actuals = np.array([0.1, 0.2, 0.3])
        
        record = tracker.update_skill(
            "model", "AAPL", predictions, actuals, "2024-01-01"
        )
        
        assert record.rmse < 1e-10
    
    def test_rolling_skill_window(self) -> None:
        """Test rolling skill uses correct lookback window."""
        tracker = create_skill_tracker(lookback_periods=3)
        
        # Add 5 skill records with known ICs
        for i in range(5):
            # Create data with specific correlation
            predictions = np.array([1, 2, 3, 4, 5]) * (0.5 + i * 0.1)
            actuals = np.array([1, 2, 3, 4, 5]).astype(float)
            
            tracker.update_skill(
                "model", "AAPL", predictions, actuals, f"2024-01-0{i+1}"
            )
        
        skill = tracker.get_rolling_skill("model", "AAPL")
        
        # Should use last 3 periods only
        assert skill["n_periods"] == 3
        assert not np.isnan(skill["ic"])
    
    def test_gating_rule_not_applied_early(self) -> None:
        """Test gating is not applied before min_periods_for_gating."""
        tracker = create_skill_tracker(
            min_periods_for_gating=5,
            ic_threshold=0.1,
        )
        
        # Add only 3 periods with negative IC
        for i in range(3):
            predictions = np.array([1, 2, 3, 4, 5]).astype(float)
            actuals = np.array([5, 4, 3, 2, 1]).astype(float)  # Negative correlation
            
            tracker.update_skill(
                "model", "AAPL", predictions, actuals, f"2024-01-0{i+1}"
            )
        
        # Should not gate - not enough history
        assert not tracker.should_gate_model("model", "AAPL")
    
    def test_gating_rule_applied_for_negative_ic(self) -> None:
        """Test gating is applied when IC < threshold after min periods."""
        tracker = create_skill_tracker(
            min_periods_for_gating=3,
            ic_threshold=0.1,
        )
        
        # Add 5 periods with negative IC
        for i in range(5):
            predictions = np.array([1, 2, 3, 4, 5]).astype(float)
            actuals = np.array([5, 4, 3, 2, 1]).astype(float)  # Negative correlation
            
            tracker.update_skill(
                "model", "AAPL", predictions, actuals, f"2024-01-0{i+1}"
            )
        
        # Should gate - IC is negative, below threshold of 0.1
        assert tracker.should_gate_model("model", "AAPL")
    
    def test_adaptive_weights_softmax(self) -> None:
        """Test adaptive weights with softmax method."""
        tracker = create_skill_tracker(lookback_periods=5)
        
        # Add skill records for two models with different ICs
        for i in range(5):
            # Model A: good predictor
            tracker.update_skill(
                "model_a", "AAPL",
                np.array([1, 2, 3, 4, 5]).astype(float),
                np.array([1, 2, 3, 4, 5]).astype(float),
                f"2024-01-0{i+1}"
            )
            
            # Model B: bad predictor  
            tracker.update_skill(
                "model_b", "AAPL",
                np.array([1, 2, 3, 4, 5]).astype(float),
                np.array([3, 3, 3, 3, 3]).astype(float),  # No correlation
                f"2024-01-0{i+1}"
            )
        
        weights = tracker.compute_adaptive_weights(
            ["model_a", "model_b"], "AAPL", method="softmax"
        )
        
        # Model A should have higher weight
        assert weights["model_a"] > weights["model_b"]
        assert abs(sum(weights.values()) - 1.0) < 1e-6  # Should sum to 1
    
    def test_adaptive_weights_pick_best(self) -> None:
        """Test adaptive weights with pick_best method."""
        tracker = create_skill_tracker(lookback_periods=5)
        
        # Add skill records for two models
        for i in range(5):
            # Model A: good predictor
            tracker.update_skill(
                "model_a", "AAPL",
                np.array([1, 2, 3, 4, 5]).astype(float),
                np.array([1, 2, 3, 4, 5]).astype(float),
                f"2024-01-0{i+1}"
            )
            
            # Model B: bad predictor  
            tracker.update_skill(
                "model_b", "AAPL",
                np.array([1, 2, 3, 4, 5]).astype(float),
                np.array([5, 4, 3, 2, 1]).astype(float),  # Negative correlation
                f"2024-01-0{i+1}"
            )
        
        weights = tracker.compute_adaptive_weights(
            ["model_a", "model_b"], "AAPL", method="pick_best"
        )
        
        # Model A should get all weight
        assert weights["model_a"] == 1.0
        assert weights["model_b"] == 0.0
    
    def test_skill_history_export(self) -> None:
        """Test that skill history can be exported."""
        tracker = create_skill_tracker()
        
        tracker.update_skill(
            "model", "AAPL",
            np.array([0.01, 0.02]),
            np.array([0.01, 0.02]),
            "2024-01-01"
        )
        
        history = tracker.get_all_skill_history()
        
        assert "model" in history
        assert "AAPL" in history["model"]
        assert len(history["model"]["AAPL"]) == 1
        assert "ic" in history["model"]["AAPL"][0]
    
    def test_reset_clears_history(self) -> None:
        """Test that reset clears all history."""
        tracker = create_skill_tracker()
        
        tracker.update_skill(
            "model", "AAPL",
            np.array([0.01, 0.02]),
            np.array([0.01, 0.02]),
            "2024-01-01"
        )
        
        tracker.reset()
        
        history = tracker.get_all_skill_history()
        assert len(history) == 0
    
    def test_unknown_model_returns_nan(self) -> None:
        """Test that unknown model/asset returns NaN skill."""
        tracker = create_skill_tracker()
        
        skill = tracker.get_rolling_skill("unknown_model", "AAPL")
        
        assert np.isnan(skill["ic"])
        assert np.isnan(skill["directional_accuracy"])
        assert np.isnan(skill["rmse"])
        assert skill["n_periods"] == 0
