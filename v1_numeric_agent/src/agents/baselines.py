"""
Baseline agents for Polymarket trading.

RandomAgent: Random position changes (lower bound)
KellyAgent: Exploits calibration bias (strong baseline)
"""

import json
from pathlib import Path
from typing import Dict, Optional

import numpy as np


class RandomAgent:
    """
    Random baseline that holds positions for multiple steps.
    Avoids excessive churn by not rerolling every step.
    """
    
    def __init__(self, hold_for_steps: int = 5, seed: Optional[int] = None):
        """
        Args:
            hold_for_steps: How many steps to hold before reconsidering
            seed: Random seed for reproducibility
        """
        self.hold_for = hold_for_steps
        self.rng = np.random.default_rng(seed)
        
        self.current_action = None
        self.steps_held = 0
    
    def reset(self):
        """Reset agent state for new episode."""
        self.current_action = None
        self.steps_held = 0
    
    def act(self, observation: np.ndarray) -> int:
        """
        Choose action based on random policy.
        
        Args:
            observation: Environment state (unused)
        
        Returns:
            Action (0-4)
        """
        # Hold position or choose new one
        if self.current_action is None or self.steps_held >= self.hold_for:
            self.current_action = self.rng.integers(0, 5)
            self.steps_held = 0
        else:
            self.steps_held += 1
        
        return self.current_action


class KellyAgent:
    """
    Kelly betting agent that exploits calibration bias.
    
    Uses pre-computed calibration table mapping price buckets to
    actual win rates. Bets proportionally to edge via Kelly formula.
    """
    
    def __init__(
        self,
        calibration_table: Dict[int, float],
        kelly_fraction: float = 0.5,
        min_edge: float = 0.02,
        # Action thresholds based on edge magnitude (not raw Kelly)
        edge_threshold_half: float = 0.03,  # 3% edge → half position
        edge_threshold_full: float = 0.10,  # 10% edge → full position
    ):
        """
        Args:
            calibration_table: {price_bucket: actual_win_rate}
            kelly_fraction: Fraction of Kelly bet (0.5 = half-Kelly for safety)
            min_edge: Minimum edge to bet (default 2%)
            edge_threshold_half: Edge required for half position
            edge_threshold_full: Edge required for full position
        """
        self.table = calibration_table
        self.fraction = kelly_fraction
        self.min_edge = min_edge
        self.edge_threshold_half = edge_threshold_half
        self.edge_threshold_full = edge_threshold_full
    
    def reset(self):
        """Reset agent state for new episode."""
        pass  # Stateless agent
    
    def _get_actual_prob(self, price_cents: int) -> float:
        """Look up actual win probability from calibration table."""
        if not self.table:
            return price_cents / 100.0  # Fall back to implied
        
        # Find nearest bucket (buckets are at 0, 5, 10, ... 95)
        buckets = list(self.table.keys())
        nearest = min(buckets, key=lambda x: abs(x - price_cents))
        return self.table[nearest]
    
    def act(self, observation: np.ndarray) -> int:
        """
        Choose action based on Kelly criterion.
        
        Args:
            observation: [price, time_remaining, volume, volatility, spread, position, pnl]
        
        Returns:
            Action (0-4)
        """
        # Extract price from observation (first feature, already normalized 0-1)
        price = observation[0]
        price_cents = int(price * 100)
        
        # Lookup actual probability
        actual_prob = self._get_actual_prob(price_cents)
        implied_prob = price
        
        # Compute edge
        edge = actual_prob - implied_prob
        
        # No bet if edge too small
        if abs(edge) < self.min_edge:
            return 2  # Flat
        
        # Map edge to action based on magnitude
        if edge > 0:
            # Buy YES (actual prob higher than implied)
            if edge >= self.edge_threshold_full:
                return 4  # Full long
            elif edge >= self.edge_threshold_half:
                return 3  # Half long
            else:
                return 2  # Flat (edge exists but too small)
        
        else:
            # Sell YES (actual prob lower than implied)
            neg_edge = -edge
            if neg_edge >= self.edge_threshold_full:
                return 0  # Full short
            elif neg_edge >= self.edge_threshold_half:
                return 1  # Half short
            else:
                return 2  # Flat


def load_kelly_agent(calibration_path: str, **kwargs) -> KellyAgent:
    """Load Kelly agent from calibration table file."""
    with open(calibration_path) as f:
        data = json.load(f)
    
    # Convert string keys to int
    table = {int(k): v for k, v in data['calibration_table'].items()}
    
    return KellyAgent(table, **kwargs)
