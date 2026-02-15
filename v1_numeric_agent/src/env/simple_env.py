"""
Simplified Polymarket Environment for Debugging

Simpler reward function (raw return) to help PPO learn basic trading behavior.
"""

import numpy as np
import pandas as pd
import gymnasium as gym
from gymnasium import spaces
from typing import Dict, List, Optional, Tuple


class SimplePolymarketEnv(gym.Env):
    """
    Simplified trading environment:
    - Simple return-based reward
    - Clear position/price dynamics
    - Good for debugging RL
    """
    
    metadata = {'render_modes': ['human']}
    
    # Position targets
    ACTION_TO_POSITION = {
        0: -1.0,   # Full short
        1: -0.5,   # Half short
        2:  0.0,   # Flat
        3: +0.5,   # Half long
        4: +1.0,   # Full long
    }
    
    def __init__(
        self,
        market_data: pd.DataFrame,
        outcome: int,
        initial_bankroll: float = 10.0,
        max_position_frac: float = 0.2,
        transaction_cost: float = 0.01,  # 1% flat
    ):
        super().__init__()
        
        self.market_data = market_data.sort_values('timestamp').reset_index(drop=True)
        self.outcome = outcome
        self.initial_bankroll = initial_bankroll
        self.max_position_frac = max_position_frac
        self.transaction_cost = transaction_cost
        
        # Generate steps (every 6 hours)
        self.prices = self.market_data['price'].values
        self.n_steps = len(self.prices)
        
        # Spaces
        self.action_space = spaces.Discrete(5)
        self.observation_space = spaces.Box(
            low=-1.0, high=1.0, shape=(4,), dtype=np.float32
        )
        
        # State
        self.current_step = 0
        self.bankroll = initial_bankroll
        self.position = 0.0  # In dollars
        self.entry_price = 0.0
        self.prev_bankroll = initial_bankroll
        
    def _get_obs(self) -> np.ndarray:
        """Get observation: [price, time_remaining, position_normalized, unrealized_pnl_normalized]"""
        price = self.prices[min(self.current_step, self.n_steps - 1)]
        time_remaining = 1.0 - self.current_step / max(self.n_steps - 1, 1)
        
        max_pos = self.initial_bankroll * self.max_position_frac
        position_norm = self.position / max_pos if max_pos > 0 else 0
        
        if abs(self.position) > 0.01:
            unrealized = self.position * (price - self.entry_price)
            pnl_norm = unrealized / self.initial_bankroll
        else:
            pnl_norm = 0
        
        return np.array([
            price,
            time_remaining,
            np.clip(position_norm, -1, 1),
            np.clip(pnl_norm, -1, 1),
        ], dtype=np.float32)
    
    def reset(self, seed=None, options=None) -> Tuple[np.ndarray, Dict]:
        super().reset(seed=seed)
        
        self.current_step = 0
        self.bankroll = self.initial_bankroll
        self.position = 0.0
        self.entry_price = 0.0
        self.prev_bankroll = self.initial_bankroll
        
        return self._get_obs(), {'bankroll': self.bankroll}
    
    def step(self, action: int) -> Tuple[np.ndarray, float, bool, bool, Dict]:
        price = self.prices[min(self.current_step, self.n_steps - 1)]
        
        # Compute target position
        target_frac = self.ACTION_TO_POSITION[action]
        max_pos = self.bankroll * self.max_position_frac
        target_pos = target_frac * max_pos
        
        # Execute trade
        old_pos = self.position
        trade_size = abs(target_pos - old_pos)
        
        if trade_size > 0.01:
            # Transaction cost
            cost = trade_size * self.transaction_cost
            self.bankroll -= cost
            
            # Update position
            if abs(target_pos) > abs(old_pos):
                if abs(old_pos) < 0.01:
                    self.entry_price = price
                else:
                    total = abs(old_pos) + abs(target_pos - old_pos)
                    self.entry_price = (abs(old_pos) * self.entry_price + 
                                       abs(target_pos - old_pos) * price) / total
            
            self.position = target_pos
        
        # Advance
        self.current_step += 1
        terminated = self.current_step >= self.n_steps
        
        # Terminal resolution
        if terminated and abs(self.position) > 0.01:
            resolution_price = float(self.outcome)
            final_pnl = self.position * (resolution_price - self.entry_price)
            self.bankroll += final_pnl
            self.position = 0.0
        
        # Simple reward: change in bankroll (normalized)
        reward = (self.bankroll - self.prev_bankroll) / self.initial_bankroll
        self.prev_bankroll = self.bankroll
        
        return self._get_obs(), reward, terminated, False, {
            'bankroll': self.bankroll,
            'position': self.position,
            'price': price,
        }


def create_simple_env(outcome: int = None, seed: int = None):
    """Create simple env with random price series."""
    rng = np.random.default_rng(seed)
    
    if outcome is None:
        outcome = rng.integers(0, 2)
    
    # Generate price series
    n_steps = rng.integers(50, 100)
    
    start_price = rng.uniform(0.3, 0.7)
    end_price = 0.95 if outcome == 1 else 0.05
    
    t = np.linspace(0, 1, n_steps)
    drift = start_price + (end_price - start_price) * t
    noise = np.cumsum(rng.standard_normal(n_steps) * 0.03)
    noise = noise - noise * t
    
    prices = np.clip(drift + noise, 0.01, 0.99)
    
    timestamps = pd.date_range(start="2024-01-01", periods=n_steps, freq="6h")
    market_data = pd.DataFrame({
        'timestamp': timestamps,
        'price': prices,
    })
    
    return SimplePolymarketEnv(market_data, outcome)


if __name__ == "__main__":
    # Test the environment
    env = create_simple_env(outcome=1, seed=42)
    
    obs, info = env.reset()
    print(f"Initial obs: {obs}")
    print(f"Initial bankroll: ${info['bankroll']:.2f}")
    
    # Run random episode
    total_reward = 0
    for _ in range(100):
        action = env.action_space.sample()
        obs, reward, done, _, info = env.step(action)
        total_reward += reward
        if done:
            break
    
    print(f"Final bankroll: ${info['bankroll']:.2f}")
    print(f"Total reward: {total_reward:.4f}")
    print(f"Return: {(info['bankroll'] - 10) / 10 * 100:+.2f}%")
