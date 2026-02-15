"""
Polymarket Trading Environment

Gym-style environment that replays historical market data.
Agent observes price/volume features and takes position-target actions.
"""

import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any

import gymnasium as gym
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from gymnasium import spaces


def safe_float(x, default=0.0):
    """Convert to float, returning default if NaN/inf."""
    try:
        val = float(x)
        if np.isnan(val) or np.isinf(val):
            return default
        return val
    except (TypeError, ValueError):
        return default


class DifferentialSharpeReward:
    """
    Differential Sharpe Ratio reward (Moody & Saffell, 2001).
    Provides dense reward signal that encourages high risk-adjusted returns.
    """
    
    def __init__(self, eta: float = 0.1):
        self.eta = eta
        self.A = 0.0  # EMA of returns
        self.B = 0.0  # EMA of squared returns
    
    def reset(self):
        self.A = 0.0
        self.B = 0.0
    
    def step(self, return_t: float) -> float:
        """Compute differential Sharpe reward for step return."""
        # Handle NaN input
        if np.isnan(return_t) or np.isinf(return_t):
            return 0.0
        
        # Update EMAs
        delta_A = return_t - self.A
        delta_B = return_t**2 - self.B
        
        self.A = self.A + self.eta * delta_A
        self.B = self.B + self.eta * delta_B
        
        # Compute differential Sharpe
        variance = self.B - self.A**2
        if variance < 1e-8:
            return return_t  # Fall back to raw return if no variance
        
        # Gradient of Sharpe w.r.t. new return
        reward = (delta_A * self.B - 0.5 * self.A * delta_B) / (variance ** 1.5 + 1e-8)
        return float(np.clip(reward, -10, 10))


class TransactionCostModel:
    """
    Price-dependent spread model.
    Wider spreads at price extremes (illiquid), tighter near 50¢.
    """
    
    def __init__(self):
        self.spread_schedule = {
            (0, 10): 200,      # 2% for <10¢
            (10, 25): 150,     # 1.5%
            (25, 75): 100,     # 1% (most liquid)
            (75, 90): 150,     # 1.5%
            (90, 100): 200,    # 2% for >90¢
        }
    
    def get_spread_bps(self, price_cents: int) -> int:
        """Return spread in basis points for given price."""
        for (lo, hi), spread in self.spread_schedule.items():
            if lo <= price_cents < hi:
                return spread
        return 100  # Default 1%
    
    def cost(self, old_pos: float, new_pos: float, price_cents: int) -> float:
        """
        Compute transaction cost for position change.
        
        Args:
            old_pos: Current position in dollars
            new_pos: Target position in dollars
            price_cents: Current YES price (1-99)
        
        Returns:
            Cost in dollars (positive = we pay)
        """
        delta = new_pos - old_pos
        if abs(delta) < 0.01:
            return 0.0
        
        spread_bps = self.get_spread_bps(price_cents)
        spread_pct = spread_bps / 10000
        
        # Cost is proportional to trade size and spread
        return abs(delta) * spread_pct


class PolymarketEnv(gym.Env):
    """
    Gym environment for trading a single Polymarket prediction market.
    
    State: 7 features normalized to [0,1] or [-1,1]
    Actions: 5 discrete position targets
    Reward: Differential Sharpe ratio
    """
    
    metadata = {'render_modes': ['human']}
    
    # Action space: position targets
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
        outcome: int,  # 1 if YES wins, 0 if NO wins
        initial_bankroll: float = 10.0,
        max_position_frac: float = 0.2,
        step_frequency: str = '1h',
        render_mode: Optional[str] = None
    ):
        """
        Args:
            market_data: DataFrame with columns [timestamp, price, volume, spread]
            outcome: Market resolution (1=YES, 0=NO)
            initial_bankroll: Starting capital
            max_position_frac: Max position as fraction of bankroll
            step_frequency: How often agent acts ('1h', '6h', '1D')
        """
        super().__init__()
        
        self.market_data = market_data.sort_values('timestamp').reset_index(drop=True)
        self.outcome = outcome
        self.initial_bankroll = initial_bankroll
        self.max_position_frac = max_position_frac
        self.step_frequency = step_frequency
        self.render_mode = render_mode
        
        # Generate timesteps
        self.timesteps = self._generate_timesteps()
        self.n_steps = len(self.timesteps)
        
        # Spaces
        self.action_space = spaces.Discrete(5)
        self.observation_space = spaces.Box(
            low=-1.0, high=1.0, shape=(7,), dtype=np.float32
        )
        
        # Components
        self.reward_fn = DifferentialSharpeReward()
        self.cost_model = TransactionCostModel()
        
        # State tracking
        self.current_step = 0
        self.bankroll = initial_bankroll
        self.position = 0.0  # Position in dollars
        self.entry_price = 0.0
        self.returns_history = []
        
    def _generate_timesteps(self) -> List[pd.Timestamp]:
        """Generate observation timesteps from market data."""
        if len(self.market_data) == 0:
            return []
        
        start = self.market_data['timestamp'].min()
        end = self.market_data['timestamp'].max()
        
        # Adjust frequency based on market duration
        duration_hours = (end - start).total_seconds() / 3600
        
        if duration_hours > 720:  # >30 days
            freq = '1D'
        elif duration_hours > 168:  # >7 days
            freq = '6h'
        else:
            freq = self.step_frequency
        
        return pd.date_range(start=start, end=end, freq=freq).tolist()
    
    def _get_state_at_time(self, t: pd.Timestamp) -> Dict[str, float]:
        """Extract state features from data up to time t."""
        data = self.market_data[self.market_data['timestamp'] <= t]
        
        if len(data) == 0:
            return {
                'price': 0.5,
                'time_remaining': 1.0,
                'volume_24h': 0.0,
                'volatility_24h': 0.0,
                'spread': 0.01,
            }
        
        # Last known values
        latest = data.iloc[-1]
        price = safe_float(latest.get('price', 0.5), 0.5)
        
        # Time remaining (normalized)
        total_duration = (self.timesteps[-1] - self.timesteps[0]).total_seconds()
        remaining = (self.timesteps[-1] - t).total_seconds()
        time_remaining = remaining / total_duration if total_duration > 0 else 0
        
        # 24h volume
        t_24h_ago = t - pd.Timedelta(hours=24)
        recent = data[data['timestamp'] > t_24h_ago]
        volume_24h = safe_float(recent['volume'].sum() if 'volume' in recent.columns else 0, 0.0)
        
        # 24h volatility (std of returns)
        volatility_24h = 0.0
        if len(recent) > 2 and 'price' in recent.columns:
            returns = recent['price'].pct_change().dropna()
            if len(returns) > 0:
                std_val = returns.std()
                volatility_24h = safe_float(std_val, 0.0)
        
        # Spread estimate
        spread = safe_float(latest.get('spread', 0.01), 0.01)
        
        return {
            'price': price,
            'time_remaining': time_remaining,
            'volume_24h': volume_24h,
            'volatility_24h': volatility_24h,
            'spread': spread,
        }
    
    def _normalize_state(self, state: Dict[str, float]) -> np.ndarray:
        """Convert state dict to normalized observation array."""
        # Normalize each feature with NaN safety
        price = safe_float(state['price'], 0.5)
        time_remaining = safe_float(state['time_remaining'], 0.5)
        
        # Log-normalize volume (assuming max ~1M)
        vol = safe_float(state['volume_24h'], 0.0)
        volume_24h = np.log1p(max(vol, 0)) / np.log1p(1e6)
        
        # Volatility (cap at 0.5)
        volatility = safe_float(state['volatility_24h'], 0.0)
        volatility_24h = min(max(volatility, 0) / 0.5, 1.0)
        
        # Spread (cap at 10%)
        spread_val = safe_float(state['spread'], 0.01)
        spread = min(max(spread_val, 0) / 0.1, 1.0)
        
        # Position (relative to max)
        max_pos = self.initial_bankroll * self.max_position_frac
        position_norm = self.position / max_pos if max_pos > 0 else 0
        
        # Unrealized P&L (relative to bankroll)
        if abs(self.position) > 0.01:
            unrealized = self.position * (price - self.entry_price)
            pnl_norm = unrealized / self.initial_bankroll
        else:
            pnl_norm = 0
        
        obs = np.array([
            price,
            time_remaining,
            volume_24h,
            volatility_24h,
            spread,
            np.clip(position_norm, -1, 1),
            np.clip(pnl_norm, -1, 1),
        ], dtype=np.float32)
        
        # Final safety check - replace any NaN with 0
        obs = np.nan_to_num(obs, nan=0.0, posinf=1.0, neginf=-1.0)
        
        return obs
    
    def reset(self, seed=None, options=None) -> Tuple[np.ndarray, Dict]:
        """Reset environment for new episode."""
        super().reset(seed=seed)
        
        self.current_step = 0
        self.bankroll = self.initial_bankroll
        self.position = 0.0
        self.entry_price = 0.0
        self.returns_history = []
        self.reward_fn.reset()
        
        # Get initial state
        if len(self.timesteps) > 0:
            state = self._get_state_at_time(self.timesteps[0])
        else:
            state = self._get_state_at_time(pd.Timestamp.now())
        
        obs = self._normalize_state(state)
        info = {'step': 0, 'bankroll': self.bankroll, 'position': self.position}
        
        return obs, info
    
    def step(self, action: int) -> Tuple[np.ndarray, float, bool, bool, Dict]:
        """
        Execute one step.
        
        Args:
            action: Position target (0-4)
        
        Returns:
            observation, reward, terminated, truncated, info
        """
        assert self.action_space.contains(action)
        
        # Get current state
        t = self.timesteps[self.current_step]
        state = self._get_state_at_time(t)
        price = state['price']
        price_cents = int(price * 100)
        
        # Compute target position
        target_frac = self.ACTION_TO_POSITION[action]
        max_pos = self.bankroll * self.max_position_frac
        target_pos = target_frac * max_pos
        
        # Execute position change
        old_pos = self.position
        
        if abs(target_pos - old_pos) > 0.01:
            # Transaction cost
            cost = self.cost_model.cost(old_pos, target_pos, price_cents)
            self.bankroll -= cost
            
            # Update position
            if abs(target_pos) > abs(old_pos):
                # Opening/increasing position
                if abs(old_pos) < 0.01:
                    self.entry_price = price
                else:
                    # Average entry price
                    total = abs(old_pos) + abs(target_pos - old_pos)
                    self.entry_price = (abs(old_pos) * self.entry_price + 
                                       abs(target_pos - old_pos) * price) / total
            
            self.position = target_pos
        
        # Compute step return (unrealized P&L change)
        if abs(self.position) > 0.01:
            step_return = self.position * (price - self.entry_price) / self.initial_bankroll
        else:
            step_return = 0.0
        
        self.returns_history.append(step_return)
        
        # Compute reward
        reward = self.reward_fn.step(step_return)
        
        # Advance step
        self.current_step += 1
        terminated = self.current_step >= self.n_steps
        truncated = False
        
        # Terminal resolution
        if terminated:
            # Final P&L based on market outcome
            if abs(self.position) > 0.01:
                # Resolution price: 1.0 if YES wins, 0.0 if NO wins
                resolution_price = float(self.outcome)
                final_pnl = self.position * (resolution_price - self.entry_price)
                self.bankroll += final_pnl
                
                # Terminal reward
                terminal_return = final_pnl / self.initial_bankroll
                reward += self.reward_fn.step(terminal_return)
        
        # Get next observation
        if not terminated:
            next_t = self.timesteps[self.current_step]
            next_state = self._get_state_at_time(next_t)
        else:
            next_state = state
        
        obs = self._normalize_state(next_state)
        
        info = {
            'step': self.current_step,
            'bankroll': self.bankroll,
            'position': self.position,
            'price': price,
            'entry_price': self.entry_price,
            'action': action,
            'target_position': target_pos,
        }
        
        return obs, reward, terminated, truncated, info
    
    def render(self):
        """Render current state."""
        if self.render_mode == 'human':
            print(f"Step {self.current_step}/{self.n_steps} | "
                  f"Bankroll: ${self.bankroll:.2f} | "
                  f"Position: ${self.position:.2f}")


def create_env_from_market(
    market_id: str,
    markets_df: pd.DataFrame,
    trades_dir: str,
    token_to_market: Dict[str, str],
    **env_kwargs
) -> PolymarketEnv:
    """
    Factory function to create environment from market ID.
    
    This is a simplified version - in production you'd load actual trades.
    For now, we generate synthetic price series from market metadata.
    """
    market = markets_df[markets_df['id'] == market_id].iloc[0]
    
    # Get market resolution
    prices = json.loads(market['outcome_prices'])
    outcome = 1 if float(prices[0]) > 0.99 else 0
    
    # Generate synthetic price series (TODO: use actual trades)
    created = pd.to_datetime(market['created_at'])
    end = pd.to_datetime(market['end_date'])
    
    if pd.isna(created) or pd.isna(end):
        # Fallback
        created = pd.Timestamp('2024-01-01', tz='UTC')
        end = pd.Timestamp('2024-01-08', tz='UTC')
    
    # Generate hourly timestamps
    timestamps = pd.date_range(start=created, end=end, freq='1h')
    
    # Generate random walk price series ending at outcome
    n = len(timestamps)
    if n < 2:
        n = 168  # 1 week
        timestamps = pd.date_range(start=created, periods=n, freq='1h')
    
    # Random walk from 0.5 to outcome
    start_price = 0.5
    end_price = 0.95 if outcome == 1 else 0.05
    
    # Linear drift + noise
    drift = np.linspace(start_price, end_price, n)
    noise = np.cumsum(np.random.randn(n) * 0.02)
    noise = noise - noise[-1] * np.linspace(0, 1, n)  # Zero out at end
    
    prices = np.clip(drift + noise, 0.01, 0.99)
    
    # Create DataFrame
    market_data = pd.DataFrame({
        'timestamp': timestamps[:len(prices)],
        'price': prices,
        'volume': np.random.exponential(1000, len(prices)),
        'spread': 0.01,
    })
    
    return PolymarketEnv(market_data, outcome, **env_kwargs)
