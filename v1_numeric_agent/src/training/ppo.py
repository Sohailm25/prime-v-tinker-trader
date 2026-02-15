"""
Minimal PPO Implementation for Polymarket Trading

Proximal Policy Optimization with:
- MLP policy network (actor-critic)
- GAE advantage estimation
- Clipped surrogate objective
"""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Categorical
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass


@dataclass
class PPOConfig:
    """PPO hyperparameters."""
    state_dim: int = 7
    action_dim: int = 5
    hidden_dim: int = 64
    lr: float = 3e-4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_epsilon: float = 0.2
    entropy_coef: float = 0.01
    value_coef: float = 0.5
    max_grad_norm: float = 0.5
    ppo_epochs: int = 4
    batch_size: int = 64
    device: str = "cpu"


class ActorCritic(nn.Module):
    """
    Actor-Critic network with shared feature extractor.
    
    Architecture:
        Input (7) -> Dense(64) -> ReLU -> Dense(64) -> ReLU
        -> Actor head (5 actions)
        -> Critic head (1 value)
    """
    
    def __init__(self, state_dim: int, action_dim: int, hidden_dim: int = 64):
        super().__init__()
        
        # Shared feature extractor
        self.features = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        
        # Actor head (policy)
        self.actor = nn.Linear(hidden_dim, action_dim)
        
        # Critic head (value function)
        self.critic = nn.Linear(hidden_dim, 1)
        
        # Initialize weights
        self._init_weights()
    
    def _init_weights(self):
        """Initialize weights with orthogonal initialization."""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.orthogonal_(module.weight, gain=np.sqrt(2))
                nn.init.zeros_(module.bias)
        
        # Smaller init for output layers
        nn.init.orthogonal_(self.actor.weight, gain=0.01)
        nn.init.orthogonal_(self.critic.weight, gain=1.0)
    
    def forward(self, state: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass.
        
        Args:
            state: (batch, state_dim) tensor
        
        Returns:
            action_logits: (batch, action_dim)
            value: (batch, 1)
        """
        features = self.features(state)
        action_logits = self.actor(features)
        value = self.critic(features)
        return action_logits, value
    
    def get_action(self, state: torch.Tensor, deterministic: bool = False) -> Tuple[int, float, float]:
        """
        Sample action from policy.
        
        Returns:
            action: selected action
            log_prob: log probability of action
            value: estimated value
        """
        with torch.no_grad():
            logits, value = self.forward(state)
            dist = Categorical(logits=logits)
            
            if deterministic:
                action = logits.argmax(dim=-1)
            else:
                action = dist.sample()
            
            log_prob = dist.log_prob(action)
        
        return action.item(), log_prob.item(), value.item()
    
    def evaluate(self, states: torch.Tensor, actions: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Evaluate actions for PPO update.
        
        Returns:
            log_probs: log probabilities of actions
            values: state values
            entropy: policy entropy
        """
        logits, values = self.forward(states)
        dist = Categorical(logits=logits)
        
        log_probs = dist.log_prob(actions)
        entropy = dist.entropy()
        
        return log_probs, values.squeeze(-1), entropy


class PPOBuffer:
    """
    Rollout buffer for storing trajectories.
    """
    
    def __init__(self, capacity: int = 2048):
        self.capacity = capacity
        self.reset()
    
    def reset(self):
        """Clear buffer."""
        self.states: List[np.ndarray] = []
        self.actions: List[int] = []
        self.rewards: List[float] = []
        self.log_probs: List[float] = []
        self.values: List[float] = []
        self.dones: List[bool] = []
    
    def add(self, state: np.ndarray, action: int, reward: float, 
            log_prob: float, value: float, done: bool):
        """Add transition to buffer."""
        self.states.append(state)
        self.actions.append(action)
        self.rewards.append(reward)
        self.log_probs.append(log_prob)
        self.values.append(value)
        self.dones.append(done)
    
    def __len__(self):
        return len(self.states)
    
    def compute_returns_and_advantages(
        self, 
        gamma: float = 0.99, 
        gae_lambda: float = 0.95,
        last_value: float = 0.0
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Compute returns and GAE advantages.
        
        Args:
            gamma: Discount factor
            gae_lambda: GAE lambda
            last_value: Bootstrap value for terminal state
        
        Returns:
            returns: Discounted returns
            advantages: GAE advantages
        """
        n = len(self.rewards)
        advantages = np.zeros(n, dtype=np.float32)
        returns = np.zeros(n, dtype=np.float32)
        
        # GAE computation (backwards)
        gae = 0.0
        next_value = last_value
        
        for t in reversed(range(n)):
            if self.dones[t]:
                next_value = 0.0
                gae = 0.0
            
            delta = self.rewards[t] + gamma * next_value - self.values[t]
            gae = delta + gamma * gae_lambda * gae
            advantages[t] = gae
            returns[t] = advantages[t] + self.values[t]
            next_value = self.values[t]
        
        return returns, advantages
    
    def get_batches(
        self, 
        batch_size: int,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        last_value: float = 0.0,
        device: str = "cpu"
    ):
        """
        Generate minibatches for PPO update.
        
        Yields:
            states, actions, old_log_probs, returns, advantages
        """
        returns, advantages = self.compute_returns_and_advantages(
            gamma, gae_lambda, last_value
        )
        
        # Normalize advantages
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        
        # Convert to tensors
        states = torch.FloatTensor(np.array(self.states)).to(device)
        actions = torch.LongTensor(self.actions).to(device)
        old_log_probs = torch.FloatTensor(self.log_probs).to(device)
        returns = torch.FloatTensor(returns).to(device)
        advantages = torch.FloatTensor(advantages).to(device)
        
        # Generate random permutation
        n = len(self.states)
        indices = np.random.permutation(n)
        
        # Yield batches
        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            batch_indices = indices[start:end]
            
            yield (
                states[batch_indices],
                actions[batch_indices],
                old_log_probs[batch_indices],
                returns[batch_indices],
                advantages[batch_indices],
            )


class PPOAgent:
    """
    PPO Agent for Polymarket trading.
    """
    
    def __init__(self, config: Optional[PPOConfig] = None):
        self.config = config or PPOConfig()
        
        self.device = torch.device(self.config.device)
        
        # Initialize network
        self.network = ActorCritic(
            self.config.state_dim,
            self.config.action_dim,
            self.config.hidden_dim
        ).to(self.device)
        
        # Optimizer
        self.optimizer = optim.Adam(
            self.network.parameters(),
            lr=self.config.lr
        )
        
        # Buffer
        self.buffer = PPOBuffer()
        
        # Training stats
        self.total_steps = 0
        self.total_episodes = 0
    
    def act(self, state: np.ndarray, deterministic: bool = False) -> Tuple[int, float, float]:
        """
        Select action given state.
        
        Returns:
            action, log_prob, value
        """
        state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        return self.network.get_action(state_tensor, deterministic)
    
    def store_transition(self, state: np.ndarray, action: int, reward: float,
                        log_prob: float, value: float, done: bool):
        """Store transition in buffer."""
        self.buffer.add(state, action, reward, log_prob, value, done)
        self.total_steps += 1
        if done:
            self.total_episodes += 1
    
    def update(self, last_value: float = 0.0) -> Dict[str, float]:
        """
        Perform PPO update.
        
        Returns:
            Dictionary of training metrics
        """
        if len(self.buffer) == 0:
            return {}
        
        # Metrics accumulators
        policy_losses = []
        value_losses = []
        entropies = []
        clip_fractions = []
        
        # Multiple epochs over the data
        for _ in range(self.config.ppo_epochs):
            for batch in self.buffer.get_batches(
                self.config.batch_size,
                self.config.gamma,
                self.config.gae_lambda,
                last_value,
                self.config.device
            ):
                states, actions, old_log_probs, returns, advantages = batch
                
                # Evaluate current policy
                log_probs, values, entropy = self.network.evaluate(states, actions)
                
                # Policy loss (clipped surrogate)
                ratio = torch.exp(log_probs - old_log_probs)
                surr1 = ratio * advantages
                surr2 = torch.clamp(
                    ratio, 
                    1 - self.config.clip_epsilon, 
                    1 + self.config.clip_epsilon
                ) * advantages
                policy_loss = -torch.min(surr1, surr2).mean()
                
                # Value loss
                value_loss = 0.5 * ((returns - values) ** 2).mean()
                
                # Entropy bonus
                entropy_loss = -entropy.mean()
                
                # Total loss
                loss = (
                    policy_loss 
                    + self.config.value_coef * value_loss 
                    + self.config.entropy_coef * entropy_loss
                )
                
                # Optimize
                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(
                    self.network.parameters(), 
                    self.config.max_grad_norm
                )
                self.optimizer.step()
                
                # Track metrics
                policy_losses.append(policy_loss.item())
                value_losses.append(value_loss.item())
                entropies.append(-entropy_loss.item())
                
                # Clip fraction
                with torch.no_grad():
                    clip_frac = (
                        (ratio - 1).abs() > self.config.clip_epsilon
                    ).float().mean().item()
                    clip_fractions.append(clip_frac)
        
        # Clear buffer
        self.buffer.reset()
        
        return {
            "policy_loss": np.mean(policy_losses),
            "value_loss": np.mean(value_losses),
            "entropy": np.mean(entropies),
            "clip_fraction": np.mean(clip_fractions),
        }
    
    def save(self, path: str):
        """Save model checkpoint."""
        torch.save({
            "network_state_dict": self.network.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "config": self.config,
            "total_steps": self.total_steps,
            "total_episodes": self.total_episodes,
        }, path)
    
    def load(self, path: str):
        """Load model checkpoint."""
        checkpoint = torch.load(path, map_location=self.device)
        self.network.load_state_dict(checkpoint["network_state_dict"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        self.total_steps = checkpoint.get("total_steps", 0)
        self.total_episodes = checkpoint.get("total_episodes", 0)


if __name__ == "__main__":
    # Quick test
    config = PPOConfig()
    agent = PPOAgent(config)
    
    # Simulate a few steps
    for _ in range(100):
        state = np.random.randn(7).astype(np.float32)
        action, log_prob, value = agent.act(state)
        reward = np.random.randn()
        done = np.random.random() < 0.1
        
        agent.store_transition(state, action, reward, log_prob, value, done)
    
    # Update
    metrics = agent.update()
    print(f"PPO Test - Metrics: {metrics}")
    print("✓ PPO implementation working")
