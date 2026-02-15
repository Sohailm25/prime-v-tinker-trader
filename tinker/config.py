"""
Central configuration for Polymarket Trader v2 Tinker training.
"""

import os
from dataclasses import dataclass


@dataclass
class Config:
    """Shared configuration for all training scripts."""
    
    # API & Paths
    tinker_api_key: str = os.getenv("TINKER_API_KEY", "")  # Set via env var
    base_url: str | None = None  # Use default Tinker endpoint
    
    # Data paths
    dataset_path: str = "../environments/polymarket_trader/polymarket_trader/data/precomputed_dataset.json"
    sft_dataset_path: str = "./data/sft_dataset.jsonl"
    
    # Model
    model_name: str = "Qwen/Qwen3-4B-Instruct-2507"  # Instruct model, no thinking by design
    
    # SFT Hyperparameters
    sft_batch_size: int = 32
    sft_learning_rate: float = 1e-4
    sft_epochs: int = 3
    sft_max_length: int = 2048
    sft_lora_rank: int = 32
    sft_save_every: int = 50  # Save checkpoint every N steps
    sft_log_path: str = "./logs/sft"
    sft_checkpoint_name: str = "sft_final"
    
    # PPO/RL Hyperparameters
    ppo_batch_size: int = 64
    ppo_group_size: int = 8  # Sample 8 actions per prompt for advantage centering
    ppo_learning_rate: float = 1e-5
    ppo_kl_penalty_coef: float = 0.03
    ppo_max_tokens: int = 16
    ppo_lora_rank: int = 32
    ppo_save_every: int = 20
    ppo_entropy_coef: float = 0.05  # Entropy bonus coefficient (higher = more exploration)
    ppo_log_path: str = "./logs/ppo"
    ppo_num_batches: int = 100  # How many RL batches to run
    
    # Evaluation
    eval_temperature: float = 0.1  # Near-greedy sampling
    eval_num_samples: int = 1
    
    # Reward function parameters
    transaction_cost: float = 0.01  # 1 cent per trade
    
    # TTL for checkpoints (7 days)
    ttl_seconds: int = 604800
    
    # System prompt (with /no_think for Qwen3 Instruct)
    system_prompt: str = """You are a prediction market trading agent. Analyze the market information and decide whether to BUY_YES, BUY_NO, or HOLD.

Respond with only one of these three actions: BUY_YES, BUY_NO, or HOLD."""


def get_config() -> Config:
    """Get the global configuration instance."""
    return Config()
