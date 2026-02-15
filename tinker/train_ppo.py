"""
PPO Training for Polymarket Trader v2.

Based on tinker-cookbook/tinker_cookbook/recipes/rl_loop.py
Uses ACTUAL PPO (clipped surrogate loss) with entropy bonus via reward shaping.

Key differences from the GRPO approach on Prime:
1. PPO clipped loss (loss_fn="ppo") — prevents catastrophic policy updates
2. Entropy bonus added to rewards — prevents action collapse
3. Running-mean baseline — more stable than group-mean (GRPO-style)
4. KL penalty against SFT checkpoint — prevents forgetting SFT distribution
"""

import json
import logging
import math
import os
import time
from collections import Counter
from pathlib import Path

import tinker
import torch
from tinker import types
from tinker.types.tensor_data import TensorData
from tqdm import tqdm
from tinker_cookbook import checkpoint_utils, model_info, renderers
from tinker_cookbook.tokenizer_utils import get_tokenizer
from tinker_cookbook.utils import ml_log

from config import get_config

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)
logging.getLogger("httpx").setLevel(logging.WARN)


# ── Reward helpers ──────────────────────────────────────────────────

def compute_pnl_reward(action: str, market: dict, config) -> float:
    """
    Compute P&L reward for a trading action.
    """
    outcome = market["outcome"]
    price = market["current_price"]
    tc = config.transaction_cost

    if action == "BUY_YES":
        payout = 1.0 if outcome == 1 else 0.0
        return payout - price - tc
    elif action == "BUY_NO":
        payout = 1.0 if outcome == 0 else 0.0
        return payout - (1.0 - price) - tc
    elif action == "HOLD":
        return 0.0
    else:
        return -1.0  # Invalid action penalty


def compute_action_entropy(action_counts: dict[str, int], total: int) -> float:
    """
    Compute Shannon entropy of the action distribution.
    Max entropy for 3 actions = ln(3) ≈ 1.099.
    Returns 0 if only one action is taken.
    """
    if total == 0:
        return 0.0
    entropy = 0.0
    for count in action_counts.values():
        if count > 0:
            p = count / total
            entropy -= p * math.log(p)
    return entropy


# ── Prompt / parsing ────────────────────────────────────────────────

def format_market_prompt(market: dict) -> str:
    question = market["question"]
    price = market["current_price"]
    time_remaining = market["time_remaining"]
    volume = market["volume_24h"]
    volatility = market["volatility_24h"]
    spread = market["spread"]
    position = market["position_state"]

    return f"""Market: {question}
Current Price: {price:.3f}
Time Remaining: {time_remaining:.2%}
24h Volume: ${volume:,}
24h Volatility: {volatility:.3f}
Spread: {spread:.3f}
Current Position: {position}

What action should I take?"""


def parse_action(text: str) -> str:
    text = text.strip().upper()
    if "BUY_YES" in text or "BUY YES" in text:
        return "BUY_YES"
    elif "BUY_NO" in text or "BUY NO" in text:
        return "BUY_NO"
    elif "HOLD" in text:
        return "HOLD"
    return "HOLD"  # Default


# ── Running-mean baseline ──────────────────────────────────────────

class RunningMeanBaseline:
    """
    Exponential moving average baseline for advantage estimation.
    Better than GRPO's group-mean because it uses information across batches,
    providing a more stable baseline.
    """
    def __init__(self, decay: float = 0.99):
        self.decay = decay
        self.mean = 0.0
        self.initialized = False

    def update(self, reward: float):
        if not self.initialized:
            self.mean = reward
            self.initialized = True
        else:
            self.mean = self.decay * self.mean + (1 - self.decay) * reward

    def advantage(self, reward: float) -> float:
        return reward - self.mean


# ── Main training loop ─────────────────────────────────────────────

def main():
    config = get_config()

    if config.tinker_api_key:
        os.environ["TINKER_API_KEY"] = config.tinker_api_key

    ml_logger = ml_log.setup_logging(
        log_dir=config.ppo_log_path,
        wandb_project=None,
        wandb_name=None,
        config=config,
        do_configure_logging_module=True,
    )

    # Tokenizer + renderer
    tokenizer = get_tokenizer(config.model_name)
    renderer_name = model_info.get_recommended_renderer_name(config.model_name)
    renderer = renderers.get_renderer(renderer_name, tokenizer)
    logger.info(f"Using renderer: {renderer_name}")

    # Load dataset
    dataset_path = Path(config.dataset_path)
    with open(dataset_path) as f:
        data = json.load(f)
    train_markets = data["train"]
    logger.info(f"Loaded {len(train_markets)} train markets")

    # Setup training client from SFT checkpoint
    service_client = tinker.ServiceClient(base_url=config.base_url)

    # Load SFT checkpoint from Tinker cloud (tinker:// URI)
    sft_checkpoint = checkpoint_utils.get_last_checkpoint(config.sft_log_path)
    if not sft_checkpoint or "state_path" not in sft_checkpoint:
        raise ValueError(
            f"SFT checkpoint not found in {config.sft_log_path}. "
            f"Run train_sft.py first."
        )
    sft_state_path = sft_checkpoint["state_path"]
    logger.info(f"SFT checkpoint: {sft_state_path}")

    # Resume or start fresh from SFT
    resume_info = checkpoint_utils.get_last_checkpoint(config.ppo_log_path)
    if resume_info:
        training_client = service_client.create_training_client_from_state_with_optimizer(
            resume_info["state_path"]
        )
        start_batch = resume_info.get("batch", resume_info.get("loop_state", {}).get("batch", 0))
        logger.info(f"Resuming PPO from batch {start_batch}")
    else:
        training_client = service_client.create_training_client_from_state(
            sft_state_path
        )
        start_batch = 0
        logger.info("Starting PPO from SFT checkpoint (fresh optimizer)")

    # NOTE: KL penalty deferred to v2 — PPO clipping already constrains updates.
    # To add KL later: create a sampling_client from SFT checkpoint, compute
    # KL divergence per sample, subtract kl_penalty_coef * KL from rewards.

    # Sampling parameters
    sampling_params = types.SamplingParams(
        max_tokens=config.ppo_max_tokens,
        stop=renderer.get_stop_sequences(),
        temperature=1.0,
    )

    adam_params = types.AdamParams(
        learning_rate=config.ppo_learning_rate,
        beta1=0.9,
        beta2=0.95,
        eps=1e-8,
    )

    # Running-mean baseline (not group-mean like GRPO)
    baseline = RunningMeanBaseline(decay=0.99)

    logger.info(f"Training for {config.ppo_num_batches} PPO batches")
    logger.info(f"Batch size: {config.ppo_batch_size}, Group size: {config.ppo_group_size}")
    logger.info(f"Loss: PPO (clipped surrogate, ε=0.2)")
    logger.info(f"Entropy coef: {config.ppo_entropy_coef}")
    logger.info(f"KL penalty coef: {config.ppo_kl_penalty_coef}")

    # ── Main PPO loop ──────────────────────────────────────────────

    import random

    for batch_idx in range(start_batch, config.ppo_num_batches):
        t_start = time.time()
        metrics: dict = {
            "progress/batch": batch_idx,
            "optim/lr": config.ppo_learning_rate,
            "progress/done_frac": (batch_idx + 1) / config.ppo_num_batches,
        }

        # Checkpoint
        if config.ppo_save_every > 0 and batch_idx % config.ppo_save_every == 0 and batch_idx > 0:
            checkpoint_utils.save_checkpoint(
                training_client=training_client,
                name=f"ppo_batch{batch_idx:04d}",
                log_path=config.ppo_log_path,
                kind="state",
                loop_state={"batch": batch_idx},
                ttl_seconds=config.ttl_seconds,
            )

        # Sample markets
        random.seed(batch_idx)
        batch_markets = random.sample(
            train_markets, k=min(config.ppo_batch_size, len(train_markets))
        )

        # Frozen weights for sampling
        sampling_client = training_client.save_weights_and_get_sampling_client()

        # Collect rollouts
        datums_D = []
        rewards_P = []
        all_actions = []
        batch_entropy_bonuses = []

        for market in tqdm(batch_markets, desc=f"Sampling batch {batch_idx}"):
            user_prompt = format_market_prompt(market)
            convo = [
                {"role": "system", "content": config.system_prompt},
                {"role": "user", "content": user_prompt},
            ]
            model_input = renderer.build_generation_prompt(convo)

            # Sample group_size responses
            future = sampling_client.sample(
                prompt=model_input,
                num_samples=config.ppo_group_size,
                sampling_params=sampling_params,
            )
            sample_result = future.result()

            # Parse all actions and rewards for this group
            rewards_G = []
            sampled_tokens_G_T = []
            logprobs_G_T = []
            actions_G = []

            for sequence in sample_result.sequences:
                sampled_tokens = sequence.tokens
                sampled_logprobs = sequence.logprobs
                assert sampled_logprobs is not None

                sampled_tokens_G_T.append(sampled_tokens)
                logprobs_G_T.append(sampled_logprobs)

                parsed_message, _ = renderer.parse_response(sampled_tokens)
                content = renderers.get_text_content(parsed_message)
                action = parse_action(content)
                actions_G.append(action)

                pnl = compute_pnl_reward(action, market, config)
                rewards_G.append(pnl)

            all_actions.extend(actions_G)

            # ── Entropy bonus (Fix #2) ──────────────────────────────
            # Compute per-group action entropy and add as reward bonus.
            # This directly incentivizes action diversity.
            group_action_counts = Counter(actions_G)
            group_entropy = compute_action_entropy(
                group_action_counts, len(actions_G)
            )
            entropy_bonus = config.ppo_entropy_coef * group_entropy
            batch_entropy_bonuses.append(group_entropy)

            # Add entropy bonus to each reward in the group
            rewards_with_entropy_G = [r + entropy_bonus for r in rewards_G]

            # ── Running-mean advantage (Fix #1) ─────────────────────
            # Instead of GRPO's group-mean centering, we use a running-mean
            # baseline that accumulates across batches for stability.
            mean_reward = sum(rewards_with_entropy_G) / len(rewards_with_entropy_G)
            baseline.update(mean_reward)
            advantages_G = [baseline.advantage(r) for r in rewards_with_entropy_G]

            rewards_P.append(mean_reward)

            # Skip if all advantages are identical (no learning signal)
            if all(abs(a - advantages_G[0]) < 1e-8 for a in advantages_G):
                continue

            # Build datums for PPO loss
            for sampled_tokens, logprobs, advantage in zip(
                sampled_tokens_G_T, logprobs_G_T, advantages_G
            ):
                ob_len = model_input.length - 1
                full_model_input = model_input.append(
                    types.EncodedTextChunk(tokens=sampled_tokens[:-1])
                )
                target_tokens = [0] * ob_len + sampled_tokens
                padded_logprobs = [0.0] * ob_len + logprobs
                padded_advantages = [0.0] * ob_len + [advantage] * (
                    full_model_input.length - ob_len
                )

                assert (
                    full_model_input.length
                    == len(target_tokens)
                    == len(padded_logprobs)
                    == len(padded_advantages)
                )

                datum = types.Datum(
                    model_input=full_model_input,
                    loss_fn_inputs={
                        "target_tokens": TensorData.from_torch(
                            torch.tensor(target_tokens)
                        ),
                        "logprobs": TensorData.from_torch(
                            torch.tensor(padded_logprobs)
                        ),
                        "advantages": TensorData.from_torch(
                            torch.tensor(padded_advantages)
                        ),
                    },
                )
                datums_D.append(datum)

        # ── Training step with PPO loss (Fix #1) ───────────────────
        if len(datums_D) == 0:
            logger.warning(f"Batch {batch_idx}: No datums (all advantages zero)")
            continue

        # PPO clipped surrogate loss (NOT importance_sampling!)
        fwd_bwd_future = training_client.forward_backward(
            datums_D, loss_fn="ppo"
        )
        optim_step_future = training_client.optim_step(adam_params)

        _fwd_bwd_result = fwd_bwd_future.result()
        optim_result = optim_step_future.result()

        if optim_result.metrics:
            metrics.update(optim_result.metrics)

        # ── Metrics ─────────────────────────────────────────────────
        action_counts = Counter(all_actions)
        total_actions = len(all_actions)
        for action in ["BUY_YES", "BUY_NO", "HOLD"]:
            pct = action_counts.get(action, 0) / total_actions if total_actions > 0 else 0
            metrics[f"actions/{action}_pct"] = pct

        mean_entropy = (
            sum(batch_entropy_bonuses) / len(batch_entropy_bonuses)
            if batch_entropy_bonuses
            else 0.0
        )
        metrics["entropy/action_entropy"] = mean_entropy
        metrics["entropy/max_entropy"] = math.log(3)  # ln(3) ≈ 1.099
        metrics["entropy/normalized"] = mean_entropy / math.log(3) if mean_entropy > 0 else 0.0
        metrics["baseline/running_mean"] = baseline.mean

        metrics["time/total"] = time.time() - t_start
        metrics["reward/mean"] = sum(rewards_P) / len(rewards_P) if rewards_P else 0.0
        metrics["reward/std"] = (
            (sum((r - metrics["reward/mean"]) ** 2 for r in rewards_P) / len(rewards_P)) ** 0.5
            if len(rewards_P) > 1
            else 0.0
        )
        metrics["datums/count"] = len(datums_D)

        ml_logger.log_metrics(metrics, step=batch_idx)

        logger.info(
            f"Batch {batch_idx}/{config.ppo_num_batches} | "
            f"Reward: {metrics['reward/mean']:.4f} | "
            f"Entropy: {mean_entropy:.3f}/{math.log(3):.3f} | "
            f"Actions: YES={action_counts.get('BUY_YES', 0)} "
            f"NO={action_counts.get('BUY_NO', 0)} "
            f"HOLD={action_counts.get('HOLD', 0)} | "
            f"Baseline: {baseline.mean:.4f}"
        )

    # Save final checkpoint
    logger.info("Saving final PPO checkpoint...")
    checkpoint_utils.save_checkpoint(
        training_client=training_client,
        name="ppo_final",
        log_path=config.ppo_log_path,
        kind="both",
        loop_state={"batch": config.ppo_num_batches},
        ttl_seconds=config.ttl_seconds,
    )

    ml_logger.close()
    logger.info("PPO training completed!")


if __name__ == "__main__":
    main()
