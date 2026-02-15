"""
PPO Training on CoT SFT checkpoint.

Uses forward_backward_custom for PPO clipped surrogate + entropy in loss.
Key differences from train_ppo_v2.py:
  - Loads from CoT SFT checkpoint (not vanilla SFT)
  - 384 max_tokens (CoT reasoning needs space)
  - CoT system prompt with <reasoning>/<decision> format
  - Parses <decision>ACTION</decision> from CoT output
  - Shaped HOLD rewards (from v3)
"""

import json
import logging
import math
import os
import random
import re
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

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)
logging.getLogger("httpx").setLevel(logging.WARN)

# ── Config ──────────────────────────────────────────────────────────
MODEL = "Qwen/Qwen3-4B-Instruct-2507"
DATASET = Path(__file__).parent.parent / "environments/polymarket_trader/polymarket_trader/data/precomputed_dataset.json"
SFT_COT_LOG = Path(__file__).parent / "logs" / "sft_cot"
PPO_LOG = Path(__file__).parent / "logs" / "ppo_cot"

BATCH_SIZE = 32
GROUP_SIZE = 4        # Fewer samples per prompt (longer sequences = more compute)
LEARNING_RATE = 1e-5
MAX_TOKENS = 384      # CoT needs space for reasoning
ENTROPY_COEF = 0.05
CLIP_EPS = 0.2
NUM_BATCHES = 60
SAVE_EVERY = 10
TTL_SECONDS = 604800
TRANSACTION_COST = 0.01
EDGE_THRESHOLD = 0.10

COT_SYSTEM_PROMPT = (
    "You are a prediction market trading agent. Analyze the market data, "
    "reason about whether the market is mispriced, and decide whether to "
    "BUY_YES, BUY_NO, or HOLD. Think step by step, then give your decision.\n\n"
    "Format: <reasoning>YOUR ANALYSIS</reasoning><decision>ACTION</decision>"
)


# ── Helpers ─────────────────────────────────────────────────────────

def format_market_prompt(market: dict) -> str:
    return (
        f"Market: {market['question']}\n"
        f"Current Price: {market['current_price']:.3f}\n"
        f"Time Remaining: {market['time_remaining']:.2%}\n"
        f"24h Volume: ${market['volume_24h']:,}\n"
        f"24h Volatility: {market['volatility_24h']:.3f}\n"
        f"Spread: {market['spread']:.3f}\n"
        f"Current Position: {market['position_state']}"
    )


def parse_cot_action(text: str) -> str:
    """Parse action from CoT output. Looks for <decision> tag first."""
    dec = re.search(r"<decision>(.*?)</decision>", text, re.DOTALL)
    if dec:
        act = dec.group(1).strip().upper()
        if act in ("BUY_YES", "BUY_NO", "HOLD"):
            return act
    # Fallback
    upper = text.upper()
    if "BUY_YES" in upper:
        return "BUY_YES"
    elif "BUY_NO" in upper:
        return "BUY_NO"
    elif "HOLD" in upper:
        return "HOLD"
    return "HOLD"


def compute_pnl_reward(action: str, market: dict) -> float:
    """P&L reward with shaped HOLD (from v3)."""
    outcome = market["outcome"]
    price = market["current_price"]

    if action == "BUY_YES":
        payout = 1.0 if outcome == 1 else 0.0
        return payout - price - TRANSACTION_COST
    elif action == "BUY_NO":
        payout = 1.0 if outcome == 0 else 0.0
        return payout - (1.0 - price) - TRANSACTION_COST
    elif action == "HOLD":
        # Shaped HOLD: reward correct abstention, penalize missed trades
        pnl_yes = ((1.0 if outcome == 1 else 0.0) - price - TRANSACTION_COST)
        pnl_no = ((1.0 if outcome == 0 else 0.0) - (1.0 - price) - TRANSACTION_COST)
        best_edge = max(
            pnl_yes / max(price, 0.01),
            pnl_no / max(1.0 - price, 0.01),
        )
        if best_edge < EDGE_THRESHOLD:
            return 0.05   # Good hold — no clear edge
        else:
            return -0.05  # Bad hold — missed a profitable trade
    return -1.0


def compute_action_entropy(counts: dict, total: int) -> float:
    if total == 0:
        return 0.0
    h = 0.0
    for c in counts.values():
        if c > 0:
            p = c / total
            h -= p * math.log(p)
    return h


class RunningMeanBaseline:
    def __init__(self, decay=0.99):
        self.decay = decay
        self.mean = 0.0
        self.init = False

    def update(self, r):
        if not self.init:
            self.mean = r
            self.init = True
        else:
            self.mean = self.decay * self.mean + (1 - self.decay) * r

    def advantage(self, r):
        return r - self.mean


# ── Custom PPO + Entropy loss ──────────────────────────────────────

def make_ppo_entropy_loss(ppo_metadata, entropy_coef, clip_eps=0.2):
    def loss_fn(data, logprobs_list):
        total_ppo = torch.tensor(0.0)
        total_ent = torch.tensor(0.0)
        total_tok = 0
        total_clip = 0
        total_gen = 0

        for i, (datum, logprobs) in enumerate(zip(data, logprobs_list)):
            meta = ppo_metadata[i]
            old_lp = torch.tensor(meta["old_logprobs"])
            advs = torch.tensor(meta["advantages"])
            weights = torch.tensor(datum.loss_fn_inputs["weights"].data)

            mask = weights > 0
            if mask.sum() == 0:
                continue

            g_lp = logprobs[mask]
            g_old = old_lp[mask]
            g_adv = advs[mask]

            log_ratio = g_lp - g_old
            ratio = torch.exp(log_ratio)
            clipped = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps)

            surr1 = ratio * g_adv
            surr2 = clipped * g_adv
            ppo_loss = -torch.min(surr1, surr2).mean()

            token_ent = -g_lp.mean()

            n = mask.sum().item()
            total_ppo = total_ppo + ppo_loss * n
            total_ent = total_ent + token_ent * n
            total_tok += n
            total_gen += n
            total_clip += ((ratio - clipped).abs() > 1e-6).sum().item()

        if total_tok == 0:
            return torch.tensor(0.0, requires_grad=True), {
                "loss/ppo": 0.0, "entropy/per_token": 0.0
            }

        avg_ppo = total_ppo / total_tok
        avg_ent = total_ent / total_tok
        loss = avg_ppo - entropy_coef * avg_ent

        return loss, {
            "loss/ppo": avg_ppo.item(),
            "loss/entropy_bonus": (entropy_coef * avg_ent).item(),
            "loss/total": loss.item(),
            "entropy/per_token": avg_ent.item(),
            "ppo/clip_fraction": total_clip / total_gen if total_gen > 0 else 0.0,
            "ppo/total_gen_tokens": total_gen,
        }

    return loss_fn


# ── Main ───────────────────────────────────────────────────────────

def main():
    api_key = os.getenv("TINKER_API_KEY", "")
    if api_key:
        os.environ["TINKER_API_KEY"] = api_key

    PPO_LOG.mkdir(parents=True, exist_ok=True)

    ml_logger = ml_log.setup_logging(
        log_dir=str(PPO_LOG), wandb_project=None, wandb_name=None,
        config={"model": MODEL, "batch_size": BATCH_SIZE, "group_size": GROUP_SIZE,
                "lr": LEARNING_RATE, "max_tokens": MAX_TOKENS,
                "entropy_coef": ENTROPY_COEF, "num_batches": NUM_BATCHES},
        do_configure_logging_module=True,
    )

    tokenizer = get_tokenizer(MODEL)
    renderer_name = model_info.get_recommended_renderer_name(MODEL)
    renderer = renderers.get_renderer(renderer_name, tokenizer)
    logger.info(f"Renderer: {renderer_name} | Model: {MODEL}")

    with open(DATASET) as f:
        data = json.load(f)
    train_markets = data["train"]
    logger.info(f"Train markets: {len(train_markets)}")

    service_client = tinker.ServiceClient()

    # Load from SFT CoT checkpoint
    sft_ckpt = checkpoint_utils.get_last_checkpoint(str(SFT_COT_LOG))
    if not sft_ckpt or "state_path" not in sft_ckpt:
        raise ValueError(f"SFT CoT checkpoint not found in {SFT_COT_LOG}")
    sft_state = sft_ckpt["state_path"]
    logger.info(f"SFT CoT checkpoint: {sft_state}")

    # Resume or fresh
    resume = checkpoint_utils.get_last_checkpoint(str(PPO_LOG))
    if resume:
        training_client = service_client.create_training_client_from_state_with_optimizer(
            resume["state_path"]
        )
        start_batch = resume.get("loop_state", {}).get("batch", resume.get("batch", 0))
        logger.info(f"Resuming from batch {start_batch}")
    else:
        training_client = service_client.create_training_client_from_state(sft_state)
        start_batch = 0
        logger.info("Starting PPO from SFT CoT checkpoint")

    sampling_params = types.SamplingParams(
        max_tokens=MAX_TOKENS,
        stop=renderer.get_stop_sequences(),
        temperature=1.0,
    )
    adam = types.AdamParams(learning_rate=LEARNING_RATE, beta1=0.9, beta2=0.95, eps=1e-8)
    baseline = RunningMeanBaseline(decay=0.99)

    logger.info(f"PPO CoT: {NUM_BATCHES} batches, batch={BATCH_SIZE}, group={GROUP_SIZE}")
    logger.info(f"max_tokens={MAX_TOKENS}, entropy_coef={ENTROPY_COEF}")
    logger.info(f"Shaped HOLD rewards (±0.05, edge threshold {EDGE_THRESHOLD})")

    for batch_idx in range(start_batch, NUM_BATCHES):
        t0 = time.time()
        metrics = {
            "progress/batch": batch_idx,
            "progress/done_frac": (batch_idx + 1) / NUM_BATCHES,
        }

        if SAVE_EVERY > 0 and batch_idx % SAVE_EVERY == 0 and batch_idx > 0:
            checkpoint_utils.save_checkpoint(
                training_client=training_client,
                name=f"ppo_cot_batch{batch_idx:04d}",
                log_path=str(PPO_LOG),
                kind="both",
                loop_state={"batch": batch_idx},
                ttl_seconds=TTL_SECONDS,
            )
            logger.info(f"Saved ppo_cot_batch{batch_idx:04d}")

        random.seed(batch_idx)
        batch_markets = random.sample(
            train_markets, k=min(BATCH_SIZE, len(train_markets))
        )

        sampling_client = training_client.save_weights_and_get_sampling_client()

        datums = []
        ppo_metadata = []
        rewards_all = []
        all_actions = []

        for market in tqdm(batch_markets, desc=f"Batch {batch_idx}"):
            convo = [
                {"role": "system", "content": COT_SYSTEM_PROMPT},
                {"role": "user", "content": format_market_prompt(market)},
            ]
            model_input = renderer.build_generation_prompt(convo)

            future = sampling_client.sample(
                prompt=model_input, num_samples=GROUP_SIZE,
                sampling_params=sampling_params,
            )
            result = future.result()

            rewards_G = []
            tokens_G = []
            logprobs_G = []
            actions_G = []

            for seq in result.sequences:
                tokens_G.append(seq.tokens)
                logprobs_G.append(seq.logprobs)

                parsed_msg, _ = renderer.parse_response(seq.tokens)
                content = renderers.get_text_content(parsed_msg)
                action = parse_cot_action(content)
                actions_G.append(action)
                rewards_G.append(compute_pnl_reward(action, market))

            all_actions.extend(actions_G)
            mean_r = sum(rewards_G) / len(rewards_G)
            baseline.update(mean_r)
            advs = [baseline.advantage(r) for r in rewards_G]
            rewards_all.append(mean_r)

            if all(abs(a - advs[0]) < 1e-8 for a in advs):
                continue

            for tok, lp, adv in zip(tokens_G, logprobs_G, advs):
                ob_len = model_input.length - 1
                full_input = model_input.append(
                    types.EncodedTextChunk(tokens=tok[:-1])
                )
                target_tokens = [0] * ob_len + tok
                weights = [0.0] * ob_len + [1.0] * (full_input.length - ob_len)
                padded_old_lp = [0.0] * ob_len + lp
                padded_advs = [0.0] * ob_len + [adv] * (full_input.length - ob_len)

                seq_len = full_input.length
                datums.append(types.Datum(
                    model_input=full_input,
                    loss_fn_inputs={
                        "target_tokens": TensorData(data=target_tokens, dtype="int64", shape=[seq_len]),
                        "weights": TensorData(data=weights, dtype="float32", shape=[seq_len]),
                    },
                ))
                ppo_metadata.append({
                    "old_logprobs": padded_old_lp,
                    "advantages": padded_advs,
                })

        if not datums:
            logger.warning(f"Batch {batch_idx}: no datums, skipping")
            continue

        loss_fn = make_ppo_entropy_loss(ppo_metadata, ENTROPY_COEF, CLIP_EPS)
        fwd_future = training_client.forward_backward_custom(datums, loss_fn)
        opt_future = training_client.optim_step(adam)

        fwd_result = fwd_future.result()
        opt_result = opt_future.result()

        if fwd_result.metrics:
            metrics.update(fwd_result.metrics)
        if opt_result.metrics:
            metrics.update(opt_result.metrics)

        counts = Counter(all_actions)
        total = len(all_actions)
        for a in ["BUY_YES", "BUY_NO", "HOLD"]:
            metrics[f"actions/{a}_pct"] = counts.get(a, 0) / total if total > 0 else 0

        act_ent = compute_action_entropy(counts, total)
        metrics["entropy/action_entropy"] = act_ent
        metrics["entropy/max_entropy"] = math.log(3)
        metrics["entropy/normalized"] = act_ent / math.log(3) if act_ent > 0 else 0
        metrics["baseline/running_mean"] = baseline.mean
        metrics["time/total"] = time.time() - t0
        metrics["reward/mean"] = sum(rewards_all) / len(rewards_all) if rewards_all else 0
        metrics["reward/std"] = (
            (sum((r - metrics["reward/mean"]) ** 2 for r in rewards_all) / len(rewards_all)) ** 0.5
            if len(rewards_all) > 1 else 0
        )
        metrics["datums/count"] = len(datums)

        ml_logger.log_metrics(metrics, step=batch_idx)

        logger.info(
            f"B{batch_idx}/{NUM_BATCHES} | "
            f"R={metrics['reward/mean']:.4f} | "
            f"H={act_ent:.3f}/{math.log(3):.3f} | "
            f"YES={counts.get('BUY_YES',0)} NO={counts.get('BUY_NO',0)} "
            f"HOLD={counts.get('HOLD',0)} | "
            f"PPO={metrics.get('loss/ppo',0):.4f} | "
            f"t={metrics['time/total']:.0f}s"
        )

    # Final checkpoint
    checkpoint_utils.save_checkpoint(
        training_client=training_client,
        name="ppo_cot_final",
        log_path=str(PPO_LOG),
        kind="both",
        loop_state={"batch": NUM_BATCHES},
        ttl_seconds=TTL_SECONDS,
    )

    ml_logger.close()
    logger.info("PPO CoT training complete!")


if __name__ == "__main__":
    main()
