"""
Evaluation script for Polymarket Trader.

Evaluates trained model on validation set and compares against baselines.
"""

import json
import logging
import os
from collections import Counter
from pathlib import Path

import tinker
from tinker import types
from tinker_cookbook import model_info, renderers
from tinker_cookbook.tokenizer_utils import get_tokenizer
from tqdm import tqdm

from config import get_config

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def load_dataset(dataset_path: Path) -> dict:
    """Load the precomputed dataset."""
    with open(dataset_path) as f:
        return json.load(f)


def format_market_prompt(market: dict) -> str:
    """Format market information as a user prompt."""
    question = market["question"]
    price = market["current_price"]
    time_remaining = market["time_remaining"]
    volume = market["volume_24h"]
    volatility = market["volatility_24h"]
    spread = market["spread"]
    position = market["position_state"]
    
    prompt = f"""Market: {question}
Current Price: {price:.3f}
Time Remaining: {time_remaining:.2%}
24h Volume: ${volume:,}
24h Volatility: {volatility:.3f}
Spread: {spread:.3f}
Current Position: {position}

What action should I take?"""
    
    return prompt


def parse_action(text: str) -> str:
    """Parse action from model output."""
    text = text.strip().upper()
    
    # Look for exact matches
    if "BUY_YES" in text or "BUY YES" in text:
        return "BUY_YES"
    elif "BUY_NO" in text or "BUY NO" in text:
        return "BUY_NO"
    elif "HOLD" in text:
        return "HOLD"
    else:
        # Default to HOLD if unclear
        return "HOLD"


def compute_pnl(action: str, market: dict, config) -> float:
    """Compute P&L for a trading action."""
    outcome = market["outcome"]
    price = market["current_price"]
    tc = config.transaction_cost
    
    if action == "BUY_YES":
        payout = 1.0 if outcome == 1 else 0.0
        pnl = payout - price - tc
    elif action == "BUY_NO":
        payout = 1.0 if outcome == 0 else 0.0
        pnl = payout - (1.0 - price) - tc
    elif action == "HOLD":
        pnl = 0.0
    else:
        pnl = -1.0  # Penalty for invalid
    
    return pnl


def compute_win(action: str, market: dict) -> bool:
    """Check if the action resulted in profit."""
    outcome = market["outcome"]
    price = market["current_price"]
    tc = 0.01
    
    if action == "BUY_YES":
        payout = 1.0 if outcome == 1 else 0.0
        return (payout - price - tc) > 0
    elif action == "BUY_NO":
        payout = 1.0 if outcome == 0 else 0.0
        return (payout - (1.0 - price) - tc) > 0
    elif action == "HOLD":
        return False  # HOLD doesn't win or lose
    else:
        return False


def evaluate_baseline(strategy: str, markets: list[dict], config) -> dict:
    """Evaluate a baseline strategy."""
    pnls = []
    wins = 0
    actions = []
    
    for market in markets:
        if strategy == "always_buy_yes":
            action = "BUY_YES"
        elif strategy == "always_buy_no":
            action = "BUY_NO"
        elif strategy == "always_hold":
            action = "HOLD"
        elif strategy == "random":
            import random
            action = random.choice(["BUY_YES", "BUY_NO", "HOLD"])
        else:
            raise ValueError(f"Unknown strategy: {strategy}")
        
        pnl = compute_pnl(action, market, config)
        pnls.append(pnl)
        if compute_win(action, market):
            wins += 1
        actions.append(action)
    
    action_dist = Counter(actions)
    
    return {
        "mean_pnl": sum(pnls) / len(pnls),
        "total_pnl": sum(pnls),
        "win_rate": wins / len(markets),
        "action_distribution": dict(action_dist),
    }


def evaluate_model(
    sampling_client,
    renderer,
    markets: list[dict],
    config,
    temperature: float = 0.1,
) -> dict:
    """Evaluate the trained model."""
    sampling_params = types.SamplingParams(
        max_tokens=config.ppo_max_tokens,
        stop=renderer.get_stop_sequences(),
        temperature=temperature,
    )
    
    pnls = []
    wins = 0
    actions = []
    
    for market in tqdm(markets, desc="Evaluating"):
        # Build prompt
        user_prompt = format_market_prompt(market)
        convo = [
            {"role": "system", "content": config.system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        model_input = renderer.build_generation_prompt(convo)
        
        # Sample action
        future = sampling_client.sample(
            prompt=model_input,
            num_samples=1,
            sampling_params=sampling_params,
        )
        
        sample_result = future.result()
        sequence = sample_result.sequences[0]
        
        # Parse action
        parsed_message, _ = renderer.parse_response(sequence.tokens)
        content = renderers.get_text_content(parsed_message)
        action = parse_action(content)
        
        # Compute metrics
        pnl = compute_pnl(action, market, config)
        pnls.append(pnl)
        if compute_win(action, market):
            wins += 1
        actions.append(action)
    
    action_dist = Counter(actions)
    
    return {
        "mean_pnl": sum(pnls) / len(pnls),
        "total_pnl": sum(pnls),
        "win_rate": wins / len(markets),
        "action_distribution": dict(action_dist),
    }


def main(checkpoint_name: str = "ppo_final", checkpoint_dir: str = None):
    """
    Run evaluation.
    
    Args:
        checkpoint_name: Name of checkpoint to evaluate (default: ppo_final)
        checkpoint_dir: Override checkpoint directory (default: uses config.ppo_log_path)
    """
    config = get_config()
    
    # Set API key
    if config.tinker_api_key:
        os.environ["TINKER_API_KEY"] = config.tinker_api_key
    
    # Load validation data
    dataset_path = Path(config.dataset_path)
    logger.info(f"Loading dataset from {dataset_path}")
    data = load_dataset(dataset_path)
    val_markets = data["val"]
    logger.info(f"Loaded {len(val_markets)} validation markets")
    
    # Get tokenizer and renderer
    tokenizer = get_tokenizer(config.model_name)
    renderer_name = model_info.get_recommended_renderer_name(config.model_name)
    renderer = renderers.get_renderer(renderer_name, tokenizer)
    logger.info(f"Using renderer: {renderer_name}")
    
    # Load checkpoint from checkpoints.jsonl (tinker:// URIs)
    if checkpoint_dir is None:
        checkpoint_dir = config.ppo_log_path
    
    from tinker_cookbook import checkpoint_utils
    
    # Find the checkpoint by name
    checkpoints_file = Path(checkpoint_dir) / "checkpoints.jsonl"
    checkpoint_uri = None
    sampler_uri = None
    
    if checkpoints_file.exists():
        import json as _json
        with open(checkpoints_file) as f:
            for line in f:
                ckpt = _json.loads(line)
                if ckpt.get("name") == checkpoint_name:
                    checkpoint_uri = ckpt.get("state_path")
                    sampler_uri = ckpt.get("sampler_path")
    
    if not checkpoint_uri:
        raise ValueError(
            f"Checkpoint '{checkpoint_name}' not found in {checkpoints_file}. "
            f"Run training first."
        )
    
    # Use sampler_path if available, otherwise state_path
    load_uri = sampler_uri or checkpoint_uri
    logger.info(f"Loading checkpoint: {load_uri}")
    
    # Create sampling client from tinker:// URI
    service_client = tinker.ServiceClient(base_url=config.base_url)
    sampling_client = service_client.create_sampling_client(load_uri)
    
    # Evaluate model
    logger.info("\n=== Evaluating Trained Model ===")
    model_results = evaluate_model(
        sampling_client,
        renderer,
        val_markets,
        config,
        temperature=config.eval_temperature,
    )
    
    # Evaluate baselines
    logger.info("\n=== Evaluating Baselines ===")
    baselines = {
        "always_buy_yes": evaluate_baseline("always_buy_yes", val_markets, config),
        "always_buy_no": evaluate_baseline("always_buy_no", val_markets, config),
        "always_hold": evaluate_baseline("always_hold", val_markets, config),
        "random": evaluate_baseline("random", val_markets, config),
    }
    
    # Print results
    logger.info("\n" + "="*60)
    logger.info("EVALUATION RESULTS")
    logger.info("="*60)
    
    logger.info(f"\nTrained Model ({checkpoint_name}):")
    logger.info(f"  Mean P&L: ${model_results['mean_pnl']:.4f}")
    logger.info(f"  Total P&L: ${model_results['total_pnl']:.2f}")
    logger.info(f"  Win Rate: {model_results['win_rate']*100:.2f}%")
    logger.info(f"  Action Distribution:")
    for action, count in model_results['action_distribution'].items():
        pct = count / len(val_markets) * 100
        logger.info(f"    {action}: {count} ({pct:.1f}%)")
    
    logger.info("\nBaselines:")
    for name, results in baselines.items():
        logger.info(f"\n  {name}:")
        logger.info(f"    Mean P&L: ${results['mean_pnl']:.4f}")
        logger.info(f"    Total P&L: ${results['total_pnl']:.2f}")
        logger.info(f"    Win Rate: {results['win_rate']*100:.2f}%")
    
    logger.info("\n" + "="*60)
    
    # Save results
    results_path = Path(checkpoint_dir) / f"eval_results_{checkpoint_name}.json"
    all_results = {
        "checkpoint": checkpoint_name,
        "model": model_results,
        "baselines": baselines,
    }
    
    with open(results_path, "w") as f:
        json.dump(all_results, f, indent=2)
    
    logger.info(f"\nResults saved to {results_path}")


if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1:
        checkpoint_name = sys.argv[1]
    else:
        checkpoint_name = "ppo_final"
    
    if len(sys.argv) > 2:
        checkpoint_dir = sys.argv[2]
    else:
        checkpoint_dir = None
    
    main(checkpoint_name, checkpoint_dir)
