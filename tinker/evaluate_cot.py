"""
Evaluate CoT SFT checkpoint — checks reasoning quality + action distribution + P&L.
"""

import json
import logging
import os
import re
import sys
from collections import Counter
from pathlib import Path

import tinker
from tinker import types
from tinker_cookbook import model_info, renderers
from tinker_cookbook.tokenizer_utils import get_tokenizer
from tqdm import tqdm

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

MODEL = "Qwen/Qwen3-4B-Instruct-2507"
DATASET = Path(__file__).parent.parent / "environments/polymarket_trader/polymarket_trader/data/precomputed_dataset.json"
LOG_DIR = Path(__file__).parent / "logs" / "sft_cot"

COT_SYSTEM_PROMPT = (
    "You are a prediction market trading agent. Analyze the market data, "
    "reason about whether the market is mispriced, and decide whether to "
    "BUY_YES, BUY_NO, or HOLD. Think step by step, then give your decision.\n\n"
    "Format: <reasoning>YOUR ANALYSIS</reasoning><decision>ACTION</decision>"
)


def format_prompt(market: dict) -> str:
    return (
        f"Market: {market['question']}\n"
        f"Current Price: {market['current_price']:.3f}\n"
        f"Time Remaining: {market['time_remaining']:.2%}\n"
        f"24h Volume: ${market['volume_24h']:,}\n"
        f"24h Volatility: {market['volatility_24h']:.3f}\n"
        f"Spread: {market['spread']:.3f}\n"
        f"Current Position: {market['position_state']}"
    )


def parse_cot_output(text: str) -> tuple[str, str]:
    """Returns (action, reasoning). Falls back to keyword match."""
    # Try structured format
    dec = re.search(r"<decision>(.*?)</decision>", text, re.DOTALL)
    reas = re.search(r"<reasoning>(.*?)</reasoning>", text, re.DOTALL)
    
    reasoning = reas.group(1).strip() if reas else ""
    
    if dec:
        act = dec.group(1).strip().upper()
        if act in ("BUY_YES", "BUY_NO", "HOLD"):
            return act, reasoning
    
    # Fallback
    upper = text.upper()
    if "BUY_YES" in upper:
        return "BUY_YES", reasoning
    elif "BUY_NO" in upper:
        return "BUY_NO", reasoning
    elif "HOLD" in upper:
        return "HOLD", reasoning
    return "UNKNOWN", reasoning


def compute_pnl(action: str, market: dict) -> float:
    outcome = market["outcome"]
    price = market["current_price"]
    tc = 0.01
    if action == "BUY_YES":
        return (1.0 if outcome == 1 else 0.0) - price - tc
    elif action == "BUY_NO":
        return (1.0 if outcome == 0 else 0.0) - (1.0 - price) - tc
    elif action == "HOLD":
        return 0.0
    return -1.0


def main():
    checkpoint_name = sys.argv[1] if len(sys.argv) > 1 else "sft_cot_final"
    checkpoint_dir = sys.argv[2] if len(sys.argv) > 2 else str(LOG_DIR)

    os.environ.setdefault("TINKER_API_KEY", os.getenv("TINKER_API_KEY", ""))

    # Load checkpoint URI
    ckpt_file = Path(checkpoint_dir) / "checkpoints.jsonl"
    sampler_uri = None
    with open(ckpt_file) as f:
        for line in f:
            c = json.loads(line)
            if c["name"] == checkpoint_name:
                sampler_uri = c.get("sampler_path") or c["state_path"]
    if not sampler_uri:
        raise ValueError(f"Checkpoint '{checkpoint_name}' not found in {ckpt_file}")

    logger.info(f"Loading: {sampler_uri}")
    tokenizer = get_tokenizer(MODEL)
    renderer_name = model_info.get_recommended_renderer_name(MODEL)
    renderer = renderers.get_renderer(renderer_name, tokenizer)

    service_client = tinker.ServiceClient()
    sampling_client = service_client.create_sampling_client(sampler_uri)

    # Load val markets
    data = json.load(open(DATASET))
    val_markets = data["val"]
    logger.info(f"Val markets: {len(val_markets)}")

    temperature = float(sys.argv[3]) if len(sys.argv) > 3 else 0.1
    sampling_params = types.SamplingParams(
        max_tokens=512,  # CoT needs more tokens
        stop=renderer.get_stop_sequences(),
        temperature=temperature,
    )
    logger.info(f"Temperature: {temperature}")

    results = []
    for market in tqdm(val_markets, desc="Evaluating"):
        convo = [
            {"role": "system", "content": COT_SYSTEM_PROMPT},
            {"role": "user", "content": format_prompt(market)},
        ]
        model_input = renderer.build_generation_prompt(convo)
        future = sampling_client.sample(
            prompt=model_input, num_samples=1, sampling_params=sampling_params,
        )
        seq = future.result().sequences[0]
        parsed_msg, _ = renderer.parse_response(seq.tokens)
        content = renderers.get_text_content(parsed_msg)

        action, reasoning = parse_cot_output(content)
        pnl = compute_pnl(action, market)
        results.append({
            "question": market["question"],
            "action": action,
            "reasoning": reasoning,
            "pnl": pnl,
            "raw_output": content[:500],
        })

    # Stats
    actions = Counter(r["action"] for r in results)
    pnls = [r["pnl"] for r in results]
    wins = sum(1 for r in results if r["pnl"] > 0)
    reasoning_lens = [len(r["reasoning"].split()) for r in results if r["reasoning"]]
    unknowns = sum(1 for r in results if r["action"] == "UNKNOWN")

    logger.info("\n" + "=" * 60)
    logger.info(f"EVAL: {checkpoint_name}")
    logger.info("=" * 60)
    logger.info(f"Mean P&L: ${sum(pnls)/len(pnls):.4f}")
    logger.info(f"Win Rate: {wins/len(results)*100:.1f}%")
    logger.info(f"Actions: {dict(actions)}")
    logger.info(f"HOLD %: {actions.get('HOLD', 0)/len(results)*100:.1f}%")
    logger.info(f"Unknown/invalid: {unknowns}")
    if reasoning_lens:
        logger.info(f"Reasoning words: avg={sum(reasoning_lens)/len(reasoning_lens):.0f}, "
                     f"min={min(reasoning_lens)}, max={max(reasoning_lens)}")

    # Print 3 sample outputs
    logger.info("\n--- Sample Outputs ---")
    for r in results[:3]:
        logger.info(f"\nQ: {r['question']}")
        logger.info(f"Action: {r['action']} | P&L: ${r['pnl']:.3f}")
        logger.info(f"Reasoning: {r['reasoning'][:200]}...")

    # Baselines
    for strat, act_fn in [("always_buy_yes", lambda m: "BUY_YES"),
                           ("always_buy_no", lambda m: "BUY_NO")]:
        bp = [compute_pnl(act_fn(m), m) for m in val_markets]
        bw = sum(1 for p in bp if p > 0)
        logger.info(f"\n{strat}: mean=${sum(bp)/len(bp):.4f}, WR={bw/len(bp)*100:.1f}%")

    # Save
    temp_suffix = f"_t{temperature}" if temperature != 0.1 else ""
    out_path = Path(checkpoint_dir) / f"eval_cot_{checkpoint_name}{temp_suffix}.json"
    json.dump({
        "checkpoint": checkpoint_name,
        "mean_pnl": sum(pnls) / len(pnls),
        "win_rate": wins / len(results),
        "actions": dict(actions),
        "unknowns": unknowns,
        "avg_reasoning_words": sum(reasoning_lens) / len(reasoning_lens) if reasoning_lens else 0,
        "samples": results[:5],
    }, open(out_path, "w"), indent=2)
    logger.info(f"\nSaved to {out_path}")


if __name__ == "__main__":
    main()
