"""
Prime verifiers environment for Polymarket trading with Chain-of-Thought reasoning.

v1.0.0 - CoT: Model outputs structured reasoning + decision.

Output format: <reasoning>analysis</reasoning><decision>BUY_YES|BUY_NO|HOLD</decision>

Reward = P&L reward + reasoning quality bonus
"""

import json
import random
import re
from pathlib import Path
from typing import Dict, List, Optional

from datasets import Dataset
import verifiers as vf

TRANSACTION_COST = 0.01

SYSTEM_MESSAGE = (
    "You are a prediction market trading agent. Analyze the market data, "
    "reason about whether the market is mispriced, and decide whether to "
    "BUY_YES, BUY_NO, or HOLD. Think step by step, then give your decision.\n\n"
    "Output format: <reasoning>your analysis</reasoning>"
    "<decision>BUY_YES|BUY_NO|HOLD</decision>"
)

VALID_ACTIONS = {"BUY_YES", "BUY_NO", "HOLD"}

REASONING_QUALITY_KEYWORDS = {
    "price": ["price", "priced", "pricing", "cents", "¢"],
    "volume": ["volume", "liquidity"],
    "spread": ["spread"],
    "volatility": ["volatility", "volatile", "vol"],
}


def _extract_decision(text: str) -> Optional[str]:
    """Extract decision from <decision>ACTION</decision> tags."""
    if not text or not text.strip():
        return None
    match = re.search(r"<decision>\s*(BUY_YES|BUY_NO|HOLD)\s*</decision>", text, re.IGNORECASE)
    if match:
        return match.group(1).upper()
    return None


def _extract_reasoning(text: str) -> str:
    """Extract reasoning from <reasoning>...</reasoning> tags."""
    if not text:
        return ""
    match = re.search(r"<reasoning>(.*?)</reasoning>", text, re.DOTALL | re.IGNORECASE)
    if match:
        return match.group(1).strip()
    return ""


def _compute_pnl(action: str, current_price: float, outcome: int) -> float:
    """Compute P&L for a trading action."""
    if action == "HOLD":
        return 0.0
    if action == "BUY_YES":
        cost = current_price + TRANSACTION_COST
        payout = 1.0 if outcome == 1 else 0.0
        return payout - cost
    if action == "BUY_NO":
        cost = (1.0 - current_price) + TRANSACTION_COST
        payout = 1.0 if outcome == 0 else 0.0
        return payout - cost
    return 0.0


def _compute_best_edge(current_price: float, outcome: int) -> float:
    """Compute the best available edge (absolute mispricing)."""
    if outcome == 1:
        return max(0.0, 1.0 - current_price - TRANSACTION_COST)
    else:
        return max(0.0, current_price - TRANSACTION_COST)


def _reasoning_quality_bonus(reasoning: str) -> float:
    """
    +0.1 if reasoning mentions price AND at least one of (volume, spread, volatility).
    -0.1 if reasoning is empty or < 20 chars.
    0.0 otherwise.
    """
    if not reasoning or len(reasoning) < 20:
        return -0.1

    text_lower = reasoning.lower()
    mentions_price = any(kw in text_lower for kw in REASONING_QUALITY_KEYWORDS["price"])
    mentions_other = any(
        any(kw in text_lower for kw in REASONING_QUALITY_KEYWORDS[cat])
        for cat in ("volume", "spread", "volatility")
    )

    if mentions_price and mentions_other:
        return 0.1
    return 0.0


def _make_reward_fn():
    """Create the reward function."""

    def _reward(
        answer: Dict[str, object] | str,
        completion: str | Dict[str, object],
        **_: object,
    ) -> float:
        # Parse answer
        if isinstance(answer, str):
            try:
                answer = json.loads(answer)
            except json.JSONDecodeError:
                pass

        if isinstance(answer, str) and isinstance(completion, dict):
            answer, completion = completion, answer

        if isinstance(answer, str):
            answer = json.loads(answer)

        if not isinstance(answer, dict):
            raise TypeError(f"Expected answer dict, got {type(answer)}")

        # Extract completion text
        if isinstance(completion, str):
            completion_text = completion
        elif isinstance(completion, list):
            last = completion[-1] if completion else {}
            completion_text = str(last.get("content", ""))
        elif isinstance(completion, dict):
            completion_text = str(completion.get("content", completion))
        else:
            completion_text = str(completion)

        outcome = int(answer["outcome"])
        current_price = float(answer["current_price"])

        # Extract decision
        decision = _extract_decision(completion_text)
        if decision is None:
            return -1.0  # Invalid format penalty

        # Compute P&L reward
        if decision == "HOLD":
            best_edge = _compute_best_edge(current_price, outcome)
            pnl_reward = 0.05 if best_edge < 0.10 else -0.05
        else:
            pnl_reward = _compute_pnl(decision, current_price, outcome)

        # Reasoning quality bonus
        reasoning = _extract_reasoning(completion_text)
        rq_bonus = _reasoning_quality_bonus(reasoning)

        return pnl_reward + rq_bonus

    return _reward


def _get_bundled_data_path() -> Path:
    return Path(__file__).parent / "data" / "precomputed_dataset.json"


def _load_precomputed_data() -> Dict[str, List[Dict]]:
    data_path = _get_bundled_data_path()
    if not data_path.exists():
        raise FileNotFoundError(f"Bundled data not found: {data_path}")
    with data_path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _build_prompt(
    question: str,
    current_price: float,
    time_remaining: float,
    position_state: str,
    volume_24h: int = 0,
    volatility_24h: float = 0.0,
    spread: float = 0.01,
) -> str:
    """Build market data prompt."""
    price_cents = int(current_price * 100)
    vol_pct = int(volatility_24h * 100)

    return f"""Market: {question}
Price: {price_cents}¢ (YES probability)
Position: {position_state}
Volatility: {vol_pct}%
Volume (24h): {volume_24h}
Spread: {spread:.2f}

Analyze this market and decide: BUY_YES, BUY_NO, or HOLD."""


def load_environment(
    max_examples: int = -1,
    seed: int = 42,
    split: str = "train",
    **_: object,
) -> vf.Environment:
    """
    Prime verifiers environment for Polymarket trading with CoT reasoning.

    Args:
        max_examples: Limit total examples (-1 for all)
        seed: Random seed
        split: "train", "val", or "all"
    """
    rng = random.Random(seed)

    print(f"[polymarket_cot v1.0.0] Chain-of-Thought reasoning + decision")

    data = _load_precomputed_data()

    if split == "train":
        raw_examples = data["train"]
    elif split == "val":
        raw_examples = data["val"]
    else:
        raw_examples = data["train"] + data["val"]

    print(f"[polymarket_cot] Using {split} split: {len(raw_examples)} examples")

    if seed != 42:
        rng.shuffle(raw_examples)

    if max_examples > 0:
        raw_examples = raw_examples[:max_examples]

    examples: List[Dict[str, object]] = []

    for ex in raw_examples:
        prompt = _build_prompt(
            question=ex["question"],
            current_price=ex["current_price"],
            time_remaining=ex["time_remaining"],
            position_state=ex["position_state"],
            volume_24h=ex.get("volume_24h", 0),
            volatility_24h=ex.get("volatility_24h", 0.0),
            spread=ex.get("spread", 0.01),
        )

        examples.append({
            "system_prompt": SYSTEM_MESSAGE,
            "question": prompt,
            "answer": json.dumps({
                "market_id": ex["market_id"],
                "outcome": ex["outcome"],
                "current_price": ex["current_price"],
            }),
            "info": {
                "market_id": ex["market_id"],
                "question": ex["question"],
                "current_price": ex["current_price"],
                "outcome": ex["outcome"],
            },
        })

    if not examples:
        raise ValueError("No examples were built.")

    print(f"[polymarket_cot] Built {len(examples)} examples")

    dataset = Dataset.from_list(examples)
    rubric = vf.Rubric(funcs=[_make_reward_fn()])
    return vf.SingleTurnEnv(dataset=dataset, rubric=rubric)
