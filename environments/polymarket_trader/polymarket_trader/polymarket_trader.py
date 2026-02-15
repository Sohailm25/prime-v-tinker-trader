"""
Prime verifiers environment for Polymarket prediction market trading.

v0.5.0 - PSEUDO-SFT: Hindsight-optimal labeling with prediction task framing

Major Changes:
- Hindsight-optimal action labeling (outcome is known)
- Reframed as prediction task: "Is this market overpriced/underpriced/fairly priced?"
- Single-letter outputs: U (underpriced), O (overpriced), F (fairly priced)
- Crystal-clear reward signal: +1.0 for correct, -1.0 for opposite, -0.3 for suboptimal
- Curriculum learning: hint_ratio param adds hints to N% of examples
- Removed token bias by using neutral prediction framing

This "pseudo-SFT" approach provides strong supervision within Prime's RL framework.
"""

import json
import random
import re
from pathlib import Path
from typing import Dict, List, Optional

from datasets import Dataset
import verifiers as vf

# Transaction cost matching v1
TRANSACTION_COST = 0.01  # 1% per trade

# Strong signal thresholds for hindsight labeling
STRONG_BUY_THRESHOLD = 0.2  # Price < 0.2 with correct outcome = always buy
STRONG_SELL_THRESHOLD = 0.8  # Price > 0.8 with correct outcome = always sell

# Action mapping: Prediction → Trading action
# U = Underpriced (buy YES), O = Overpriced (buy NO), F = Fairly priced (hold)
PREDICTION_TO_ACTION = {"U": "BUY_YES", "O": "BUY_NO", "F": "HOLD"}
VALID_PREDICTIONS = set(PREDICTION_TO_ACTION.keys())

# System message with prediction framing
SYSTEM_MESSAGE = """/no_think
You are a market analyst. Analyze if this prediction market is overpriced, underpriced, or fairly priced.

Output ONLY one letter. No explanation. No thinking.

U = Underpriced (buy YES outcome)
O = Overpriced (buy NO outcome)  
F = Fairly priced (do nothing)

WRONG: "I think U because..."
RIGHT: U"""


def _compute_hindsight_optimal_action(
    outcome: int,
    current_price: float,
) -> str:
    """
    Compute the hindsight-optimal action given known outcome.
    
    Logic (aggressive thresholds to combat dataset imbalance):
    - If outcome=1 (YES wins):
      - Price < 0.7: BUY_YES (U) - profit margin > 30% after fees
      - Price >= 0.7: HOLD (F) - slim profit margin
    - If outcome=0 (NO wins):
      - Price > 0.3: BUY_NO (O) - profit margin > 30% after fees  
      - Price <= 0.3: HOLD (F) - slim profit margin (NO costs > 70¢)
    
    Note: These thresholds are aggressive to create balanced training data.
    In practice, many markets are efficient (HOLD is often correct), but
    for learning we want sufficient trading examples.
    
    Returns prediction token (U/O/F), not action name.
    """
    if outcome == 1:
        # YES wins
        if current_price < 0.7:
            return "U"  # Underpriced - YES wins with good profit margin
        else:
            return "F"  # YES wins but slim margin
    else:
        # NO wins (outcome == 0)
        if current_price > 0.3:
            return "O"  # Overpriced - NO wins with good profit margin
        else:
            return "F"  # NO wins but slim margin


def _extract_prediction(text: str) -> Optional[str]:
    """Extract prediction token (U/O/F) from LLM output."""
    if not text or not text.strip():
        return None

    text = text.strip()
    upper = text.upper().strip()
    
    # Check if entire response is a single token
    if upper in VALID_PREDICTIONS:
        return upper
    
    # Try to find token in first line
    first_line = text.split('\n')[0].upper()
    match = re.search(r'\b([UOF])\b', first_line)
    if match:
        return match.group(1)
    
    # Last resort: find anywhere
    match = re.search(r'\b([UOF])\b', upper)
    if match:
        return match.group(1)
    
    return None


def _compute_pnl(
    action: str,
    current_price: float,
    outcome: int,
    transaction_cost: float = TRANSACTION_COST,
) -> float:
    """Compute P&L for a trading action."""
    act = action.upper()
    
    if act == "HOLD":
        return 0.0

    if act == "BUY_YES":
        cost = current_price + transaction_cost
        payout = 1.0 if outcome == 1 else 0.0
        return payout - cost
    
    if act == "BUY_NO":
        cost = (1.0 - current_price) + transaction_cost
        payout = 1.0 if outcome == 0 else 0.0
        return payout - cost
    
    return 0.0


def _hindsight_reward(
    prediction: str,
    optimal_prediction: str,
    outcome: int,
    current_price: float,
) -> float:
    """
    Crystal-clear reward signal based on hindsight-optimal action.
    
    Asymmetric rewards to prevent F-collapse:
    - Trading actions (U/O):
      - +1.0: Correct trade direction
      - -1.0: Opposite direction (catastrophic)
      - -0.3: Traded when should have held (unnecessary risk)
    - Hold action (F):
      - +0.5: Correctly held (reduced reward to prevent F-dominance)
      - -0.5: Held when should have traded (missed opportunity, steeper penalty)
    
    Without asymmetry, always-F gets +0.56 expected reward (dominant strategy).
    With asymmetry, always-F gets +0.16 (not dominant, optimal mix gets +0.67).
    """
    pred_action = PREDICTION_TO_ACTION[prediction]
    optimal_action = PREDICTION_TO_ACTION[optimal_prediction]
    
    if prediction == optimal_prediction:
        # Correct — but F gets less reward to prevent F-dominance
        return 0.5 if prediction == "F" else 1.0
    
    # Opposite direction (worst case): bought YES when should've bought NO or vice versa
    if (pred_action == "BUY_YES" and optimal_action == "BUY_NO") or \
       (pred_action == "BUY_NO" and optimal_action == "BUY_YES"):
        return -1.0
    
    # Held when should have traded — steeper penalty (missed opportunity)
    if prediction == "F" and optimal_prediction in ("U", "O"):
        return -0.5
    
    # Traded when should have held — unnecessary risk
    return -0.3


def _make_reward_fn():
    """Create the reward function."""
    
    def _reward(
        answer: Dict[str, object] | str,
        completion: str | Dict[str, object],
        **_: object,
    ) -> float:
        # Parse JSON string answer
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
        
        # Extract prediction
        prediction = _extract_prediction(completion_text)
        
        if prediction is None:
            return -1.0  # Maximum penalty for invalid output
        
        # Get optimal prediction from answer
        optimal_prediction = answer["optimal_prediction"]
        outcome = int(answer["outcome"])
        current_price = float(answer["current_price"])
        
        # Compute hindsight-based reward
        return _hindsight_reward(
            prediction=prediction,
            optimal_prediction=optimal_prediction,
            outcome=outcome,
            current_price=current_price,
        )
    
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
    hint: Optional[str] = None,
) -> str:
    """Build prompt with prediction task framing."""
    price_cents = int(current_price * 100)
    vol_pct = int(volatility_24h * 100)
    
    prompt = f"""Market: {question}
Price: {price_cents}¢ (YES probability)
Position: {position_state}
Volatility: {vol_pct}%"""
    
    # Add hint for curriculum learning if provided
    if hint:
        prompt += f"\n\nHint: {hint}"
    
    prompt += "\n\nIs this market underpriced (U), overpriced (O), or fairly priced (F)?"
    
    return prompt


def _get_hint_text(optimal_prediction: str) -> str:
    """Generate hint text for curriculum learning."""
    if optimal_prediction == "U":
        return "Similar markets at this price level tend to be underpriced."
    elif optimal_prediction == "O":
        return "Similar markets at this price level tend to be overpriced."
    else:  # F
        return "Similar markets at this price level tend to be fairly priced."


def load_environment(
    max_examples: int = -1,
    seed: int = 42,
    split: str = "train",
    hint_ratio: float = 0.0,  # Fraction of examples that get hints (0.0-1.0)
    **_: object,
) -> vf.Environment:
    """
    Prime verifiers environment for Polymarket trading with pseudo-SFT.
    
    Args:
        max_examples: Limit total examples (-1 for all)
        seed: Random seed
        split: "train", "val", or "all"
        hint_ratio: Fraction of examples (0.0-1.0) that include optimal action hints
                   for curriculum learning (default 0.0 = no hints)
    """
    rng = random.Random(seed)
    
    print(f"[polymarket_trader v0.5.0] Pseudo-SFT with hindsight labeling")
    if hint_ratio > 0:
        print(f"[polymarket_trader] Curriculum learning: {hint_ratio*100:.0f}% of examples include hints")
    
    data = _load_precomputed_data()
    
    if split == "train":
        raw_examples = data["train"]
    elif split == "val":
        raw_examples = data["val"]
    else:
        raw_examples = data["train"] + data["val"]
    
    print(f"[polymarket_trader] Using {split} split: {len(raw_examples)} examples")
    
    if seed != 42:
        rng.shuffle(raw_examples)
    
    if max_examples > 0:
        raw_examples = raw_examples[:max_examples]

    examples: List[Dict[str, object]] = []
    optimal_action_counts = {"U": 0, "O": 0, "F": 0}
    
    for ex in raw_examples:
        # Compute hindsight-optimal prediction
        optimal_prediction = _compute_hindsight_optimal_action(
            outcome=ex["outcome"],
            current_price=ex["current_price"],
        )
        optimal_action_counts[optimal_prediction] += 1
        
        # Decide if this example gets a hint (curriculum learning)
        include_hint = rng.random() < hint_ratio
        hint = _get_hint_text(optimal_prediction) if include_hint else None
        
        prompt = _build_prompt(
            question=ex["question"],
            current_price=ex["current_price"],
            time_remaining=ex["time_remaining"],
            position_state=ex["position_state"],
            volume_24h=ex.get("volume_24h", 0),
            volatility_24h=ex.get("volatility_24h", 0.0),
            spread=ex.get("spread", 0.01),
            hint=hint,
        )
        
        examples.append({
            "system_prompt": SYSTEM_MESSAGE,
            "question": prompt,
            "answer": json.dumps({
                "market_id": ex["market_id"],
                "outcome": ex["outcome"],
                "position_state": ex["position_state"],
                "current_price": ex["current_price"],
                "optimal_prediction": optimal_prediction,
            }),
            "info": {
                "market_id": ex["market_id"],
                "question": ex["question"],
                "current_price": ex["current_price"],
                "time_remaining": ex["time_remaining"],
                "position_state": ex["position_state"],
                "optimal_prediction": optimal_prediction,
                "has_hint": include_hint,
            },
        })

    if not examples:
        raise ValueError("No examples were built.")

    # Print label distribution for diagnostics
    total = sum(optimal_action_counts.values())
    print(f"[polymarket_trader] Optimal action distribution:")
    print(f"  U (underpriced/buy YES): {optimal_action_counts['U']} ({optimal_action_counts['U']/total*100:.1f}%)")
    print(f"  O (overpriced/buy NO):   {optimal_action_counts['O']} ({optimal_action_counts['O']/total*100:.1f}%)")
    print(f"  F (fairly priced/hold):  {optimal_action_counts['F']} ({optimal_action_counts['F']/total*100:.1f}%)")

    dataset = Dataset.from_list(examples)
    rubric = vf.Rubric(funcs=[_make_reward_fn()])
    return vf.SingleTurnEnv(dataset=dataset, rubric=rubric)


# Export for evaluation scripts
compute_pnl = _compute_pnl
extract_prediction = _extract_prediction
compute_hindsight_optimal_action = _compute_hindsight_optimal_action
