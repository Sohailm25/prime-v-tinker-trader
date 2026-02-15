#!/usr/bin/env python3
"""Generate CoT SFT examples using real Claude API calls for diverse reasoning.

Uses async concurrency (10 workers) to complete ~600 calls in ~5 minutes.
"""

import asyncio
import json
import random
import sys
import time
from pathlib import Path

import anthropic

random.seed(42)

SYSTEM_PROMPT = (
    "You are a prediction market trading agent. Analyze the market data, "
    "reason about whether the market is mispriced, and decide whether to "
    "BUY_YES, BUY_NO, or HOLD. Think step by step, then give your decision."
)

EDGE_THRESHOLD = 0.10
MODEL = "claude-sonnet-4-20250514"
MAX_CONCURRENT = 8  # concurrent API calls

STYLE_PROMPTS = [
    "Be analytical and structured in your reasoning.",
    "Focus on risk-reward and payoff scenarios.",
    "Think like a contrarian — what is the crowd getting wrong?",
    "Focus on market microstructure: spread, volume, liquidity.",
    "Be concise and telegraphic — get to the point quickly.",
    "Reason about time pressure and convergence dynamics.",
    "Think probabilistically — where does your estimate diverge from the market?",
    "Consider your current position and how this trade fits.",
    "Start with the most surprising or unusual aspect of this market.",
    "Reason by elimination — rule out alternatives before concluding.",
]


def compute_action(market):
    price = market["current_price"]
    outcome = market["outcome"]
    pnl_yes = (1.0 - price) if outcome == 1 else -price
    pnl_no = price if outcome == 0 else -(1.0 - price)
    edge_yes = pnl_yes / max(price, 0.01)
    edge_no = pnl_no / max(1.0 - price, 0.01)
    if pnl_yes > pnl_no and edge_yes > EDGE_THRESHOLD:
        return "BUY_YES", edge_yes
    elif pnl_no > pnl_yes and edge_no > EDGE_THRESHOLD:
        return "BUY_NO", edge_no
    else:
        return "HOLD", max(edge_yes, edge_no)


def make_user_message(m):
    return (
        f"Market: {m['question']}\n"
        f"Current Price: {m['current_price']:.2f}\n"
        f"Time Remaining: {m['time_remaining']:.2%} of duration\n"
        f"24h Volume: ${m['volume_24h']:,}\n"
        f"24h Volatility: {m['volatility_24h']:.4f}\n"
        f"Spread: {m['spread']:.2f}\n"
        f"Current Position: {m['position_state']}"
    )


def augment_market(market, rng):
    m = dict(market)
    m["current_price"] = max(0.01, min(0.99, m["current_price"] + rng.uniform(-0.03, 0.03)))
    m["volume_24h"] = max(100, int(m["volume_24h"] * rng.uniform(0.7, 1.3)))
    m["volatility_24h"] = max(0.001, m["volatility_24h"] * rng.uniform(0.8, 1.2))
    if rng.random() < 0.3:
        m["position_state"] = rng.choice(["NONE", "YES", "NO"])
    return m


def build_prompt(market, action, style_idx):
    price = market["current_price"]
    style = STYLE_PROMPTS[style_idx % len(STYLE_PROMPTS)]
    action_desc = {
        "BUY_YES": f"buying YES (the market at {price:.0%} likely underprices the YES outcome)",
        "BUY_NO": f"buying NO (the market at {price:.0%} likely overprices the YES outcome)",
        "HOLD": "holding / passing (no clear edge worth trading on)",
    }
    return f"""You are an expert prediction market trader. Given this market data, write reasoning for why {action} ({action_desc[action]}) is the right move.

Market: {market['question']}
Current Price: {price:.2f} (implies {price:.0%} chance of YES)
Time Remaining: {market['time_remaining']:.0%} of duration left
24h Volume: ${market['volume_24h']:,}
24h Volatility: {market['volatility_24h']:.4f}
Spread: {market['spread']:.2f}
Current Position: {market['position_state']}

Style: {style}

Rules:
- Write 50-150 words of reasoning
- Express uncertainty naturally ("this might be underpriced", "the spread suggests") — NOT false confidence
- Mention relevant market features naturally, not as a checklist
- Do NOT mention any known outcome or insider info — reason purely from observable market data
- End with a clear conclusion supporting {action}
- Output ONLY the reasoning text, no tags or labels"""


async def generate_one(client, sem, market, action, edge, style_idx, temp):
    """Generate a single example with concurrency control."""
    prompt = build_prompt(market, action, style_idx)

    for attempt in range(3):
        async with sem:
            try:
                resp = await asyncio.wait_for(
                    asyncio.to_thread(
                        client.messages.create,
                        model=MODEL,
                        max_tokens=300,
                        temperature=temp,
                        messages=[{"role": "user", "content": prompt}],
                    ),
                    timeout=45,
                )
                reasoning = resp.content[0].text.strip()

                # Trim to ~150 words
                words = reasoning.split()
                if len(words) > 160:
                    reasoning = " ".join(words[:150])
                    for i in range(len(reasoning) - 1, max(len(reasoning) - 40, 0), -1):
                        if reasoning[i] in ".!":
                            reasoning = reasoning[: i + 1]
                            break

                return {
                    "messages": [
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": make_user_message(market)},
                        {"role": "assistant", "content": f"<reasoning>{reasoning}</reasoning><decision>{action}</decision>"},
                    ],
                    "action": action,
                    "edge": round(edge, 4),
                }
            except Exception as e:
                print(f"    attempt {attempt+1} error: {type(e).__name__}: {e}", flush=True)
                if attempt < 2:
                    await asyncio.sleep(2 ** (attempt + 1))
                else:
                    return None


async def run_batch(client, tasks, label):
    """Run a batch of tasks with progress reporting."""
    sem = asyncio.Semaphore(MAX_CONCURRENT)
    done = 0
    total = len(tasks)
    results = [None] * total

    async def wrapped(idx, market, action, edge, style_idx, temp):
        nonlocal done
        result = await generate_one(client, sem, market, action, edge, style_idx, temp)
        results[idx] = result
        done += 1
        if done % 20 == 0 or done == total:
            print(f"  [{label}] {done}/{total}", flush=True)

    coros = []
    for i, (market, style_idx, temp) in enumerate(tasks):
        action, edge = compute_action(market)
        coros.append(wrapped(i, market, action, abs(edge), style_idx, temp))

    await asyncio.gather(*coros)
    return [r for r in results if r is not None]


def main():
    client = anthropic.Anthropic()

    base = Path(__file__).resolve().parent.parent
    dataset_path = base / "environments/polymarket_trader/polymarket_trader/data/precomputed_dataset.json"
    out_dir = Path(__file__).resolve().parent / "data"
    out_dir.mkdir(parents=True, exist_ok=True)

    with open(dataset_path) as f:
        data = json.load(f)

    rng = random.Random(42)

    # Build tasks: (market, style_idx, temperature)
    train_tasks = []
    train_markets = data["train"]
    for i, m in enumerate(train_markets):
        train_tasks.append((m, i, 0.9))
    idx = len(train_tasks)
    while len(train_tasks) < 500:
        aug = augment_market(train_markets[idx % len(train_markets)], rng)
        train_tasks.append((aug, rng.randint(0, len(STYLE_PROMPTS) - 1), rng.choice([0.7, 0.8, 0.9, 1.0])))
        idx += 1

    val_tasks = []
    val_markets = data["val"]
    for i, m in enumerate(val_markets):
        val_tasks.append((m, i, 0.9))
    idx = len(val_tasks)
    while len(val_tasks) < 100:
        aug = augment_market(val_markets[idx % len(val_markets)], rng)
        val_tasks.append((aug, rng.randint(0, len(STYLE_PROMPTS) - 1), rng.choice([0.7, 0.8, 0.9, 1.0])))
        idx += 1

    t0 = time.time()

    print(f"Generating {len(train_tasks)} train examples...", flush=True)
    train_examples = asyncio.run(run_batch(client, train_tasks, "train"))
    rng.shuffle(train_examples)

    print(f"Generating {len(val_tasks)} val examples...", flush=True)
    val_examples = asyncio.run(run_batch(client, val_tasks, "val"))

    elapsed = time.time() - t0
    print(f"\nDone in {elapsed:.0f}s ({elapsed/60:.1f} min)", flush=True)

    # Save
    def save_jsonl(examples, path):
        with open(path, "w") as f:
            for ex in examples:
                f.write(json.dumps({"messages": ex["messages"]}) + "\n")

    save_jsonl(train_examples, out_dir / "cot_sft_train.jsonl")
    save_jsonl(val_examples, out_dir / "cot_sft_val.jsonl")

    # Stats
    print(f"\n=== CoT SFT Dataset Generated (LLM) ===")
    print(f"Train: {len(train_examples)}  |  Val: {len(val_examples)}")
    for name, examples in [("Train", train_examples), ("Val", val_examples)]:
        actions = [e["action"] for e in examples]
        word_counts = [len(e["messages"][2]["content"].split()) for e in examples]
        print(f"\n--- {name} ---")
        for a in ["BUY_YES", "BUY_NO", "HOLD"]:
            c = actions.count(a)
            print(f"  {a}: {c} ({c/len(actions)*100:.1f}%)")
        print(f"  Avg words: {sum(word_counts)/len(word_counts):.0f}")

    # Samples
    print("\n=== Sample Outputs ===")
    for action_type in ["BUY_YES", "BUY_NO", "HOLD"]:
        matches = [e for e in train_examples if e["action"] == action_type]
        if matches:
            ex = matches[0]
            print(f"\n--- {action_type} ---")
            print(f"User: {ex['messages'][1]['content'][:80]}...")
            print(f"Assistant: {ex['messages'][2]['content'][:500]}")

    print(f"\nFiles saved to:")
    print(f"  {out_dir / 'cot_sft_train.jsonl'}")
    print(f"  {out_dir / 'cot_sft_val.jsonl'}")


if __name__ == "__main__":
    main()
