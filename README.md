# Teaching an LLM to Trade Prediction Markets

Training Qwen3-4B to make Polymarket trading decisions using SFT + PPO. This repo documents the full journey from GRPO on Prime Intellect to PPO on Tinker, and how Chain-of-Thought reasoning solved the HOLD collapse problem in low-cardinality RL action spaces.

**[Read the full blog post →](blog/prediction-market-llm-trader.md)**

## Key Finding

When training an LLM with PPO on a 3-action discrete space (BUY_YES / BUY_NO / HOLD), the HOLD action collapses to 0% within 30 batches. Chain-of-Thought reasoning — forcing the model to generate 100+ tokens of analysis before deciding — prevents this collapse by creating a richer gradient landscape.

CoT PPO maintained 15-30% HOLD throughout 60 batches of training. Without CoT, HOLD died every time.

## Results

| Agent | Mean P&L | Win Rate | HOLD % |
|-------|----------|----------|--------|
| v1 Numeric PPO | +2.28% | 90% | N/A |
| always_buy_no | +$0.063 | 60% | N/A |
| **CoT PPO B50** | **+$0.060** | **32.5%** | **5.0%** |
| PPO v3 (no CoT) | +$0.012 | 72.5% | 0% |
| CoT SFT (pre-PPO) | -$0.029 | 27.5% | 5.0% |

The LLM didn't beat the numeric agent. But CoT solving HOLD collapse is a generalizable finding for RL + LLMs.

## Repo Structure

```
├── tinker/                      # Tinker API training scripts
│   ├── config.py                # Shared config (model, dataset paths)
│   ├── train_sft.py             # Single-token SFT
│   ├── train_ppo.py             # Single-token PPO (v1)
│   ├── evaluate.py              # Single-token evaluation
│   ├── train_sft_cot.py         # CoT SFT training
│   ├── train_ppo_cot.py         # CoT PPO with forward_backward_custom
│   └── evaluate_cot.py          # CoT evaluation across checkpoints
├── prime_cot/                   # Prime Intellect infrastructure
│   ├── environment/             # Prime RL environment (GRPO)
│   ├── generate_cot_sft_llm.py  # Generate CoT SFT data via Claude API
│   ├── rl.toml                  # Prime GRPO config
│   └── rl_cot.toml              # Prime CoT config
├── environments/                # Shared environment + dataset
│   └── polymarket_trader/
│       └── polymarket_trader/
│           ├── polymarket_trader.py
│           └── data/
│               └── precomputed_dataset.json  # 200 real Polymarket markets
├── v1_numeric_agent/            # Baseline numeric PPO agent
│   └── src/
│       ├── agents/              # Kelly Criterion agent
│       ├── env/                 # Numeric environment
│       └── training/            # PPO training loop
└── blog/
    └── prediction-market-llm-trader.md
```

## Setup

### Tinker (SFT + PPO pipeline)

```bash
# Create venv with Python 3.11 (required for torch)
python3.11 -m venv tinker/.venv
source tinker/.venv/bin/activate

# Install dependencies
pip install tinker-sdk "numpy<2" torch tqdm

# Set API key
export TINKER_API_KEY="your-tinker-api-key"
```

### Prime Intellect (GRPO)

```bash
pip install prime-cli

# Push environment
cd prime_cot/environment
prime env push

# Run training
prime rl run ../rl_cot.toml
```

### Generate CoT SFT Data

```bash
export ANTHROPIC_API_KEY="your-key"
cd prime_cot
python generate_cot_sft_llm.py
```

This calls Claude Sonnet to generate genuine reasoning chains for each market. ~$1-2 for 600 calls.

## The HOLD Collapse Problem

In a 3-action space where HOLD returns $0.00, PPO gradient pressure consistently eliminates HOLD:

**Without CoT:**
```
B01 | Entropy=0.98 | HOLD=39%
B10 | Entropy=0.87 | HOLD=12%
B20 | Entropy=0.75 | HOLD=4%
B30 | Entropy=0.69 | HOLD=2%  ← effectively dead
```

**With CoT:**
```
B01 | Entropy=0.96 | HOLD=20%
B20 | Entropy=0.90 | HOLD=13%
B40 | Entropy=0.95 | HOLD=20%
B60 | Entropy=0.95 | HOLD=23%  ← still alive
```

Same hyperparameters, same rewards, same entropy coefficient. The only difference is whether the model reasons before deciding.

## Dataset

200 real Polymarket markets with known outcomes:
- 44% YES outcomes, 56% NO outcomes
- Features: question, current_price, time_remaining, volume_24h, volatility_24h, spread, position_state
- Train: 160, Val: 40

## License

MIT
