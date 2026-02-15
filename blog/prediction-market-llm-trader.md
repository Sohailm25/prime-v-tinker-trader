Title: Teaching an LLM to Trade Prediction Markets (And Why The Dumb Agent Still Won)
Date: 2026-02-14
Category: Experiments
Featured: true
Slug: prediction-market-llm-trader
Summary: i trained Qwen3-4B to make Polymarket trades using SFT + PPO. Solved the HOLD collapse problem with Chain-of-Thought reasoning. The LLM still couldn't beat a numeric PPO agent or even always-buy-no. Here's the full journey.

---

i wanted to get my hands dirty with RL training infrastructure.

Not to build a trading bot that prints money. Not to revolutionize prediction markets. Just to learn — to understand how GRPO vs PPO actually behaves, what SFT → RL pipelines feel like in practice, and where the sharp edges are when you're training LLMs with reinforcement learning.

Polymarket was the excuse. The real goal was developing intuition for this stuff by building something end to end.

Polymarket has these rich prediction markets — elections, crypto prices, geopolitical events — and the thesis was simple: an LLM that *understands* what "Will Bitcoin hit $100k?" means should have an edge over an agent that only sees numbers. The LLM can reason about what's likely, factor in real-world context, and make more informed decisions.

That was the thesis. The results told a different story.

## the starting point

i'd already built a numeric PPO agent (v1) for Polymarket trading as part of a broader experiment series. That agent was dirt simple: takes in price, volatility, volume, spread as raw numbers, outputs a probability estimate, and uses Kelly Criterion for position sizing. No language. No reasoning. Just numbers in, bet size out.

It worked embarrassingly well: **+2.28% mean return, 90% win rate** across 20 validation markets. Not because it's genius — the validation set has some easy markets. But it set the bar.

The question was whether giving the agent language (and therefore world knowledge) could push it further. Could reasoning about *what the market is actually asking* help find mispricings that pure numbers miss?

## the dataset

200 real Polymarket markets with known outcomes. Each market has a question ("Will the Fed cut rates in March?"), a current price (0.45 = market says 45% likely), time remaining, 24h volume, volatility, spread, and whether i already have a position.

The outcomes split 44% YES / 56% NO. 160 for training, 40 for validation.

Three possible actions: BUY_YES, BUY_NO, or HOLD.

This sounds trivial but that third action is where everything got interesting.

## attempt 1: Prime Intellect's RL Lab

i started with [Prime Intellect's GRPO infrastructure](https://docs.prime.rl/) because i'd been wanting to test it out and they had a clean environment API. Push an environment, write a reward function, get a trained model.

The environment was straightforward:

```python
def score(self, response: str, datum: dict) -> float:
    action = parse_action(response)
    if action == "BUY_YES":
        return (1.0 if outcome == 1 else 0.0) - price - 0.01
    elif action == "BUY_NO":
        return (1.0 if outcome == 0 else 0.0) - (1 - price) - 0.01
    elif action == "HOLD":
        return 0.0
    return -1.0  # invalid
```

Real P&L as the reward signal. BUY_YES on a 45¢ market that resolves YES = $0.54 profit (minus 1¢ transaction cost). BUY_YES on a market that resolves NO = -$0.46. HOLD always returns $0.00.

Six runs. Six flavors of the same failure.

Every single run collapsed to a single action within the first 50 training steps. Sometimes all BUY_YES, sometimes all BUY_NO. Never a mix. The model would find one action that had slightly positive expected reward and hammer it forever.

And HOLD? HOLD died instantly every time.

### why GRPO failed here

This is a 3-action discrete choice problem. GRPO (Group Relative Policy Optimization) works by sampling multiple completions per prompt and using the group's relative performance to compute advantages. It's designed for open-ended generation where there's a large output space.

With 3 actions and `rollouts_per_example=8`, you're sampling 8 times from a distribution over 3 tokens. By the time the model has even a slight preference, most of your samples agree. The "group" in GRPO becomes homogeneous. Advantage estimates collapse. Entropy craters.

Prime doesn't expose `entropy_coef` or KL penalty in their config. There's no knob to turn when exploration dies.

i tried everything reasonable:
- Temperature from 0.8 to 1.5
- Neutral token labels (A/B/C instead of BUY_YES/BUY_NO/HOLD) to test for token bias
- HOLD penalties (-0.10) to push the model away from risk aversion
- Prompt reordering (actions listed in different order)
- Different batch sizes (32, 64, 128)

Nothing worked. The fundamental issue is that GRPO's advantage signal degenerates in low-cardinality action spaces.

### when to use Prime vs. Tinker

i want to be honest about this because both platforms have real strengths.

**Prime is excellent when:**
- Your output space is large (freeform generation, code, dialogue)
- You want GRPO-style training with their managed infrastructure
- You need environment-based RL where the environment is complex
- You're doing standard RLHF/RLAIF on generative tasks

**Tinker is better when:**
- You need SFT → RL pipelines with fine-grained control
- Your action space is small/discrete (classification, decision-making)
- You want to customize the loss function directly (`forward_backward_custom`)
- You need PPO specifically (clip ratio, entropy bonus in the loss)

Prime's abstraction is higher-level. You define the environment, they handle training. Tinker gives you the loss function itself. For this experiment, i needed to put entropy directly into the loss gradient, and Tinker's `forward_backward_custom` let me do exactly that.

Neither platform is universally better. They solve different problems at different abstraction levels.

## attempt 2: Tinker API with PPO

After 6 failed Prime runs, i pivoted to [Tinker](https://tinker.build/). Different approach: SFT first to teach the model the action format, then PPO to optimize for profit.

### SFT: teaching the model to speak trader

Built a 159-example SFT dataset. For each market, computed the "correct" action based on P&L with a 10% minimum edge requirement:

```python
yes_pnl = (1.0 if outcome == 1 else 0.0) - price - 0.01
no_pnl = (1.0 if outcome == 0 else 0.0) - (1 - price) - 0.01
if yes_pnl > 0.10: action = "BUY_YES"
elif no_pnl > 0.10: action = "BUY_NO"
else: action = "HOLD"
```

The 10% edge threshold naturally balanced the distribution: 33% BUY_YES, 37% BUY_NO, 30% HOLD. No artificial balancing needed — if a market is close to fair value, both sides have small edges, so HOLD is correct.

SFT worked exactly as expected. 3 epochs, NLL dropped from 0.395 to 0.329. Model learned the format perfectly.

### PPO v1: the HOLD collapse begins

PPO training started strong. The model had a balanced action distribution from SFT. Entropy was healthy. Rewards were slightly positive.

Then by batch 40, HOLD hit 0%.

```
B01 | Ent=0.77 | HOLD=22%
B10 | Ent=0.69 | HOLD=17%
B20 | Ent=0.70 | HOLD=28%  ← still alive
B30 | Ent=0.68 | HOLD=16%
B40 | Ent=0.81 | HOLD=32%  ← misleading, about to die
```

Wait, that looks fine? The entropy was bouncing around, HOLD was present. But at evaluation (on the 40 held-out markets), the picture was brutal: **-$0.041 mean P&L, 77.5% win rate, 0% HOLD.**

The model learned to always trade. Never sit out. Which sounds confident but is actually terrible — some markets are close to efficient and the transaction cost eats you alive.

### PPO v2: entropy in the loss function

A key insight from reviewing the training dynamics: putting entropy as a reward bonus doesn't work well for PPO. The entropy bonus gets multiplied by advantages that are already near zero. The gradient signal is tiny.

The fix was `forward_backward_custom` in Tinker, which lets you define the actual loss function:

```python
loss = -ppo_clipped_surrogate + entropy_coef * action_entropy
```

Entropy directly in the loss means it affects every gradient update, not just through the reward channel.

This helped. Entropy held 3x longer (dying at batch 25 instead of batch 8 in the simplest config). Best checkpoint (batch 30): **+$0.008 P&L, 70% win rate, 0% HOLD.**

Still 0% HOLD at eval. Better P&L than v1 but still can't hold.

### PPO v3: shaped HOLD rewards

Maybe the model needs explicit reward shaping for HOLD decisions? Added:
- +$0.05 for correct abstention (market close to fair value)
- -$0.05 for missing a profitable trade (opportunity cost)

Entropy decay was slower (98%→64% over 60 batches instead of instant collapse). But HOLD still died.

```
B10 | Ent=0.87 | HOLD=12%
B20 | Ent=0.75 | HOLD=4%
B30 | Ent=0.69 | HOLD=2%
B40 | Ent=0.65 | HOLD=1%
```

Best checkpoint: +$0.012, 72.5% win rate.

Marginal improvement over v2 but the pattern was clear: PPO gradient pressure overwhelms HOLD in a 3-action space. The model discovers that BUY_YES and BUY_NO have high-variance returns while HOLD always returns exactly zero. From an optimization perspective, the model is right — why pick the zero-variance option when you can bet?

The problem is that HOLD carries INFORMATION. A model that never holds is saying "every market is mispriced" which is obviously wrong.

## the CoT breakthrough

At this point i'd read the [Trading-R1 paper](https://arxiv.org/abs/2501.02363) and FINSABER, both of which use Chain-of-Thought reasoning before trading decisions. The key insight (credit to the review process with my experiment reviewer) wasn't just "reasoning helps" — it was specifically about gradient signal.

When the model outputs a single token (BUY_YES/BUY_NO/HOLD), the policy gradient only flows through that ONE token. Three tokens competing for probability mass, and the one that returns $0.00 every time (HOLD) gets starved out.

But when you force the model to generate 100+ tokens of reasoning BEFORE the decision token, those reasoning tokens also get gradient signal. The model has to reason *through* why holding is correct:

```
<reasoning>
The current price of 0.92 suggests the market is already 
pricing in a near-certain YES outcome. With only 2% daily 
volatility and tight spreads, there's minimal mispricing 
to exploit. The risk-reward doesn't justify the 1% 
transaction cost on either side.
</reasoning>
<decision>HOLD</decision>
```

Those reasoning tokens create a richer gradient landscape. The model doesn't just learn "HOLD sometimes" — it learns the PATTERN of when to hold (efficient markets, low edge, high uncertainty).

### building CoT SFT data with Claude

Template-generated reasoning (the first attempt) was garbage. "This market has high volatility so we should BUY_YES" repeated with slightly different numbers teaches keyword parroting, not thinking.

So i spent ~$1.50 on 600 Claude Sonnet API calls to generate genuine reasoning for each training market:

```python
prompt = f"""Analyze this prediction market and decide: BUY_YES, BUY_NO, or HOLD.

Market: {market['question']}
Current Price: {market['current_price']:.3f}
...

Think step by step about whether this market is mispriced.
Format: <reasoning>YOUR ANALYSIS</reasoning><decision>ACTION</decision>"""
```

The resulting dataset had real diversity. 147 average words of reasoning (vs 48 from templates). Distribution: 32% BUY_YES, 39% BUY_NO, 29% HOLD. Each reasoning chain was genuinely different — different market-specific considerations, different risk assessments, different conclusions.

### CoT SFT results

93 steps, 3 epochs. NLL 1.59→1.27 (higher starting NLL than the single-token SFT because generating 150+ tokens of reasoning is harder than outputting one word).

Evaluated on the 40 val markets: **-$0.029 mean P&L, 27.5% win rate, 5% HOLD.**

The P&L is bad. The win rate is bad. But **HOLD survived**. 2 out of 40 markets got HOLD decisions. First time any model in this entire experiment produced a HOLD at evaluation.

The model had learned the reasoning format and was producing genuine analysis. It just hadn't learned to be GOOD at trading yet. That's what PPO is for.

### CoT PPO: HOLD lives

PPO with CoT. Same shaped rewards, same entropy bonus in the loss, but now with `max_tokens=384` (up from 16 for single-token actions) and `GROUP_SIZE=4` (fewer samples per prompt because each sample is 384 tokens of reasoning + decision).

```
B01 | Ent=0.96 | YES=38% NO=42% HOLD=20%
B10 | Ent=0.97 | YES=38% NO=40% HOLD=22%
B20 | Ent=0.90 | YES=46% NO=41% HOLD=13%
B30 | Ent=0.94 | YES=41% NO=41% HOLD=17%
B40 | Ent=0.95 | YES=31% NO=48% HOLD=20%
B50 | Ent=0.90 | YES=18% NO=55% HOLD=27%
B60 | Ent=0.95 | YES=27% NO=50% HOLD=23%
```

HOLD NEVER collapsed. 60 batches and it oscillated between 13-30% the entire run. Entropy stayed above 0.90 throughout (vs crashing to 0.01 in non-CoT runs). The reasoning tokens were doing exactly what we hypothesized — creating enough gradient diversity to keep the policy from collapsing.

For comparison, here's what PPO v3 (same hyperparameters, no CoT) looked like:

```
B01 | Ent=0.98 | HOLD=39%
B10 | Ent=0.87 | HOLD=12%
B20 | Ent=0.75 | HOLD=4%
B30 | Ent=0.69 | HOLD=2%
B40 | Ent=0.65 | HOLD=1%
```

Dead by batch 30.

## the results

Evaluated all 6 PPO CoT checkpoints (batch 10/20/30/40/50/final) at temperature 0.1 on the 40 val markets:

| Checkpoint | Mean P&L | Win Rate | HOLD % |
|------------|----------|----------|--------|
| Batch 10 | -$0.011 | 27.5% | 7.5% |
| Batch 20 | -$0.003 | 25.0% | 2.5% |
| Batch 30 | -$0.032 | 27.5% | 5.0% |
| Batch 40 | -$0.052 | 22.5% | 10.0% |
| **Batch 50** | **+$0.060** | **32.5%** | **5.0%** |
| Final (60) | +$0.037 | 37.5% | 7.5% |

And the full comparison against everything:

| Agent | Mean P&L | Win Rate | HOLD % |
|-------|----------|----------|--------|
| v1 Numeric PPO | **+2.28%** | **90%** | N/A |
| always_buy_no | +$0.063 | 60% | N/A |
| **CoT PPO B50** | **+$0.060** | **32.5%** | **5.0%** |
| CoT PPO Final | +$0.037 | 37.5% | 7.5% |
| PPO v3 B30 (no CoT) | +$0.012 | 72.5% | 0% |
| PPO v2 B30 (no CoT) | +$0.008 | 70.0% | 0% |
| CoT SFT (pre-PPO) | -$0.029 | 27.5% | 5.0% |
| Random | -14.56% | ~33% | ~33% |

### the temperature story

Training runs at temperature 1.0 (exploration). Evaluation uses 0.1 (greedy-ish). This suppresses the less-dominant action (HOLD) at eval time.

When i re-ran batch 50 at temperature 0.5, HOLD doubled from 5% to 10%, and the model stayed profitable at +$0.051:

| Checkpoint | Temp | P&L | HOLD % |
|------------|------|-----|--------|
| Batch 50 | 0.1 | +$0.060 | 5.0% |
| Batch 50 | 0.5 | +$0.051 | 10.0% |
| Final | 0.1 | +$0.037 | 7.5% |
| Final | 0.5 | -$0.015 | 15.0% |

The HOLD signal is there. Low temperature just compresses it. This is actually reassuring — the model genuinely learned when to hold, it's just that at low temperature the confidence difference between "slight hold preference" and "slight buy preference" gets resolved to buy.

## what CoT actually solved

The HOLD collapse isn't just a curiosity. It reveals something fundamental about how RL interacts with discrete action spaces in LLMs.

**Without CoT:** The policy gradient operates on exactly ONE token. Three tokens compete. The zero-variance option (HOLD) loses because it never generates signal. Even with shaped rewards (+$0.05 for correct holds), the gradient is a single scalar applied to one token's probability. It's like trying to teach someone to be patient by only rewarding the moment they choose to wait — they learn to never wait because the learning signal is too thin.

**With CoT:** The gradient flows through 100-200 reasoning tokens. The model learns patterns like "high price + low volatility → hold" not as a single-token association but as a REASONING CHAIN. Each reasoning token gets gradient signal. The model has to generate "the price is already high" and "volatility is low" and "transaction costs would eat the edge" before reaching the HOLD decision. This creates a much richer optimization landscape.

The entropy data tells the story directly:

- **Non-CoT PPO:** Entropy 0.98 → 0.01 in 30 batches (complete collapse)
- **CoT PPO:** Entropy 0.96 → 0.90 in 60 batches (barely moved)

Same hyperparameters. Same reward function. Same entropy coefficient. The only difference was whether the model had to think before deciding.

## the honest conclusion

The LLM didn't beat the numeric agent. Not even close. +$0.060 vs +2.28% isn't a contest.

But that wasn't really the interesting finding. The interesting findings are:

**1. CoT prevents action collapse in low-cardinality RL.** This is the generalizable result. If you're training an LLM with RL on a task with few discrete actions, forcing chain-of-thought reasoning before the action token keeps the policy from collapsing. The mechanism is clear: more tokens = more gradient signal = richer optimization landscape.

**2. GRPO degenerates on small action spaces.** Prime's GRPO infrastructure is great for generative tasks but fundamentally unsuited for 3-action classification. PPO with explicit entropy in the loss function is the right tool for this problem.

**3. The "reasoning tax" is real.** The LLM agent needs 150+ tokens of reasoning per trade. The numeric agent needs 6 floating-point numbers. For 40 markets, the LLM takes ~8 minutes to evaluate. The numeric agent takes milliseconds. If you're trading at scale, this latency differential matters.

**4. World knowledge didn't help (yet).** The LLM can identify "this is an election market with high certainty" and reason about it coherently. But that reasoning didn't translate to better P&L than a simple numeric model. Possible explanations: the dataset is too small (200 markets), the markets are too simple (the numeric features already capture the relevant information), or the model's world knowledge is miscalibrated for prediction market probabilities.

**5. SFT → PPO is the right pipeline.** This confirms the Trading-R1 approach. SFT teaches format and baseline reasoning. PPO optimizes for actual profit. Trying to go straight to RL (our Prime attempts) doesn't work for this kind of structured decision-making.

## what i'd do differently

**More markets.** 200 examples (160 train, 40 val) is small. With 500+ markets spanning different categories (politics, crypto, sports, science), the LLM's world knowledge would have more room to contribute.

**Richer state.** The current features (price, volume, volatility, spread, time remaining) are things the numeric agent can already use. Adding features that REQUIRE language understanding (market title, related market context, news sentiment) would give the LLM its actual advantage.

**Larger model.** Qwen3-4B is small. A 7B or 14B model with stronger world knowledge might show more of the reasoning advantage.

**Multi-step evaluation.** Single-market P&L misses the LLM's potential advantage in portfolio construction — knowing WHEN to be aggressive and when to be conservative across a set of correlated markets.

## the code

All of this is open. The full experiment code, datasets, training scripts, and evaluation results are at [github.com/Sohailm25/prime-v-tinker-trader](https://github.com/Sohailm25/prime-v-tinker-trader).

Key files:
- `tinker/train_sft_cot.py` — CoT SFT training
- `tinker/train_ppo_cot.py` — CoT PPO training with `forward_backward_custom`
- `tinker/evaluate_cot.py` — Evaluation across checkpoints
- `prime_cot/generate_cot_sft_llm.py` — Claude-generated reasoning data
- `environments/polymarket_trader/` — Environment + dataset

---

The numeric PPO agent won. The LLM agent learned to reason about markets, maintained a balanced action distribution, and came within spitting distance of the always-buy-no baseline. But it didn't beat the dumb agent.

Sometimes the interesting result is the one you didn't want.

i think the CoT finding generalizes well beyond trading. Any time you're doing RL with an LLM on a low-cardinality discrete action space, you'll hit this collapse problem. And chain-of-thought reasoning — real reasoning, not templated keywords — is the fix. The reasoning tokens aren't just for interpretability. They're load-bearing structure in the optimization landscape.

That's what i'd want people to take away from this.
