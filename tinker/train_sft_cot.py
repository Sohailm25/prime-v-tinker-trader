"""
SFT for CoT Polymarket Trader.

Same as train_sft.py but uses the LLM-generated CoT dataset with
<reasoning>...</reasoning><decision>ACTION</decision> format.
"""

import json
import logging
import os
import random
import time
from pathlib import Path

import tinker
from tinker_cookbook import checkpoint_utils, model_info, renderers
from tinker_cookbook.supervised.common import compute_mean_nll
from tinker_cookbook.supervised.data import conversation_to_datum
from tinker_cookbook.tokenizer_utils import get_tokenizer
from tinker_cookbook.utils import ml_log

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)
logging.getLogger("httpx").setLevel(logging.WARN)

# ── Config ──────────────────────────────────────────────────────────
MODEL = "Qwen/Qwen3-4B-Instruct-2507"
TINKER_API_KEY = os.getenv("TINKER_API_KEY", "")
DATA_DIR = Path(__file__).parent.parent / "prime_cot" / "data"
LOG_DIR = Path(__file__).parent / "logs" / "sft_cot"

BATCH_SIZE = 16          # Smaller batch — longer sequences
LEARNING_RATE = 5e-5     # Slightly lower for CoT (more tokens per example)
EPOCHS = 3
MAX_LENGTH = 2048
LORA_RANK = 32
SAVE_EVERY = 10          # Save every 10 steps
CHECKPOINT_NAME = "sft_cot_final"
TTL_SECONDS = 604800     # 7 days


def load_jsonl(path: Path) -> list[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f]


def compute_action_distribution(conversations: list[dict]) -> dict[str, float]:
    import re
    from collections import Counter
    actions = []
    for conv in conversations:
        content = conv["messages"][-1]["content"]
        m = re.search(r"<decision>(.*?)</decision>", content)
        actions.append(m.group(1) if m else "UNKNOWN")
    counts = Counter(actions)
    total = len(actions)
    return {a: c / total for a, c in counts.items()}


def main():
    if TINKER_API_KEY:
        os.environ["TINKER_API_KEY"] = TINKER_API_KEY

    LOG_DIR.mkdir(parents=True, exist_ok=True)

    ml_logger = ml_log.setup_logging(
        log_dir=str(LOG_DIR),
        wandb_project=None,
        wandb_name=None,
        config={"model": MODEL, "batch_size": BATCH_SIZE, "lr": LEARNING_RATE,
                "epochs": EPOCHS, "lora_rank": LORA_RANK},
        do_configure_logging_module=True,
    )

    tokenizer = get_tokenizer(MODEL)
    renderer_name = model_info.get_recommended_renderer_name(MODEL)
    renderer = renderers.get_renderer(renderer_name, tokenizer)
    logger.info(f"Renderer: {renderer_name} | Model: {MODEL}")

    # Load CoT dataset
    train_path = DATA_DIR / "cot_sft_train.jsonl"
    val_path = DATA_DIR / "cot_sft_val.jsonl"
    train_convs = load_jsonl(train_path)
    val_convs = load_jsonl(val_path)
    logger.info(f"Train: {len(train_convs)} | Val: {len(val_convs)}")

    train_dist = compute_action_distribution(train_convs)
    logger.info(f"Train distribution: {train_dist}")

    # Setup training client
    service_client = tinker.ServiceClient(base_url=None)

    resume_info = checkpoint_utils.get_last_checkpoint(str(LOG_DIR))
    if resume_info:
        training_client = service_client.create_training_client_from_state_with_optimizer(
            resume_info["state_path"]
        )
        start_epoch = resume_info.get("loop_state", {}).get("epoch", 0)
        start_batch = resume_info.get("loop_state", {}).get("batch", 0)
        logger.info(f"Resuming from epoch {start_epoch}, batch {start_batch}")
    else:
        training_client = service_client.create_lora_training_client(
            base_model=MODEL, rank=LORA_RANK
        )
        start_epoch = 0
        start_batch = 0

    n_train_batches = len(train_convs) // BATCH_SIZE
    total_steps = n_train_batches * EPOCHS
    logger.info(f"Training: {EPOCHS} epochs × {n_train_batches} batches = {total_steps} steps")

    global_step = start_epoch * n_train_batches + start_batch

    for epoch in range(start_epoch, EPOCHS):
        logger.info(f"\n=== Epoch {epoch + 1}/{EPOCHS} ===")
        random.seed(epoch)
        shuffled = train_convs.copy()
        random.shuffle(shuffled)

        for batch_idx in range(start_batch if epoch == start_epoch else 0, n_train_batches):
            t0 = time.time()

            # Checkpoint
            if SAVE_EVERY > 0 and global_step % SAVE_EVERY == 0 and global_step > 0:
                checkpoint_utils.save_checkpoint(
                    training_client=training_client,
                    name=f"sft_cot_step{global_step:04d}",
                    log_path=str(LOG_DIR),
                    kind="both",
                    loop_state={"epoch": epoch, "batch": batch_idx},
                    ttl_seconds=TTL_SECONDS,
                )

            # LR schedule (linear decay to 10%)
            lr_mult = max(0.1, 1.0 - global_step / total_steps)
            current_lr = LEARNING_RATE * lr_mult
            adam = tinker.AdamParams(
                learning_rate=current_lr, beta1=0.9, beta2=0.95, eps=1e-8
            )

            # Batch
            bs = batch_idx * BATCH_SIZE
            be = min((batch_idx + 1) * BATCH_SIZE, len(shuffled))
            batch = [
                conversation_to_datum(
                    conv["messages"], renderer, MAX_LENGTH,
                    renderers.TrainOnWhat.ALL_ASSISTANT_MESSAGES,
                )
                for conv in shuffled[bs:be]
            ]

            # Forward-backward + optimizer step
            fwd_bwd_future = training_client.forward_backward(batch, loss_fn="cross_entropy")
            optim_future = training_client.optim_step(adam)

            fwd_bwd_result = fwd_bwd_future.result()
            optim_result = optim_future.result()

            # Metrics
            train_logprobs = [x["logprobs"] for x in fwd_bwd_result.loss_fn_outputs]
            train_weights = [d.loss_fn_inputs["weights"] for d in batch]
            train_nll = compute_mean_nll(train_logprobs, train_weights)

            metrics = {
                "epoch": epoch, "batch": batch_idx,
                "num_sequences": len(batch),
                "num_tokens": sum(d.model_input.length for d in batch),
                "learning_rate": current_lr,
                "train_mean_nll": train_nll,
                "progress": global_step / total_steps,
                "time_total": time.time() - t0,
            }
            if optim_result.metrics:
                metrics.update(optim_result.metrics)
            ml_logger.log_metrics(metrics=metrics, step=global_step)

            if batch_idx % 5 == 0:
                logger.info(
                    f"E{epoch+1} B{batch_idx}/{n_train_batches} | "
                    f"NLL: {train_nll:.4f} | LR: {current_lr:.2e}"
                )

            global_step += 1

        start_batch = 0

    # Validation NLL
    logger.info("\n=== Validation ===")
    val_batch = [
        conversation_to_datum(
            conv["messages"], renderer, MAX_LENGTH,
            renderers.TrainOnWhat.ALL_ASSISTANT_MESSAGES,
        )
        for conv in val_convs
    ]
    # Process in chunks of 16
    val_nlls = []
    for i in range(0, len(val_batch), BATCH_SIZE):
        chunk = val_batch[i:i + BATCH_SIZE]
        fwd_result = training_client.forward_backward(chunk, loss_fn="cross_entropy").result()
        logprobs = [x["logprobs"] for x in fwd_result.loss_fn_outputs]
        weights = [d.loss_fn_inputs["weights"] for d in chunk]
        val_nlls.append(compute_mean_nll(logprobs, weights))
    val_nll = sum(val_nlls) / len(val_nlls)
    logger.info(f"Val NLL: {val_nll:.4f}")

    # Save final
    logger.info("Saving final checkpoint...")
    checkpoint_utils.save_checkpoint(
        training_client=training_client,
        name=CHECKPOINT_NAME,
        log_path=str(LOG_DIR),
        kind="both",
        loop_state={"epoch": EPOCHS, "batch": n_train_batches},
        ttl_seconds=TTL_SECONDS,
    )

    ml_logger.close()
    logger.info(f"SFT CoT training complete! Checkpoint: {CHECKPOINT_NAME}")


if __name__ == "__main__":
    main()
