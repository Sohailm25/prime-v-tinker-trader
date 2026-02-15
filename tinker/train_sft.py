"""
Supervised Fine-Tuning (SFT) for Polymarket Trader.

Based on tinker-cookbook/tinker_cookbook/recipes/sl_loop.py
Trains Qwen3-4B on optimal trading actions using hindsight labels.
"""

import json
import logging
import os
import time
from pathlib import Path

import tinker
from tinker_cookbook import checkpoint_utils, model_info, renderers
from tinker_cookbook.supervised.common import compute_mean_nll
from tinker_cookbook.supervised.data import conversation_to_datum
from tinker_cookbook.tokenizer_utils import get_tokenizer
from tinker_cookbook.utils import ml_log

from config import get_config

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)
logging.getLogger("httpx").setLevel(logging.WARN)


def load_jsonl(path: Path) -> list[dict]:
    """Load JSONL file into a list of dicts."""
    conversations = []
    with open(path) as f:
        for line in f:
            conversations.append(json.loads(line))
    return conversations


def compute_action_distribution(conversations: list[dict]) -> dict[str, float]:
    """Compute the distribution of actions in the dataset."""
    from collections import Counter
    
    actions = [conv["messages"][-1]["content"] for conv in conversations]
    counts = Counter(actions)
    total = len(actions)
    
    distribution = {action: count / total for action, count in counts.items()}
    return distribution


def main():
    config = get_config()
    
    # Set API key
    if config.tinker_api_key:
        os.environ["TINKER_API_KEY"] = config.tinker_api_key
    
    # Setup logging
    ml_logger = ml_log.setup_logging(
        log_dir=config.sft_log_path,
        wandb_project=None,
        wandb_name=None,
        config=config,
        do_configure_logging_module=True,
    )
    
    # Get tokenizer and renderer
    tokenizer = get_tokenizer(config.model_name)
    renderer_name = model_info.get_recommended_renderer_name(config.model_name)
    renderer = renderers.get_renderer(renderer_name, tokenizer)
    logger.info(f"Using renderer: {renderer_name}")
    logger.info(f"Model: {config.model_name}")
    
    # Load dataset
    data_dir = Path(config.sft_dataset_path).parent
    train_path = data_dir / "sft_train.jsonl"
    val_path = data_dir / "sft_val.jsonl"
    
    logger.info(f"Loading train data from {train_path}")
    train_conversations = load_jsonl(train_path)
    logger.info(f"Loading val data from {val_path}")
    val_conversations = load_jsonl(val_path)
    
    logger.info(f"Train: {len(train_conversations)} examples")
    logger.info(f"Val: {len(val_conversations)} examples")
    
    # Check action distribution
    train_dist = compute_action_distribution(train_conversations)
    logger.info("Train action distribution:")
    for action, pct in train_dist.items():
        logger.info(f"  {action}: {pct*100:.1f}%")
    
    # Verify minimum representation (>20% each)
    for action in ["BUY_YES", "BUY_NO", "HOLD"]:
        if action not in train_dist or train_dist[action] < 0.20:
            logger.warning(f"Action {action} has <20% representation: {train_dist.get(action, 0)*100:.1f}%")
    
    # Setup training client
    service_client = tinker.ServiceClient(base_url=config.base_url)
    
    # Check for resuming
    resume_info = checkpoint_utils.get_last_checkpoint(config.sft_log_path)
    if resume_info:
        training_client = service_client.create_training_client_from_state_with_optimizer(
            resume_info["state_path"]
        )
        start_epoch = resume_info.get("loop_state", {}).get("epoch", 0)
        start_batch = resume_info.get("loop_state", {}).get("batch", 0)
        logger.info(f"Resuming from epoch {start_epoch}, batch {start_batch}")
    else:
        training_client = service_client.create_lora_training_client(
            base_model=config.model_name, rank=config.sft_lora_rank
        )
        start_epoch = 0
        start_batch = 0
    
    # Training loop
    n_train_batches = len(train_conversations) // config.sft_batch_size
    total_steps = n_train_batches * config.sft_epochs
    
    logger.info(f"Training for {config.sft_epochs} epochs ({n_train_batches} batches/epoch, {total_steps} total steps)")
    
    global_step = start_epoch * n_train_batches + start_batch
    
    for epoch in range(start_epoch, config.sft_epochs):
        logger.info(f"\n=== Epoch {epoch + 1}/{config.sft_epochs} ===")
        
        # Shuffle training data each epoch
        import random
        random.seed(epoch)
        shuffled_train = train_conversations.copy()
        random.shuffle(shuffled_train)
        
        for batch_idx in range(start_batch if epoch == start_epoch else 0, n_train_batches):
            start_time = time.time()
            metrics = {}
            
            # Save checkpoint
            if config.sft_save_every > 0 and global_step % config.sft_save_every == 0 and global_step > 0:
                checkpoint_utils.save_checkpoint(
                    training_client=training_client,
                    name=f"epoch{epoch}_step{batch_idx:04d}",
                    log_path=config.sft_log_path,
                    kind="state",
                    loop_state={"epoch": epoch, "batch": batch_idx},
                    ttl_seconds=config.ttl_seconds,
                )
            
            # Linear learning rate schedule
            lr_mult = max(0.1, 1.0 - global_step / total_steps)
            current_lr = config.sft_learning_rate * lr_mult
            adam_params = tinker.AdamParams(
                learning_rate=current_lr, beta1=0.9, beta2=0.95, eps=1e-8
            )
            
            # Get training batch and convert to datums
            batch_start = batch_idx * config.sft_batch_size
            batch_end = min((batch_idx + 1) * config.sft_batch_size, len(shuffled_train))
            batch_conversations = shuffled_train[batch_start:batch_end]
            
            batch = [
                conversation_to_datum(
                    conv["messages"],
                    renderer,
                    config.sft_max_length,
                    renderers.TrainOnWhat.ALL_ASSISTANT_MESSAGES,
                )
                for conv in batch_conversations
            ]
            
            # Training step
            fwd_bwd_future = training_client.forward_backward(batch, loss_fn="cross_entropy")
            optim_step_future = training_client.optim_step(adam_params)
            
            fwd_bwd_result = fwd_bwd_future.result()
            optim_result = optim_step_future.result()
            
            if optim_result.metrics:
                metrics.update(optim_result.metrics)
            
            # Compute train metrics
            train_logprobs = [x["logprobs"] for x in fwd_bwd_result.loss_fn_outputs]
            train_weights = [d.loss_fn_inputs["weights"] for d in batch]
            train_nll = compute_mean_nll(train_logprobs, train_weights)
            
            # Log metrics
            metrics.update(
                epoch=epoch,
                batch=batch_idx,
                num_sequences=len(batch),
                num_tokens=sum(d.model_input.length for d in batch),
                learning_rate=current_lr,
                train_mean_nll=train_nll,
                progress=global_step / total_steps,
                time_total=time.time() - start_time,
            )
            
            ml_logger.log_metrics(metrics=metrics, step=global_step)
            
            if batch_idx % 10 == 0:
                logger.info(
                    f"Epoch {epoch+1}/{config.sft_epochs} | "
                    f"Batch {batch_idx}/{n_train_batches} | "
                    f"NLL: {train_nll:.4f} | "
                    f"LR: {current_lr:.2e}"
                )
            
            global_step += 1
        
        # Reset start_batch for subsequent epochs
        start_batch = 0
    
    # Save final checkpoint
    logger.info("Saving final checkpoint...")
    checkpoint_utils.save_checkpoint(
        training_client=training_client,
        name=config.sft_checkpoint_name,
        log_path=config.sft_log_path,
        kind="both",  # Save both state and weights
        loop_state={"epoch": config.sft_epochs, "batch": n_train_batches},
        ttl_seconds=config.ttl_seconds,
    )
    
    ml_logger.close()
    logger.info("SFT training completed!")
    logger.info(f"Final checkpoint saved as: {config.sft_checkpoint_name}")


if __name__ == "__main__":
    main()
