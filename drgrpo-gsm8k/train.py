import os

os.environ["PYTORCH_ALLOC_CONF"] = "expandable_segments:True"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import glob
import json
import shutil
import time

import torch
from datasets import load_dataset
from transformers import get_constant_schedule_with_warmup

from config import DrGRPOConfig
from model import load_models
from reward import calculate_reward
from utils import (
    batched_log_probs,
    build_prompt,
    compute_advantages,
    compute_log_probs,
    generate_responses,
    masked_mean,
)


def prune_old_checkpoints(output_dir, keep_last=20):
    checkpoints = sorted(
        glob.glob(os.path.join(output_dir, "checkpoint_step_*")),
        key=lambda p: int(p.split("_")[-1]),
    )
    while len(checkpoints) > keep_last:
        oldest = checkpoints.pop(0)
        shutil.rmtree(oldest)
        print(f"removed old checkpoint: {oldest}")


def build_optimizer(params, config):
    try:
        import bitsandbytes as bnb

        return bnb.optim.AdamW8bit(params, lr=config.learning_rate)
    except ImportError:
        return torch.optim.AdamW(params, lr=config.learning_rate)


def run_step(model, tokenizer, config, rows, optimizer, params):
    prompts = [build_prompt(tokenizer, q) for q in rows["question"]]
    ground_truths = rows["answer"]

    prompt_ids, completion_ids, mask, texts = generate_responses(
        model, tokenizer, prompts, config
    )
    torch.cuda.empty_cache()

    rewards = torch.tensor(
        [calculate_reward(texts[i], ground_truths[i // config.G]) for i in range(len(texts))],
        dtype=torch.float32,
        device=config.device,
    )
    advantages = compute_advantages(rewards, config.G)

    total = prompt_ids.size(0)
    num_micro = (total + config.micro_batch_size - 1) // config.micro_batch_size

    reference_log_probs = None
    if config.beta > 0:
        with torch.no_grad(), model.disable_adapter():
            reference_log_probs = batched_log_probs(
                model, prompt_ids, completion_ids,
                tokenizer.pad_token_id, config.micro_batch_size,
            )

    old_log_probs = None
    if config.inner_epochs > 1:
        with torch.no_grad():
            old_log_probs = batched_log_probs(
                model, prompt_ids, completion_ids,
                tokenizer.pad_token_id, config.micro_batch_size,
            )

    grad_norm = 0.0
    for _ in range(config.inner_epochs):
        optimizer.zero_grad(set_to_none=True)
        stats = {"ratio": 0.0, "clip_frac": 0.0, "kl": 0.0}

        for i in range(0, total, config.micro_batch_size):
            window = slice(i, i + config.micro_batch_size)
            log_probs = compute_log_probs(
                model, prompt_ids[window], completion_ids[window], tokenizer.pad_token_id
            )
            baseline = old_log_probs[window] if old_log_probs is not None else log_probs.detach()
            ratio = torch.exp(log_probs - baseline)
            advantage = advantages[window].unsqueeze(1)
            clipped = torch.clamp(ratio, 1 - config.clip_epsilon, 1 + config.clip_epsilon)
            per_token = -torch.min(ratio * advantage, clipped * advantage)

            if reference_log_probs is not None:
                delta = reference_log_probs[window] - log_probs
                kl = torch.exp(delta) - delta - 1.0
                per_token = per_token + config.beta * kl
                stats["kl"] += masked_mean(kl.detach(), mask[window]).item() / num_micro

            loss = (per_token * mask[window]).sum() / (total * config.max_response_len)
            loss.backward()

            with torch.no_grad():
                stats["ratio"] += masked_mean(ratio.detach(), mask[window]).item() / num_micro
                off = (ratio.detach() - 1).abs() > config.clip_epsilon
                stats["clip_frac"] += masked_mean(off.float(), mask[window]).item() / num_micro

            del log_probs, ratio, per_token, loss

        grad_norm = float(torch.nn.utils.clip_grad_norm_(params, 1.0))
        optimizer.step()

    grouped = rewards.view(-1, config.G)
    record = {
        "reward": round(rewards.mean().item(), 4),
        "solve_any": round((grouped.max(dim=1).values > 0).float().mean().item(), 4),
        "dead_groups": round((grouped.std(dim=1) < 1e-6).float().mean().item(), 4),
        "gen_len": round(mask.sum(dim=1).float().mean().item(), 1),
        "grad_norm": round(grad_norm, 4),
    }
    record.update({k: round(v, 5) for k, v in stats.items()})
    return record


def train():
    config = DrGRPOConfig()
    os.makedirs(config.output_dir, exist_ok=True)
    torch.manual_seed(config.seed)

    tokenizer, model = load_models(config)
    dataset = load_dataset("openai/gsm8k", "main", split="train").shuffle(seed=config.seed)

    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = build_optimizer(params, config)
    scheduler = get_constant_schedule_with_warmup(optimizer, num_warmup_steps=config.warmup_steps)

    log_file = open(os.path.join(config.output_dir, "trainlog.jsonl"), "a")
    cursor = 0
    skipped = 0
    started = time.time()

    for step in range(config.max_steps):
        rows = dataset[cursor:cursor + config.batch_size]
        cursor = (cursor + config.batch_size) % (len(dataset) - config.batch_size)

        try:
            record = run_step(model, tokenizer, config, rows, optimizer, params)
        except torch.OutOfMemoryError:
            optimizer.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()
            skipped += 1
            print(f"step {step} skipped, out of memory, {skipped} total", flush=True)
            continue

        scheduler.step()

        record["step"] = step
        record["lr"] = scheduler.get_last_lr()[0]
        record["elapsed"] = round(time.time() - started, 1)
        log_file.write(json.dumps(record) + "\n")
        log_file.flush()

        print(
            f"step {step} reward {record['reward']:.3f} any {record['solve_any']:.2f} "
            f"dead {record['dead_groups']:.2f} len {record['gen_len']:.0f} "
            f"ratio {record['ratio']:.4f} gn {record['grad_norm']:.3f} "
            f"{record['elapsed']:.0f}s",
            flush=True,
        )

        if step > 0 and step % config.save_every == 0:
            path = os.path.join(config.output_dir, f"checkpoint_step_{step}")
            model.save_pretrained(path)
            tokenizer.save_pretrained(path)
            print(f"checkpoint saved at step {step}", flush=True)
            prune_old_checkpoints(config.output_dir, config.keep_last)

    final = os.path.join(config.output_dir, "checkpoint_final")
    model.save_pretrained(final)
    tokenizer.save_pretrained(final)
    log_file.close()
    print(f"done, {skipped} steps skipped for memory")


if __name__ == "__main__":
    train()
