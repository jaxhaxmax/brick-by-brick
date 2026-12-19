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

from model import load_models
from rollout import generate_rollout, build_prompt
from advantage import place_terminal_reward, compute_gae
from loss import compute_ppo_loss


def build_optimizers(policy, config):
    lora_params = [p for n, p in policy.named_parameters()
                   if p.requires_grad and "value_head" not in n]
    value_params = list(policy.value_head.parameters())
    try:
        import bitsandbytes as bnb
        opt_lora = bnb.optim.AdamW8bit(lora_params, lr=config.learning_rate)
        opt_value = bnb.optim.AdamW8bit(value_params, lr=config.value_lr)
    except ImportError:
        opt_lora = torch.optim.AdamW(lora_params, lr=config.learning_rate)
        opt_value = torch.optim.AdamW(value_params, lr=config.value_lr)
    return opt_lora, opt_value, lora_params, value_params


def masked_mean(values, mask):
    return (values * mask).sum() / mask.sum().clamp(min=1)


def whiten(advantages, mask, eps=1e-8):
    masked = advantages[mask.bool()]
    mean = masked.mean()
    std = masked.std()
    return (advantages - mean) / (std + eps)


def update_beta(beta, kl, kl_target, horizon=5, floor=0.03):
    proportional_error = max(-0.2, min(0.2, (kl - kl_target) / kl_target))
    beta_new = beta * (1 + proportional_error / horizon)
    return max(beta_new, floor)


def save_checkpoint(policy, tokenizer, path):
    policy.backbone.save_pretrained(path)
    tokenizer.save_pretrained(path)
    torch.save(policy.value_head.state_dict(), f"{path}/value_head.pt")


def prune_old_checkpoints(output_dir, keep_last):
    checkpoints = sorted(
        glob.glob(f"{output_dir}/checkpoint_step_*"),
        key=lambda p: int(p.split("_")[-1]),
    )
    while len(checkpoints) > keep_last:
        oldest = checkpoints.pop(0)
        shutil.rmtree(oldest)
        print(f"removed old checkpoint: {oldest}")


def recompute_new(policy, prompt_ids, completion_ids, pad_token_id):
    prompt_len = prompt_ids.size(1)
    input_ids = torch.cat([prompt_ids, completion_ids], dim=1)
    attention_mask = (input_ids != pad_token_id).long()
    attention_mask[:, prompt_len:] = 1

    logits, value = policy(input_ids=input_ids, attention_mask=attention_mask)
    logits = logits[:, prompt_len - 1:-1, :].float()
    value = value[:, prompt_len - 1:-1]

    log_probs_full = torch.log_softmax(logits, dim=-1)
    entropy = -(log_probs_full.exp() * log_probs_full).sum(dim=-1)

    selected = torch.gather(logits, 2, completion_ids.unsqueeze(-1)).squeeze(-1)
    new_log_probs = selected - torch.logsumexp(logits, dim=-1)
    return new_log_probs, value, entropy


def has_repetition(text, window=10):
    tokens = text.split()
    if len(tokens) < window * 2:
        return False
    seen = set()
    for i in range(len(tokens) - window + 1):
        chunk = tuple(tokens[i:i + window])
        if chunk in seen:
            return True
        seen.add(chunk)
    return False


def run_step(policy, tokenizer, config, rows, opt_lora, opt_value,
             lora_params, value_params, step):
    prompts = [build_prompt(tokenizer, q) for q in rows["question"]]
    ground_truths = rows["answer"]

    prompt_ids, completion_ids, mask, old_log_probs, old_values, ref_log_probs, rewards = \
        generate_rollout(policy, tokenizer, config, prompts, ground_truths)

    sample_texts = tokenizer.batch_decode(completion_ids[:3], skip_special_tokens=True)
    sample_token_lens = mask[:3].sum(dim=1).tolist()
    with open(f"{config.output_dir}/samples.txt", "a") as f:
        f.write(f"\n--- step {step} ---\n")
        for i, t in enumerate(sample_texts):
            flag = " [REPEAT]" if has_repetition(t) else ""
            f.write(
                f"[{i}] reward={rewards[i].item():.2f} words={len(t.split())} "
                f"tokens={sample_token_lens[i]}/{config.max_response_len}{flag}\n"
                f"QUESTION: {rows['question'][i]}\n"
                f"GROUND_TRUTH: {rows['answer'][i]}\n"
                f"COMPLETION:\n{t}\n"
            )

    sparse_rewards = place_terminal_reward(rewards, mask)
    advantages, returns = compute_gae(
        sparse_rewards, old_values, mask, config.gae_gamma, config.gae_lambda
    )

    # --- diagnostics on the raw (pre-whitening) advantages/values, per external review ---
    with torch.no_grad():
        valid = mask.bool()
        v_valid = old_values[valid]
        r_valid = returns[valid]
        adv_valid = advantages[valid]
        explained_var = 1 - ((r_valid - v_valid).var() / (r_valid.var() + 1e-8))
        v_mean = v_valid.mean().item()
        ret_mean = r_valid.mean().item()
        adv_mean = adv_valid.mean().item()
        adv_std = adv_valid.std().item()
        adv_frac_pos = (adv_valid > 0).float().mean().item()
        truncated_frac = (mask.sum(dim=1) == mask.size(1)).float().mean().item()

    advantages = whiten(advantages, mask)  # new — advantage whitening

    num_micro = config.batch_size // config.micro_batch_size
    gn_lora = 0.0
    gn_value = 0.0
    stats = {"ratio": 0.0, "clip_frac": 0.0, "kl": 0.0, "value_loss": 0.0, "entropy": 0.0}

    for epoch in range(config.ppo_epochs):
        opt_lora.zero_grad(set_to_none=True)
        opt_value.zero_grad(set_to_none=True)
        is_last_epoch = epoch == config.ppo_epochs - 1

        for i in range(0, config.batch_size, config.micro_batch_size):
            window = slice(i, i + config.micro_batch_size)
            new_log_probs, new_values, entropy = recompute_new(
                policy, prompt_ids[window], completion_ids[window], tokenizer.pad_token_id
            )
            window_ref = ref_log_probs[window] if ref_log_probs is not None else None

            loss, micro_stats = compute_ppo_loss(
                new_log_probs, old_log_probs[window],
                advantages[window], returns[window],
                new_values, mask[window],
                entropy=entropy,
                ref_log_probs=window_ref,
                clip_epsilon=config.clip_epsilon,
                value_coef=config.value_coef,
                beta=config.beta,
                entropy_coef=config.entropy_coef,
                entropy_target=config.entropy_target,
            )
            (loss / num_micro).backward()

            if is_last_epoch:
                with torch.no_grad():
                    ratio = torch.exp(new_log_probs - old_log_probs[window])
                    off = (ratio - 1).abs() > config.clip_epsilon
                    stats["ratio"] += masked_mean(ratio, mask[window]).item() / num_micro
                    stats["clip_frac"] += masked_mean(off.float(), mask[window]).item() / num_micro
                    stats["kl"] += micro_stats["kl"] / num_micro
                    stats["value_loss"] += micro_stats["value_loss"] / num_micro
                    stats["entropy"] += micro_stats["entropy"] / num_micro

            del new_log_probs, new_values, entropy, loss

        # separate grad-norm clipping — value head's gradient no longer shares
        # a norm budget with LoRA's much smaller gradients
        gn_lora = float(torch.nn.utils.clip_grad_norm_(lora_params, 1.0))
        gn_value = float(torch.nn.utils.clip_grad_norm_(value_params, 1.0))

        opt_value.step()
        if step >= config.critic_warmup_steps:
            opt_lora.step()
        # during critic warmup, LoRA gradients are computed and clipped (for
        # visibility into gn_lora) but never applied — opt_lora.step() is skipped

    config.beta = update_beta(config.beta, stats["kl"], config.kl_target,
                               horizon=5, floor=config.beta_floor)

    record = {
        "reward": round(rewards.mean().item(), 4),
        "gen_len": round(mask.sum(dim=1).float().mean().item(), 1),
        "gn_lora": round(gn_lora, 4),
        "gn_value": round(gn_value, 4),
        "beta": round(config.beta, 5),
        "explained_var": round(explained_var.item(), 5),
        "v_mean": round(v_mean, 5),
        "ret_mean": round(ret_mean, 5),
        "adv_mean": round(adv_mean, 5),
        "adv_std": round(adv_std, 5),
        "adv_frac_pos": round(adv_frac_pos, 5),
        "truncated_frac": round(truncated_frac, 5),
        "critic_warmup": step < config.critic_warmup_steps,
    }
    record.update({k: round(v, 5) for k, v in stats.items()})
    return record


def train(config):
    torch.manual_seed(config.seed)

    tokenizer, policy = load_models(config)
    opt_lora, opt_value, lora_params, value_params = build_optimizers(policy, config)
    scheduler = get_constant_schedule_with_warmup(opt_lora, num_warmup_steps=config.warmup_steps)

    dataset = load_dataset("openai/gsm8k", "main", split="train")
    dataset = dataset.shuffle(seed=config.seed)

    cursor = 0
    span = len(dataset) - config.batch_size
    skipped = 0
    started = time.time()
    os.makedirs(config.output_dir, exist_ok=True)
    log_file = open(f"{config.output_dir}/trainlog.jsonl", "a")

    for step in range(config.max_steps):
        rows = dataset[cursor:cursor + config.batch_size]
        cursor = (cursor + config.batch_size) % span

        try:
            record = run_step(policy, tokenizer, config, rows,
                               opt_lora, opt_value, lora_params, value_params, step)
        except torch.OutOfMemoryError:
            opt_lora.zero_grad(set_to_none=True)
            opt_value.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()
            skipped += 1
            print(f"step {step} skipped, out of memory, {skipped} total", flush=True)
            continue

        # scheduler only advances once the LoRA optimizer is actually stepping
        if step >= config.critic_warmup_steps:
            scheduler.step()

        record["step"] = step
        record["lr"] = scheduler.get_last_lr()[0]
        record["elapsed"] = round(time.time() - started, 1)
        log_file.write(json.dumps(record) + "\n")
        log_file.flush()

        print(
            f"step {step} {'[CRITIC-WARMUP] ' if record['critic_warmup'] else ''}"
            f"reward {record['reward']:.3f} kl {record['kl']:.4f} beta {record['beta']:.4f} "
            f"ev {record['explained_var']:.3f} v {record['v_mean']:.3f} ret {record['ret_mean']:.3f} "
            f"adv+frac {record['adv_frac_pos']:.3f} gn_lora {record['gn_lora']:.3f} "
            f"gn_value {record['gn_value']:.3f} trunc {record['truncated_frac']:.3f} "
            f"ratio {record['ratio']:.4f} clip_frac {record['clip_frac']:.3f} "
            f"vloss {record['value_loss']:.4f} entropy {record['entropy']:.4f} "
            f"{record['elapsed']:.0f}s",
            flush=True,
        )

        if step > 0 and step % config.save_every == 0:
            path = f"{config.output_dir}/checkpoint_step_{step}"
            save_checkpoint(policy, tokenizer, path)
            print(f"checkpoint saved at step {step}", flush=True)
            prune_old_checkpoints(config.output_dir, config.keep_last)

    save_checkpoint(policy, tokenizer, f"{config.output_dir}/checkpoint_final")
    log_file.close()
    print(f"done, {skipped} steps skipped for memory")


if __name__ == "__main__":
    from config import PPOConfig
    train(PPOConfig())