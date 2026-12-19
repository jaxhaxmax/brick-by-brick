import math
import os
import sys

import torch
from datasets import load_dataset
from peft import PeftModel
from transformers import AutoModelForCausalLM

from config import PPOConfig
from model import load_tokenizer, pick_dtype
from reward import calculate_reward
from utils import build_prompt as build_prompt_instructed  # RLOO's own instruction wording

PROMPT_VARIANTS = ("plain", "instr")
RESPONSE_LENS = (256, 384)


def build_prompt_plain(tokenizer, question):
    messages = [{"role": "user", "content": question}]
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


PROMPT_FNS = {"plain": build_prompt_plain, "instr": build_prompt_instructed}


def load_for_eval(config, adapter_path=None):
    model = AutoModelForCausalLM.from_pretrained(config.model_name, dtype=pick_dtype())
    model = model.to(config.device)
    if adapter_path is not None:
        model = PeftModel.from_pretrained(model, adapter_path)
    model.eval()
    return model


def evaluate(model, tokenizer, config, dataset, prompt_fn, limit=None, batch_size=32):
    n = limit or len(dataset)
    correct = 0.0
    for start in range(0, n, batch_size):
        stop = min(start + batch_size, n)
        rows = dataset[start:stop]
        prompts = [prompt_fn(tokenizer, q) for q in rows["question"]]
        encoded = tokenizer(
            prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=config.max_prompt_len,
        ).to(config.device)
        with torch.no_grad():
            out = model.generate(
                **encoded,
                max_new_tokens=config.max_response_len,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
            )
        completions = tokenizer.batch_decode(
            out[:, encoded.input_ids.size(1):], skip_special_tokens=True
        )
        for text, truth in zip(completions, rows["answer"]):
            correct += calculate_reward(text, truth)
        print(f"{stop}/{n} running acc {correct / stop:.3f}", flush=True)
    accuracy = correct / n
    stderr = math.sqrt(accuracy * (1 - accuracy) / n)
    return accuracy, stderr


def report(rows):
    base_acc, base_err = rows[0][1], rows[0][2]
    for name, accuracy, stderr in rows:
        line = f"{name:28s} {accuracy:.4f} +/- {stderr:.4f}"
        if name != rows[0][0]:
            delta = accuracy - base_acc
            delta_err = math.sqrt(base_err ** 2 + stderr ** 2)
            verdict = "significant" if abs(delta) > 2 * delta_err else "within noise"
            line += f"   delta {delta:+.4f} +/- {delta_err:.4f}   {verdict}"
        print(line)


def main(checkpoint_path="/data/ppo_run/checkpoint_final", limit=None, response_lens=RESPONSE_LENS):
    base_config = PPOConfig()
    base_config.max_prompt_len = 256
    tokenizer = load_tokenizer(base_config)
    test_set = load_dataset("openai/gsm8k", "main", split="test")
    limit = limit or int(os.environ.get("EVAL_LIMIT", "500"))

    # results[(model, prompt_variant, resp_len)] = (accuracy, stderr)
    results = {}

    for resp_len in response_lens:
        config = PPOConfig()
        config.max_prompt_len = 256
        config.max_response_len = resp_len

        # base: one model load, both prompt variants, this length
        model = load_for_eval(config)
        for name in PROMPT_VARIANTS:
            print(f"\n-- base, {name}, resp_len={resp_len} --")
            acc, err = evaluate(model, tokenizer, config, test_set, PROMPT_FNS[name], limit=limit)
            results[("base", name, resp_len)] = (acc, err)
        del model
        torch.cuda.empty_cache()

        # checkpoint: one model load, both prompt variants, this length
        model = load_for_eval(config, checkpoint_path)
        for name in PROMPT_VARIANTS:
            print(f"\n-- checkpoint, {name}, resp_len={resp_len} --")
            acc, err = evaluate(model, tokenizer, config, test_set, PROMPT_FNS[name], limit=limit)
            results[("ckpt", name, resp_len)] = (acc, err)
        del model
        torch.cuda.empty_cache()

    # 3 comparisons per response length: plain/plain, base-plain vs ckpt-instr, instr/instr
    for resp_len in response_lens:
        base_plain = results[("base", "plain", resp_len)]
        base_instr = results[("base", "instr", resp_len)]
        ckpt_plain = results[("ckpt", "plain", resp_len)]
        ckpt_instr = results[("ckpt", "instr", resp_len)]

        print(f"\n=== max_response_len={resp_len}, max_prompt_len=256, n={limit} ===")

        print("\nno instruction on either side")
        report([("base", *base_plain), ("checkpoint_final", *ckpt_plain)])

        print("\ninstruction on checkpoint only, base plain")
        report([("base", *base_plain), ("checkpoint_final (instr)", *ckpt_instr)])

        print("\ninstruction on both sides")
        report([("base (instr)", *base_instr), ("checkpoint_final (instr)", *ckpt_instr)])


if __name__ == "__main__":
    ckpt = sys.argv[1] if len(sys.argv) > 1 else "/data/ppo_run/checkpoint_final"
    main(ckpt)