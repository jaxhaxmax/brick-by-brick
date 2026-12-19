import math
import os
import sys

import torch
from datasets import load_dataset
from peft import PeftModel
from transformers import AutoModelForCausalLM

from config import DrGRPOConfig
from model import load_tokenizer, pick_dtype
from reward import calculate_reward
from utils import build_prompt


def load_for_eval(config, adapter_path=None):
    model = AutoModelForCausalLM.from_pretrained(config.model_name, dtype=pick_dtype())
    model = model.to(config.device)
    if adapter_path is not None:
        model = PeftModel.from_pretrained(model, adapter_path)
    model.eval()
    return model


def evaluate(model, tokenizer, config, dataset, limit=None, batch_size=32):
    n = limit or len(dataset)
    correct = 0.0
    for start in range(0, n, batch_size):
        stop = min(start + batch_size, n)
        rows = dataset[start:stop]
        prompts = [build_prompt(tokenizer, q) for q in rows["question"]]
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


if __name__ == "__main__":
    config = DrGRPOConfig()
    tokenizer = load_tokenizer(config)
    test_set = load_dataset("openai/gsm8k", "main", split="test")

    limit = int(os.environ.get("EVAL_LIMIT", "500"))
    checkpoints = sys.argv[1:] or [os.path.join(config.output_dir, "checkpoint_final")]

    results = []
    model = load_for_eval(config)
    accuracy, stderr = evaluate(model, tokenizer, config, test_set, limit=limit)
    results.append(("base", accuracy, stderr))
    del model
    torch.cuda.empty_cache()

    for path in checkpoints:
        model = load_for_eval(config, path)
        accuracy, stderr = evaluate(model, tokenizer, config, test_set, limit=limit)
        parts = path.rstrip("/").split("/")
        label = "/".join(parts[-2:]) if len(parts) >= 2 else parts[-1]
        results.append((label, accuracy, stderr))
        del model
        torch.cuda.empty_cache()

    base_acc, base_err = results[0][1], results[0][2]
    print()
    for name, accuracy, stderr in results:
        line = f"{name:30s} {accuracy:.4f} +/- {stderr:.4f}"
        if name != "base":
            delta = accuracy - base_acc
            delta_err = math.sqrt(base_err ** 2 + stderr ** 2)
            verdict = "significant" if abs(delta) > 2 * delta_err else "within noise"
            line += f"   delta {delta:+.4f} +/- {delta_err:.4f}   {verdict}"
        print(line)
