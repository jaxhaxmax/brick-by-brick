import torch
from reward import calculate_reward

INSTRUCTION = (
    "Solve this math problem step by step. Do the arithmetic directly with "
    "plain numbers (e.g. write '180 / 10 = 18', not LaTeX fractions or \\text{} "
    "notation) — this keeps your reasoning concise. Do not restate or re-derive "
    "anything once you've computed it. "
    "End your reply with the final answer as a plain number, and do not write "
    "anything after it.\n\nQuestion: "
)


def build_prompt(tokenizer, question):
    messages = [{"role": "user", "content": INSTRUCTION + question}]
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def build_completion_mask(completion_ids, stop_ids):
    length = completion_ids.size(1)
    is_stop = torch.zeros_like(completion_ids, dtype=torch.bool)
    for token_id in stop_ids:
        is_stop |= completion_ids == token_id
    first_stop = torch.full(
        (completion_ids.size(0),), length - 1, dtype=torch.long, device=completion_ids.device
    )
    found = is_stop.any(dim=1)
    first_stop[found] = is_stop.float().argmax(dim=1)[found]
    positions = torch.arange(length, device=completion_ids.device).unsqueeze(0)
    return (positions <= first_stop.unsqueeze(1)).long()


def _attention_mask(input_ids, prompt_len, pad_token_id):
    attention_mask = (input_ids != pad_token_id).long()
    attention_mask[:, prompt_len:] = 1
    return attention_mask


def batched_log_probs_and_values(policy, prompt_ids, completion_ids, pad_token_id, micro_batch_size):
    prompt_len = prompt_ids.size(1)
    log_probs_chunks = []
    value_chunks = []
    for i in range(0, prompt_ids.size(0), micro_batch_size):
        window = slice(i, i + micro_batch_size)
        input_ids = torch.cat([prompt_ids[window], completion_ids[window]], dim=1)
        attention_mask = _attention_mask(input_ids, prompt_len, pad_token_id)
        logits, value = policy(input_ids=input_ids, attention_mask=attention_mask)
        logits = logits[:, prompt_len - 1:-1, :].float()
        value = value[:, prompt_len - 1:-1]
        selected = torch.gather(logits, 2, completion_ids[window].unsqueeze(-1)).squeeze(-1)
        log_probs_chunks.append(selected - torch.logsumexp(logits, dim=-1))
        value_chunks.append(value)
    return torch.cat(log_probs_chunks), torch.cat(value_chunks)


def batched_ref_log_probs(policy, prompt_ids, completion_ids, pad_token_id, micro_batch_size):
    prompt_len = prompt_ids.size(1)
    chunks = []
    for i in range(0, prompt_ids.size(0), micro_batch_size):
        window = slice(i, i + micro_batch_size)
        input_ids = torch.cat([prompt_ids[window], completion_ids[window]], dim=1)
        attention_mask = _attention_mask(input_ids, prompt_len, pad_token_id)
        logits = policy.backbone(input_ids=input_ids, attention_mask=attention_mask).logits
        logits = logits[:, prompt_len - 1:-1, :].float()
        selected = torch.gather(logits, 2, completion_ids[window].unsqueeze(-1)).squeeze(-1)
        chunks.append(selected - torch.logsumexp(logits, dim=-1))
    return torch.cat(chunks)


def generate_rollout(policy, tokenizer, config, prompts, ground_truths):
    policy.eval()
    encoded = tokenizer(
        prompts,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=config.max_prompt_len,
    ).to(config.device)
    prompt_len = encoded.input_ids.size(1)

    with torch.no_grad():
        sequences = policy.backbone.generate(
            **encoded,
            max_new_tokens=config.max_response_len,
            do_sample=True,
            temperature=config.temperature,
            top_p=config.top_p,
            pad_token_id=tokenizer.pad_token_id,
        )
    policy.train()

    prompt_ids = sequences[:, :prompt_len]
    completion_ids = sequences[:, prompt_len:]

    stop_ids = [tokenizer.eos_token_id, tokenizer.pad_token_id]
    mask = build_completion_mask(completion_ids, stop_ids)

    with torch.no_grad():
        log_probs, value = batched_log_probs_and_values(
            policy, prompt_ids, completion_ids, tokenizer.pad_token_id, config.micro_batch_size
        )

    ref_log_probs = None
    if config.beta > 0:
        with torch.no_grad(), policy.backbone.disable_adapter():
            ref_log_probs = batched_ref_log_probs(
                policy, prompt_ids, completion_ids, tokenizer.pad_token_id, config.micro_batch_size
            )

    texts = tokenizer.batch_decode(completion_ids, skip_special_tokens=True)
    rewards = torch.tensor(
        [calculate_reward(text, gt) for text, gt in zip(texts, ground_truths)],
        dtype=torch.float32,
        device=config.device,
    )

    return prompt_ids, completion_ids, mask, log_probs, value, ref_log_probs, rewards