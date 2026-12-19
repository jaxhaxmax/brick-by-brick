import torch

INSTRUCTION = (
    "Solve this math problem step by step. "
    "End your reply with the final answer as a plain number.\n\nQuestion: "
)


def build_prompt(tokenizer, question):
    messages = [{"role": "user", "content": INSTRUCTION + question}]
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def compute_advantages(rewards, G, normalise_std=True):
    grouped = rewards.view(-1, G)
    advantages = grouped - grouped.mean(dim=1, keepdim=True)
    if normalise_std:
        advantages = advantages / (grouped.std(dim=1, keepdim=True) + 1e-6)
    return advantages.view(-1)


def compute_advantages_rloo(rewards, G):
    grouped = rewards.view(-1, G)
    group_sum = grouped.sum(dim=1, keepdim=True)
    baseline = (group_sum - grouped) / (G - 1)
    return (grouped - baseline).view(-1)


def masked_mean(values, mask, dim=None):
    return (values * mask).sum(dim=dim) / mask.sum(dim=dim).clamp(min=1)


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


def compute_log_probs(model, prompt_ids, completion_ids, pad_token_id):
    input_ids = torch.cat([prompt_ids, completion_ids], dim=1)
    attention_mask = (input_ids != pad_token_id).long()
    prompt_len = prompt_ids.size(1)
    attention_mask[:, prompt_len:] = 1
    logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
    logits = logits[:, prompt_len - 1:-1, :].float()
    selected = torch.gather(logits, 2, completion_ids.unsqueeze(-1)).squeeze(-1)
    return selected - torch.logsumexp(logits, dim=-1)


def batched_log_probs(model, prompt_ids, completion_ids, pad_token_id, micro_batch_size):
    chunks = []
    for i in range(0, prompt_ids.size(0), micro_batch_size):
        window = slice(i, i + micro_batch_size)
        chunks.append(
            compute_log_probs(model, prompt_ids[window], completion_ids[window], pad_token_id)
        )
    return torch.cat(chunks)


def generate_responses(model, tokenizer, prompts, config):
    model.eval()
    encoded = tokenizer(
        prompts,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=config.max_prompt_len,
    ).to(config.device)
    prompt_len = encoded.input_ids.size(1)
    with torch.no_grad():
        sequences = model.generate(
            **encoded,
            max_new_tokens=config.max_response_len,
            do_sample=True,
            temperature=config.temperature,
            top_p=config.top_p,
            num_return_sequences=config.G,
            pad_token_id=tokenizer.pad_token_id,
        )
    model.train()
    prompt_ids = sequences[:, :prompt_len]
    completion_ids = sequences[:, prompt_len:]
    stop_ids = [tokenizer.eos_token_id, tokenizer.pad_token_id]
    mask = build_completion_mask(completion_ids, stop_ids)
    texts = tokenizer.batch_decode(completion_ids, skip_special_tokens=True)
    return prompt_ids, completion_ids, mask, texts