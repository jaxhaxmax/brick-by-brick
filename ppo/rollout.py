def get_token_log_probs(logits:torch.Tensor,token_ids:torch.Tensor):
    log_probs_all=torch.log_softmax(logits, dim=-1)
    picked_log_prob=torch.gather(log_probs_all, dim=-1, index=token_ids.unsqueeze(-1))
    return picked_log_prob.squeeze(-1)



def generate_rollout(policy,ref_model, tokenizer,prompts:list[str],max_new_tokens: int = 50):
    tokenized_prompts = tokenizer(
    prompts,
    return_tensors="pt",
    padding=True
    )

    input_ids = tokenized_prompts["input_ids"]
    attention_mask = tokenized_prompts["attention_mask"]
    prompt_len = input_ids.shape[1]

    full_sequence_ids = policy.backbone.generate(
        input_ids=input_ids,
        attention_mask=attention_mask,
        max_new_tokens=max_new_tokens
    )
    full_attention_mask=torch.ones_like(full_sequence_ids)

    logits, value=policy(input_ids=full_sequence_ids,attention_mask=full_attention_mask)
    with torch.no_grad():
        ref_outputs=ref_model(input_ids=full_sequence_ids,attention_mask=full_attention_mask)
        logits_ref_model = ref_outputs.logits
    
    shifted_logits = logits[:, :-1, :]        # drop last position's prediction (nothing to predict after)
    shifted_targets = full_sequence_ids[:, 1:]  # drop first token (nothing predicted it)
    shifted_ref_logits = logits_ref_model[:, :-1, :]
    picked_log_probs = get_token_log_probs(shifted_logits, shifted_targets)
    picked_log_probs_ref=get_token_log_probs(shifted_ref_logits,shifted_targets)

    total_len = full_sequence_ids.shape[1]
    response_mask = torch.zeros_like(full_sequence_ids)
    response_mask[:, prompt_len:] = 1

    shifted_response_mask = response_mask[:, 1:]
    shifted_value = value[:, :-1]
    return full_sequence_ids, picked_log_probs, picked_log_probs_ref, shifted_value, shifted_response_mask









































