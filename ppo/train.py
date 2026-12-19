import torch
from model import PolicyWithValueHead, load_reference_policy
from rollout import generate_rollout
from advantage import compute_gae
from loss import compute_ppo_loss
from transformers import AutoTokenizer


def reward_function():
    pass

def train():
    model_name="nothing for now"
    tokenizer=AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    policy=PolicyWithValueHead(model_name)
    ref_model=load_reference_policy(model_name) 
    optimizer=torch.optim.Adam(policy.parameters(),lr=1e-5)
    prompts=["Yea so we can then continue with the implementation", "this is enough for today ig"]
    num_steps=10
    for step in range(num_steps):
        full_sequence_ids, picked_log_probs, picked_log_probs_ref, shifted_value, shifted_response_mask=generate_rollout(policy,ref_model, tokenizer,prompts)
        rewards=reward_function(full_sequence_ids,shifted_response_mask)
        advantages,returns=compute_gae(rewards, shifted_value)
        total_loss=compute_ppo_loss(picked_log_probs,picked_log_probs,picked_log_probs_ref,advantages,returns,shifted_value,shifted_response_mask)
        optimizer.zero_grad()
        total_loss.backward()
        optimizer.step()
        print(total_loss)
if __name__ == "__main__":
    train()
