import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig, get_peft_model

def pick_dtype():
    major, _ = torch.cuda.get_device_capability()
    return torch.bfloat16 if major >= 8 else torch.float16

def load_tokenizer(config):
    tokenizer=AutoTokenizer.from_pretrained(config.model_name)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token=tokenizer.eos_token
    tokenizer.padding_side="left"
    return tokenizer

def load_policy(config):
    tokenizer=load_tokenizer(config)
    dtype = pick_dtype()

    policy=AutoModelForCausalLM.from_pretrained(config.model_name, dtype=dtype).to(config.device)
    ref_policy=AutoModelForCausalLM.from_pretrained(config.model_name, dtype=dtype).to(config.device)
    ref_policy.eval()
    for p in ref_policy.parameters():
        p.requires_grad=False


    lora=LoraConfig(
        r=config.lora_r,
        lora_alpha=config.lora_alpha,
        lora_dropout=0.0,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    )

    policy=get_peft_model(policy,lora)
    return tokenizer,policy,ref_policy