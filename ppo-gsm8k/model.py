import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig, get_peft_model

def pick_dtype():
    major, _ = torch.cuda.get_device_capability()
    return torch.bfloat16 if major >= 8 else torch.float16


def load_tokenizer(config):
    tokenizer = AutoTokenizer.from_pretrained(config.model_name)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    return tokenizer

class PolicyWithValueHead(nn.Module):
    def __init__(self, backbone):
        super().__init__()
        self.backbone = backbone
        hidden_size = self.backbone.config.hidden_size
        self.value_head = nn.Linear(hidden_size, 1)
        nn.init.zeros_(self.value_head.weight)   # new
        nn.init.zeros_(self.value_head.bias)     # new

    def forward(self, input_ids, attention_mask):
        outputs = self.backbone(input_ids=input_ids,
                              attention_mask=attention_mask,
                              output_hidden_states=True)
        logits = outputs.logits
        hidden_state = outputs.hidden_states[-1]
        value = self.value_head(hidden_state.float().detach()).squeeze(-1)
        return logits, value

def load_models(config):
    tokenizer = load_tokenizer(config)
    backbone=AutoModelForCausalLM.from_pretrained(config.model_name, dtype=pick_dtype()).to(config.device)
    lora = LoraConfig(
        r=config.lora_r,
        lora_alpha=config.lora_alpha,
        lora_dropout=0.0,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        )
    backbone = get_peft_model(backbone, lora)
    backbone.print_trainable_parameters()
    model=PolicyWithValueHead(backbone).to(config.device)
    return tokenizer, model