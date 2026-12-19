import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer

class PolicyWithValueHead(nn.Module):
    def __init__(self,model_name:str):
        super().__init__()
        #main model loaded
        self.backbone=AutoModelForCausalLM.from_pretrained(model_name)
        #hidden states
        hidden_size=self.backbone.config.hidden_size
        #crtic
        self.value_head=nn.Linear(hidden_size,1)
                                  
    def forward(self,input_ids,attention_mask):
        outputs=self.backbone(input_ids=input_ids,
                              attention_mask=attention_mask,
                              output_hidden_states=True)
        logits=outputs.logits
        hidden_state=outputs.hidden_states[-1]#we just need the last hidden layer's output
        '''
        logits
        [B, sequence_length, vocabulary_size]

        hidden_state
        [B, sequence_length, hidden_size] 
        '''
        value=self.value_head(hidden_state).squeeze(-1)#here we will get output as a scaler for each and every token here in each batch

        return logits,value
    
def load_reference_policy(model_name: str):
    ref_model=AutoModelForCausalLM.from_pretrained(model_name)
    ref_model.eval()
    for parameters in ref_model.parameters():
        parameters.requires_grad=False
    return ref_model

