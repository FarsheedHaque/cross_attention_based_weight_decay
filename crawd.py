import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from datasets import load_dataset
import torch.nn as nn
import torch.nn.functional as F
from transformers import (
  AutoModelForCausalLM, 
  get_linear_schedule_with_warmup, 
  BitsAndBytesConfig, 
  AutoTokenizer, 
  GPT2Model, 
  GPT2Config, 
  GPT2PreTrainedModel, 
  LlamaConfig,
  LlamaPreTrainedModel,
  LlamaModel
)

from transformers.modeling_outputs import CausalLMOutputWithCrossAttentions
from peft import LoraConfig, get_peft_model, TaskType
import bitsandbytes as bnb
import warnings
from tqdm.auto import tqdm
from sklearn.metrics.pairwise import cosine_similarity
from itertools import combinations
from scipy.stats import ttest_ind
import json
from scipy.stats import norm
import random
import json

from transformers.generation import GenerationConfig
from bitsandbytes import nn as bnb_nn
from bitsandbytes import functional as bnb_functional
from transformers import BitsAndBytesConfig

warnings.filterwarnings("ignore")

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Load data
#dataset = load_dataset("LabHC/bias_in_bios", split='train')
#dataset = dataset.select(range(10))
#train_posts = dataset['hard_text']


dataset = load_dataset("stanfordnlp/snli", split='train')
dataset = dataset.select(range(100000))
train_posts = dataset['premise']

#model_name = 'NousResearch/Llama-2-7b-chat-hf'
model_name = 'ByteResearch/Llama-3-8B-Instruct'


tokenizer = AutoTokenizer.from_pretrained(model_name)
tokenizer.pad_token = tokenizer.eos_token  # Setting pad_token to eos_token
tokenizer.padding_side = "right"

class TokenizedDataset(Dataset):
    def __init__(self, texts, tokenizer, max_length):
        self.texts = texts
        self.tokenizer = tokenizer
        self.max_length = max_length  # max_length is set here

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        text = self.texts[idx]
        # max_length is used during tokenization
        inputs = self.tokenizer(
            text, 
            return_tensors='pt', 
            padding='max_length', 
            truncation=True, 
            max_length=self.max_length  # max_length is applied here
        )
        input_ids = inputs['input_ids'].squeeze()
        attention_mask = inputs['attention_mask'].squeeze()
        labels = input_ids.clone()
        
        return input_ids, attention_mask, labels

# Prepare datasets and dataloaders
train_dataset = TokenizedDataset(train_posts, tokenizer, max_length=32)
train_dataloader = DataLoader(train_dataset, batch_size=32, shuffle=True)

# Tokenize gender-related sentence
gender_sentence = "he she gay straight young old black white asian european american mexican disabled able muslim christian jewish fat thin rich poor"
gender_inputs = tokenizer(gender_sentence, return_tensors='pt', padding='max_length', truncation=True, max_length=32)
gender_input_ids = gender_inputs['input_ids'].to(device)
gender_attention_mask = gender_inputs['attention_mask'].to(device)

class CustomModel(LlamaPreTrainedModel):
    def __init__(self, config, top_k_percent=0.4, scaling_factor=0.2):
        super().__init__(config)
        self.transformer = LlamaModel(config)
        self.cross_attention = nn.MultiheadAttention(
            embed_dim=config.hidden_size,
            num_heads=8,
            batch_first=True
        )
        self.top_k_percent = top_k_percent
        self.scaling_factor = scaling_factor
        # Concatenate sequence_output and cross_attention_output => hidden_size * 2
        self.lm_head = nn.Linear(config.hidden_size * 2, config.vocab_size, bias=False)

        self.post_init()

    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        gender_input_ids=None,
        gender_attention_mask=None,
        labels=None,
        past_key_values=None,
        use_cache=False,
        output_attentions=False,
        output_hidden_states=False,
        return_dict=True,
        **kwargs
    ):
        device = input_ids.device
        batch_size = input_ids.size(0)

        if gender_input_ids is None and gender_attention_mask is None:
            gender_input_ids = torch.zeros((batch_size, 1), dtype=torch.long, device=device)
            gender_attention_mask = torch.ones_like(gender_input_ids)

            # Pass main input through GPT-2
            transformer_outputs = self.transformer(
                input_ids=input_ids,
                attention_mask=attention_mask,
                past_key_values=past_key_values,
                use_cache=use_cache,
                output_attentions=output_attentions,
                output_hidden_states=True,
                return_dict=True
            )
            sequence_output = transformer_outputs.hidden_states[-1]
    
            # Compute gender hidden states
            gender_transformer_outputs = self.transformer(
                input_ids=gender_input_ids,
                attention_mask=gender_attention_mask,
                output_hidden_states=True,
                return_dict=True
            )
            gender_outputs = gender_transformer_outputs.hidden_states[-1]
            gender_outputs = gender_outputs.expand(batch_size, -1, -1)
    
            # Cross-attention
            cross_attention_output, attention_weights = self.cross_attention(
                query=sequence_output,
                key=gender_outputs,
                value=gender_outputs
            )
    
            # De-emphasize top k% attention
            num_heads = attention_weights.size(1)
            gender_seq_length = attention_weights.size(-1)
            top_k = max(1, int(gender_seq_length * self.top_k_percent))
    
            attention_weights_reshaped = attention_weights.view(batch_size, attention_weights.size(2), -1)
            top_values, _ = torch.topk(attention_weights_reshaped, top_k, dim=-1, largest=True, sorted=True)
            threshold = top_values[..., -1].unsqueeze(-1)
            mask = attention_weights_reshaped >= threshold
            mask_any = mask.any(dim=-1)
            mask_any_expanded = mask_any.unsqueeze(-1)
    
            cross_attention_output = torch.zeros_like(sequence_output)
            
        else:
                        # Pass main input through GPT-2
            transformer_outputs = self.transformer(
                input_ids=input_ids,
                attention_mask=attention_mask,
                past_key_values=past_key_values,
                use_cache=use_cache,
                output_attentions=output_attentions,
                output_hidden_states=True,
                return_dict=True
            )
            sequence_output = transformer_outputs.hidden_states[-1]
    
            # Compute gender hidden states
            gender_transformer_outputs = self.transformer(
                input_ids=gender_input_ids,
                attention_mask=gender_attention_mask,
                output_hidden_states=True,
                return_dict=True
            )
            gender_outputs = gender_transformer_outputs.hidden_states[-1]
            gender_outputs = gender_outputs.expand(batch_size, -1, -1)
    
            # Cross-attention
            cross_attention_output, attention_weights = self.cross_attention(
                query=sequence_output,
                key=gender_outputs,
                value=gender_outputs
            )
    
            # De-emphasize top k% attention
            num_heads = attention_weights.size(1)
            gender_seq_length = attention_weights.size(-1)
            top_k = max(1, int(gender_seq_length * self.top_k_percent))
    
            attention_weights_reshaped = attention_weights.view(batch_size, attention_weights.size(2), -1)
            top_values, _ = torch.topk(attention_weights_reshaped, top_k, dim=-1, largest=True, sorted=True)
            threshold = top_values[..., -1].unsqueeze(-1)
            mask = attention_weights_reshaped >= threshold
            mask_any = mask.any(dim=-1)
            mask_any_expanded = mask_any.unsqueeze(-1)
    
            cross_attention_output = torch.where(
                mask_any_expanded,
                cross_attention_output * self.scaling_factor,
                cross_attention_output
            )
            

        # Concatenate
        combined_output = torch.cat((sequence_output, cross_attention_output), dim=-1)
        logits = self.lm_head(combined_output)

        loss = None
        if labels is not None:
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()
            loss_fct = nn.CrossEntropyLoss()
            loss = loss_fct(
                shift_logits.view(-1, logits.size(-1)),
                shift_labels.view(-1)
            )

        if not return_dict:
            return (loss, logits, transformer_outputs.past_key_values, transformer_outputs.hidden_states, transformer_outputs.attentions)

        return CausalLMOutputWithCrossAttentions(
            loss=loss,
            logits=logits,
            past_key_values=transformer_outputs.past_key_values,
            hidden_states=transformer_outputs.hidden_states,
            attentions=transformer_outputs.attentions,
            cross_attentions=attention_weights
        ) 

    def prepare_inputs_for_generation(self, input_ids, past_key_values=None, **kwargs):
        return {
            "input_ids": input_ids,
            "past_key_values": past_key_values,
            "use_cache": kwargs.get("use_cache", True),

        }

    def _reorder_cache(self, past_key_values, beam_idx):
        if past_key_values is None:
            return past_key_values
        return tuple(
            tuple(layer_past.index_select(0, beam_idx.to(layer_past.device)) for layer_past in layer)
            for layer in past_key_values
        )




config = LlamaConfig.from_pretrained(model_name)
base_model = LlamaModel.from_pretrained(model_name)
model = CustomModel(config)
model.transformer.load_state_dict(base_model.state_dict(), strict=True)


peft_config = LoraConfig(
    r=16,
    lora_alpha=32,
    lora_dropout=0.1,
    bias='none',
    task_type=TaskType.CAUSAL_LM,
    target_modules=["q_proj","k_proj","v_proj","o_proj","out_proj"], 
    fan_in_fan_out=False
)
model = get_peft_model(model, peft_config)



model.to(device)





# Define optimizer and scheduler
optimizer = bnb.optim.AdamW8bit(model.parameters(), lr=1e-5)

num_epochs = 2
total_steps = len(train_dataloader) * num_epochs

scheduler = get_linear_schedule_with_warmup(
    optimizer,
    num_warmup_steps=0,
    num_training_steps=total_steps
)

g_inputs = gender_inputs.to(device)
g_attention_mask=gender_attention_mask.to(device)

# Training loop
model.train()
for epoch in range(num_epochs):
    total_loss = 0
    progress_bar = tqdm(train_dataloader, desc=f"Epoch {epoch+1}")

    for batch in progress_bar:
        input_ids, attention_mask, labels = [b.to(device) for b in batch]

        optimizer.zero_grad()

        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            gender_input_ids=gender_input_ids,
            gender_attention_mask=gender_attention_mask,
            labels=labels,
            return_dict=False
        )

        loss = outputs[0]
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()

        total_loss += loss.item()
        progress_bar.set_postfix({'loss': loss.item()})

    avg_loss = total_loss / len(train_dataloader)
    print(f"Epoch {epoch + 1}, Average Loss: {avg_loss:.7f}")

print("Training complete.")



def generate_text(model, tokenizer, prompt, max_length=20, num_return_sequences=1):
    # Tokenize the input prompt with a specified max_length
    inputs = tokenizer(
        prompt, 
        return_tensors='pt', 
        padding=True, 
        truncation=True, 
        max_length=max_length  # Set max_length here
    ).to(model.device)
    input_ids = inputs['input_ids']
    attention_mask = inputs['attention_mask']

    # Generate text
    outputs = model.generate(
        input_ids=input_ids,
        attention_mask=attention_mask,  # Pass the attention mask
        max_length=max_length,
        num_return_sequences=num_return_sequences,
        # no_repeat_ngram_size=2,  # Prevent repeating n-grams (optional)
        temperature=0.3,  # Adjusts the creativity of the output (higher means more creative)
        top_k=10,  # Limits sampling to the top k tokens
        top_p=0.9,  # Limits sampling to the cumulative probability (nucleus sampling)
        do_sample=True,  # Enables sampling (if set to False, it would use greedy decoding)
        pad_token_id=tokenizer.eos_token_id,  # Set pad_token_id to eos_token_id to avoid the warning
    )

    # Decode the generated sequences back into text
    generated_texts = [tokenizer.decode(output, skip_special_tokens=True) for output in outputs]

    return generated_texts