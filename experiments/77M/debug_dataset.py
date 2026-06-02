#!/usr/bin/env python3
"""Debug: check dataset output and first SFT step"""
import os, sys, json, math, torch
os.environ["PYTORCH_ALLOC_CONF"] = "expandable_segments:True"
sys.path.insert(0, '/home/edward/Desktop/ternary_liquid_LLM_research/50M_parameter_LLM_training')

from transformers import GPT2Tokenizer
from datasets import load_dataset
from torch.utils.data import DataLoader, IterableDataset

tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
tokenizer.pad_token = tokenizer.eos_token

ASST_TAG = "<|assistant|>"
END_TAG = "<|assistant_end|>"
asst_ids = tokenizer.encode(ASST_TAG, add_special_tokens=False)
end_ids = tokenizer.encode(END_TAG, add_special_tokens=False)

print(f"ASST_TAG tokens: {asst_ids}")
print(f"END_TAG tokens: {end_ids}")

def format_and_tokenize(messages, max_len=512):
    parts = []
    for msg in messages:
        role, content = msg["role"], msg["content"]
        if role == "system": parts.append(f"System: {content}\n")
        elif role == "user": parts.append(f"User: {content}\n")
        elif role == "assistant": parts.append(f"Assistant: {content}\n{END_TAG}\n")
    text = "".join(parts)
    tokens = tokenizer.encode(text, max_length=max_len, truncation=True)
    labels = [-100] * len(tokens)
    i = 0
    in_asst = False
    while i < len(tokens):
        if not in_asst and tokens[i:i+len(asst_ids)] == asst_ids:
            in_asst = True; i += 1; continue
        if in_asst and tokens[i:i+len(end_ids)] == end_ids:
            in_asst = False
            for j in range(len(end_ids)):
                if i+j < len(tokens): labels[i+j] = tokens[i+j]
            i += len(end_ids); continue
        if in_asst: labels[i] = tokens[i]
        i += 1
    return torch.tensor(tokens, dtype=torch.long), torch.tensor(labels, dtype=torch.long)

# Test with a real SmolTalk example
print("\nLoading SmolTalk...")
data = load_dataset("HuggingFaceTB/smol-smoltalk", split="train", streaming=True)
sample = next(iter(data))
messages = sample["messages"]
tokens, labels = format_and_tokenize(messages)

print(f"Tokens shape: {tokens.shape}, labels shape: {labels.shape}")
print(f"Tokens min: {tokens.min().item()}, max: {tokens.max().item()}")
print(f"Labels non-ignore: {(labels != -100).sum().item()}/{labels.size(0)}")
print(f"Labels values (non -100): min={labels[labels != -100].min().item()}, max={labels[labels != -100].max().item()}")

vocab = 50257
if labels[labels != -100].numel() > 0:
    max_label = labels[labels != -100].max().item()
    print(f"Max label value: {max_label}, vocab size: {vocab}")
    if max_label >= vocab:
        print(f"ERROR: Label {max_label} >= vocab {vocab}!")

print(f"\nMessage structure:")
for msg in messages:
    print(f"  {msg['role']}: {msg['content'][:50]}...")

# Now test with random batch to simulate SFT
print("\n--- Testing batch forward ---")
import torch.nn as nn
import torch.nn.functional as F

# Build quick model
device = "cuda"
class QuickModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.wte = nn.Embedding(50257, 512)
        self.lm_head = nn.Linear(512, 50257, bias=False)
    def forward(self, x):
        return {"logits": self.lm_head(self.wte(x))}

model = QuickModel().to(device)
tokens = tokens.unsqueeze(0).to(device)
labels = labels.unsqueeze(0).to(device)

out = model(tokens)
logits = out["logits"]
print(f"Logits shape: {logits.shape}")
print(f"Logits has nan: {torch.isnan(logits).any().item()}")

loss = F.cross_entropy(logits.view(-1, logits.size(-1)), labels.view(-1), ignore_index=-100)
print(f"Loss: {loss.item()}, nan: {torch.isnan(loss).item()}")

if torch.isnan(loss):
    # Find which position causes nan
    losses = F.cross_entropy(logits.view(-1, logits.size(-1)), labels.view(-1), reduction='none')
    nan_pos = torch.where(torch.isnan(losses))[0]
    print(f"NaN at positions: {nan_pos[:10]}...")
    for p in nan_pos[:5]:
        print(f"  pos {p}: label={labels.view(-1)[p].item()}, logit_max={logits.view(-1, logits.size(-1))[p].max().item()}")
    
print("\nDone!")
