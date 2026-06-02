#!/usr/bin/env python3
"""Debug: find why loss is NaN in SFT"""
import os, sys, torch
os.environ["PYTORCH_ALLOC_CONF"] = "expandable_segments:True"
sys.path.insert(0, '/home/edward/Desktop/ternary_liquid_LLM_research/50M_parameter_LLM_training')

# Quick model load
from transformers import GPT2Tokenizer
tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
tokenizer.pad_token = tokenizer.eos_token

device = "cuda"

# Load checkpoint
ckpt = torch.load('/home/edward/Desktop/ternary_liquid_LLM_research/50M_parameter_LLM_training/original/final_model_bf16.pt', map_location='cpu')
sd = ckpt['model_state_dict'] if 'model_state_dict' in ckpt else ckpt
sd = {k.replace('_orig_mod.', ''): v for k, v in sd.items()}
print(f"Checkpoint loaded, {len(sd)} keys")

# Get lm_head to check weights
w = sd['lm_head.weight']
print(f"lm_head weight: shape={w.shape}, min={w.min().item():.4f}, max={w.max().item():.4f}, any_nan={torch.isnan(w).any().item()}")
print(f"lm_head weight has inf: {torch.isinf(w).any().item()}")

# Get wte
wte = sd['wte.weight']
print(f"wte: shape={wte.shape}, min={wte.min().item():.4f}, max={wte.max().item():.4f}")

# Test forward with a random batch
import torch.nn as nn, torch.nn.functional as F
import math

# Build minimal model
class AttentionBlock(nn.Module):
    def __init__(self): super().__init__(); self.n_head=8; self.n_embd=512; self.head_dim=64
    def forward(self, x): return x

class MLPBlock(nn.Module):
    def __init__(self): super().__init__()
    def forward(self, x): return x

class TransformerBlock(nn.Module):
    def __init__(self): super().__init__(); self.attn=AttentionBlock(); self.mlp=MLPBlock()
    def forward(self, x): return x

model = nn.Module()
model.wte = nn.Embedding(50257, 512)
model.wpe = nn.Embedding(1024, 512)
model.blocks = nn.ModuleList([TransformerBlock() for _ in range(8)])
model.ln_f = nn.LayerNorm(512)
model.lm_head = nn.Linear(512, 50257, bias=False)

# Load weights from checkpoint
model.wte.weight.data.copy_(sd['wte.weight'])
model.wpe.weight.data.copy_(sd['wpe.weight'])
model.lm_head.weight.data.copy_(sd['lm_head.weight'])

# Copy all layer weights
for i in range(8):
    model.blocks[i].attn = nn.Linear(512, 1536) if False else AttentionBlock()
    # Skip real layers for speed - test just lm_head

model.to(device)
model.eval()

print("\n--- Test forward ---")

# Create dummy input
input_ids = torch.randint(0, 1000, (2, 128), device=device)
labels = input_ids.clone()

# Forward without compile
with torch.no_grad():
    # Embed
    tok_emb = model.wte(input_ids)
    pos = torch.arange(128, device=device)
    pos_emb = model.wpe(pos)
    x = tok_emb + pos_emb
    x = model.ln_f(x)
    logits = model.lm_head(x)
    
    print(f"Logits: shape={logits.shape}, min={logits.min().item():.4f}, max={logits.max().item():.4f}")
    print(f"Logits has nan: {torch.isnan(logits).any().item()}")
    print(f"Logits has inf: {torch.isinf(logits).any().item()}")
    
    # Compute loss
    loss = F.cross_entropy(logits.view(-1, logits.size(-1)), labels.view(-1))
    print(f"Loss: {loss.item()}")
    
    # Also try with ignore_index
    labels2 = labels.clone()
    labels2[:, 64:] = -100
    loss2 = F.cross_entropy(logits.view(-1, logits.size(-1)), labels2.view(-1), ignore_index=-100)
    print(f"Loss (with ignore): {loss2.item()}")
    
    # Now test the real forward with a full sequence
    print("\n--- Test with full 512 sequence ---")
    input_ids2 = torch.randint(0, 50256, (4, 512), device=device)
    labels3 = input_ids2.clone()
    labels3[:, 256:] = -100
    
    tok_emb2 = model.wte(input_ids2)
    pos2 = torch.arange(512, device=device)
    pos_emb2 = model.wpe(pos2)
    x2 = tok_emb2 + pos_emb2
    x2 = model.ln_f(x2)
    logits2 = model.lm_head(x2)
    
    print(f"Logits2: shape={logits2.shape}, min={logits2.min().item():.4f}, max={logits2.max().item():.4f}")
    print(f"Logits2 has nan: {torch.isnan(logits2).any().item()}")
    print(f"Logits2 has inf: {torch.isinf(logits2).any().item()}")
    
    loss3 = F.cross_entropy(logits2.view(-1, logits2.size(-1)), labels3.view(-1), ignore_index=-100)
    print(f"Loss3 (full 512, with ignore): {loss3.item()}")

print("\nAll tests passed!" if not torch.isnan(loss) and not torch.isnan(loss2) and not torch.isnan(loss3) else "\nNAN FOUND!")
