#!/usr/bin/env python3
"""Chat with SFT'd 85M model"""
import os, sys, json, math, torch
import torch.nn as nn
import torch.nn.functional as F

# Same model definition as sft_85m.py
class ModelConfig:
    vocab_size = 50257
    n_positions = 1024
    n_embd = 512
    n_layer = 8
    n_head = 8
    n_inner = 2048
    activation_function = "gelu_new"
    resid_pdrop = 0.1
    embd_pdrop = 0.1
    attn_pdrop = 0.1
    layer_norm_epsilon = 1e-5
    initializer_range = 0.02
    use_nf4 = False

class QuantizedLinear(nn.Linear):
    def __init__(self, in_features, out_features, bias=True, use_nf4=False):
        super().__init__(in_features, out_features, bias=bias)

class AttentionBlock(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.n_head = config.n_head
        self.n_embd = config.n_embd
        self.head_dim = config.n_embd // config.n_head
        self.c_attn = QuantizedLinear(config.n_embd, 3 * config.n_embd)
        self.c_proj = QuantizedLinear(config.n_embd, config.n_embd)
        self.ln_1 = nn.LayerNorm(config.n_embd, eps=config.layer_norm_epsilon)
        self.attn_dropout = nn.Dropout(config.attn_pdrop)
        self.resid_dropout = nn.Dropout(config.resid_pdrop)
        self.register_buffer("mask", torch.tril(torch.ones(config.n_positions, config.n_positions))
                             .view(1, 1, config.n_positions, config.n_positions))

    def forward(self, x):
        B, T, C = x.size()
        h = self.ln_1(x)
        qkv = self.c_attn(h)
        q, k, v = qkv.split(self.n_embd, dim=2)
        q = q.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(k.size(-1)))
        att = att.masked_fill(self.mask[:, :, :T, :T] == 0, float('-inf'))
        att = F.softmax(att, dim=-1)
        att = self.attn_dropout(att)
        y = att @ v
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        y = self.resid_dropout(self.c_proj(y))
        return x + y

class MLPBlock(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.ln_2 = nn.LayerNorm(config.n_embd, eps=config.layer_norm_epsilon)
        self.c_fc = QuantizedLinear(config.n_embd, config.n_inner)
        self.c_proj = QuantizedLinear(config.n_inner, config.n_embd)
        self.act = nn.GELU(approximate='tanh')
        self.dropout = nn.Dropout(config.resid_pdrop)

    def forward(self, x):
        return x + self.dropout(self.c_proj(self.act(self.c_fc(self.ln_2(x)))))

class TransformerBlock(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.attn = AttentionBlock(config)
        self.mlp = MLPBlock(config)

    def forward(self, x):
        x = self.attn(x)
        x = self.mlp(x)
        return x

class GPTModel(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.wte = nn.Embedding(config.vocab_size, config.n_embd)
        self.wpe = nn.Embedding(config.n_positions, config.n_embd)
        self.drop = nn.Dropout(config.embd_pdrop)
        self.blocks = nn.ModuleList([TransformerBlock(config) for _ in range(config.n_layer)])
        self.ln_f = nn.LayerNorm(config.n_embd, eps=config.layer_norm_epsilon)
        self.lm_head = QuantizedLinear(config.n_embd, config.vocab_size, bias=False)
        
    def forward(self, input_ids):
        B, T = input_ids.size()
        tok_emb = self.wte(input_ids)
        pos = torch.arange(0, T, dtype=torch.long, device=input_ids.device)
        pos_emb = self.wpe(pos)
        x = self.drop(tok_emb + pos_emb)
        for block in self.blocks:
            x = block(x)
        x = self.ln_f(x)
        logits = self.lm_head(x)
        return logits
    
    def generate(self, input_ids, max_new=200, temp=0.7, top_k=50, eos_id=None):
        for _ in range(max_new):
            logits = self.forward(input_ids[:, -self.config.n_positions:])
            logit = logits[:, -1, :] / temp
            if top_k > 0:
                v, _ = torch.topk(logit, min(top_k, logit.size(-1)))
                logit[logit < v[:, [-1]]] = float('-inf')
            probs = F.softmax(logit, dim=-1)
            tok = torch.multinomial(probs, num_samples=1)
            input_ids = torch.cat([input_ids, tok], dim=1)
            if eos_id is not None and tok.item() == eos_id:
                break
        return input_ids

# Load
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Loading on {device}...")

BASE = "/home/edward/Desktop/ternary_liquid_LLM_research/50M_parameter_LLM_training"

# Check args for which model to load
import sys
mode = "sft"
if len(sys.argv) > 1 and sys.argv[1] == "--original":
    mode = "original"
    # Remove the flag from args
    sys.argv = [sys.argv[0]] + sys.argv[2:]

if mode == "original":
    CKPT = BASE + "/original/final_model_bf16.pt"
    print("Loading ORIGINAL model (no SFT)")
else:
    CKPT = BASE + "/sft/sft_final.pt"
    if not os.path.exists(CKPT):
        CKPT = BASE + "/sft/sft_step_8000.pt"
    if not os.path.exists(CKPT):
        CKPT = BASE + "/sft/sft_step_6000.pt"
    if not os.path.exists(CKPT):
        CKPT = BASE + "/sft/sft_step_4000.pt"
    if not os.path.exists(CKPT):
        CKPT = BASE + "/sft/sft_step_2000.pt"
    if not os.path.exists(CKPT):
        print("No SFT checkpoint found!")
        CKPT = BASE + "/original/final_model_bf16.pt"
        mode = "original"
    print("Loading SFT model")

config = ModelConfig()
model = GPTModel(config).to(device)

ckpt = torch.load(CKPT, map_location=device, weights_only=True)
sd = ckpt['model_state_dict'] if 'model_state_dict' in ckpt else ckpt
sd = {k.replace('_orig_mod.', ''): v for k, v in sd.items()}
model.load_state_dict(sd, strict=False)
model.config = config
print(f"Loaded! {sum(p.numel() for p in model.parameters())/1e6:.1f}M params")

from transformers import GPT2Tokenizer
tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
tokenizer.pad_token = tokenizer.eos_token

USER_TOKEN = "User:"
ASST_TOKEN = "\nAssistant:"
END_TOKEN = "<|assistant_end|>"

if len(sys.argv) > 1:
    prompt = " ".join(sys.argv[1:])
    text = f"{USER_TOKEN}\n{prompt}\n{ASST_TOKEN}\n"
    tokens = tokenizer.encode(text, return_tensors="pt").to(device)
    out = model.generate(tokens, max_new=128, temp=0.7, top_k=50)
    print(tokenizer.decode(out[0]))
else:
    print("Interactive mode. Type 'quit' to exit.\n")
    history = ""
    while True:
        prompt = input("\nUser: ")
        if prompt.lower() in ("quit", "exit"):
            break
        history += f"{USER_TOKEN}\n{prompt}\n{ASST_TOKEN}\n"
        tokens = tokenizer.encode(history[-1500:], return_tensors="pt").to(device)
        out = model.generate(tokens, max_new=128, temp=0.7, top_k=50,
                            eos_id=tokenizer.encode(END_TOKEN, add_special_tokens=False)[0] if tokenizer.encode(END_TOKEN, add_special_tokens=False) else None)
        response = tokenizer.decode(out[0][len(tokens[0]):], skip_special_tokens=True)
        if END_TOKEN in response:
            response = response[:response.index(END_TOKEN)]
        print(f"\nAssistant: {response}")
        history += f"{response}\n{END_TOKEN}\n"
