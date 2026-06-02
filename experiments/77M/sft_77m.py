#!/usr/bin/env python3
"""
SFT for our 77M GPT-2 model.
Features: seq_len=512, FP8 training, compile.
"""
import os, sys, json, math, time
os.environ["PYTORCH_ALLOC_CONF"] = "expandable_segments:True"
os.environ["PYTHONUNBUFFERED"] = "1"

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, IterableDataset
from datasets import load_dataset
from tqdm import tqdm
from transformers import GPT2Tokenizer

# ---------------------------------------------------------------------------
# Model — pure BF16, no FP8 complexity
# ---------------------------------------------------------------------------
class ModelConfig:
    vocab_size = 50257
    n_positions = 1024
    n_embd = 512
    n_layer = 8
    n_head = 8
    n_inner = 2048
    layer_norm_epsilon = 1e-5

class AttentionBlock(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.n_head = config.n_head
        self.n_embd = config.n_embd
        self.head_dim = config.n_embd // config.n_head
        self.c_attn = nn.Linear(config.n_embd, 3 * config.n_embd)
        self.c_proj = nn.Linear(config.n_embd, config.n_embd)
        self.ln_1 = nn.LayerNorm(config.n_embd, eps=config.layer_norm_epsilon)
        self.attn_dropout = nn.Dropout(0.1)
        self.resid_dropout = nn.Dropout(0.1)
        self.register_buffer("mask", torch.tril(torch.ones(config.n_positions, config.n_positions)).view(1, 1, config.n_positions, config.n_positions))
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
        return x + self.resid_dropout(self.c_proj(y))

class MLPBlock(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.ln_2 = nn.LayerNorm(config.n_embd, eps=config.layer_norm_epsilon)
        self.c_fc = nn.Linear(config.n_embd, config.n_inner)
        self.c_proj = nn.Linear(config.n_inner, config.n_embd)
        self.act = nn.GELU(approximate='tanh')
        self.dropout = nn.Dropout(0.1)
    def forward(self, x):
        return x + self.dropout(self.c_proj(self.act(self.c_fc(self.ln_2(x)))))

class TransformerBlock(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.attn = AttentionBlock(config)
        self.mlp = MLPBlock(config)
    def forward(self, x):
        return self.mlp(self.attn(x))

class GPTModel(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.wte = nn.Embedding(config.vocab_size, config.n_embd)
        self.wpe = nn.Embedding(config.n_positions, config.n_embd)
        self.drop = nn.Dropout(0.1)
        self.blocks = nn.ModuleList([TransformerBlock(config) for _ in range(config.n_layer)])
        self.ln_f = nn.LayerNorm(config.n_embd, eps=config.layer_norm_epsilon)
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
    def forward(self, input_ids, labels=None):
        B, T = input_ids.size()
        tok_emb = self.wte(input_ids)
        pos = torch.arange(0, T, dtype=torch.long, device=input_ids.device)
        pos_emb = self.wpe(pos)
        x = self.drop(tok_emb + pos_emb)
        for block in self.blocks:
            x = block(x)
        x = self.ln_f(x)
        logits = self.lm_head(x)
        loss = None
        if labels is not None:
            # Shift: position t predicts tokens[t+1]
            shift_logits = logits[:, :-1, :].contiguous()
            shift_labels = labels[:, 1:].contiguous()
            loss = F.cross_entropy(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1),
                ignore_index=-100
            )
        return {"loss": loss, "logits": logits}
    def generate(self, input_ids, max_new=200, temp=0.7, top_k=50, eos_id=None):
        for _ in range(max_new):
            logits = self.forward(input_ids[:, -self.config.n_positions:])["logits"]
            logit = logits[:, -1, :] / temp
            if top_k > 0:
                v, _ = torch.topk(logit, min(top_k, logit.size(-1)))
                logit[logit < v[:, [-1]]] = float('-inf')
            tok = torch.multinomial(F.softmax(logit, dim=-1), 1)
            input_ids = torch.cat([input_ids, tok], dim=1)
            if eos_id is not None and tok.item() == eos_id:
                break
        return input_ids

# ---------------------------------------------------------------------------
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Device: {device}\nGPU: {torch.cuda.get_device_name(0)}")

CKPT_PATH = "/home/edward/Desktop/ternary_liquid_LLM_research/50M_parameter_LLM_training/original/final_model_bf16.pt"
SAVE_DIR = "/home/edward/Desktop/ternary_liquid_LLM_research/50M_parameter_LLM_training/sft"
os.makedirs(SAVE_DIR, exist_ok=True)

print(f"Config: seq_len=512, compile=True")

# Load model
print("\nLoading 77M pretrained model...")
config = ModelConfig()
model = GPTModel(config).to(device)
ckpt = torch.load(CKPT_PATH, map_location=device)
sd = ckpt['model_state_dict'] if 'model_state_dict' in ckpt else ckpt
sd = {k.replace('_orig_mod.', ''): v for k, v in sd.items()}
model.load_state_dict(sd, strict=False)
model = torch.compile(model, dynamic=False)
model.train()
print(f"Loaded! {sum(p.numel() for p in model.parameters())/1e6:.1f}M params")

# Tokenizer
tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
tokenizer.pad_token = tokenizer.eos_token
print(f"Vocab: {tokenizer.vocab_size}")

# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
ASST_TAG = "<|assistant|>"
END_TAG = "<|assistant_end|>"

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
    
    # Find response positions using text-level markers, not token-level search
    # Everything between "Assistant:" and "<|assistant_end|>" is a response
    asst_marker = "Assistant:"
    end_marker = END_TAG
    
    # Encode the markers to find their approximate positions in token space
    asst_tokens = tokenizer.encode(asst_marker, add_special_tokens=False)
    end_tokens = tokenizer.encode(end_marker, add_special_tokens=False)
    
    i = 0
    in_asst = False
    while i < len(tokens):
        # Check for assistant marker start
        if not in_asst and i + len(asst_tokens) <= len(tokens):
            if tokens[i:i+len(asst_tokens)] == asst_tokens:
                in_asst = True
                # Mark the assistant tag tokens too
                for j in range(len(asst_tokens)):
                    labels[i+j] = tokens[i+j]
                i += len(asst_tokens)
                continue
        # Check for end marker
        if in_asst and i + len(end_tokens) <= len(tokens):
            if tokens[i:i+len(end_tokens)] == end_tokens:
                in_asst = False
                for j in range(len(end_tokens)):
                    labels[i+j] = tokens[i+j]
                i += len(end_tokens)
                continue
        if in_asst:
            labels[i] = tokens[i]
        i += 1
    
    return torch.tensor(tokens, dtype=torch.long), torch.tensor(labels, dtype=torch.long)

class SFTDataset(IterableDataset):
    def __init__(self, split="train", max_len=512):
        self.max_len = max_len
        print(f"Loading SmolTalk ({split})...")
        self.data = load_dataset("HuggingFaceTB/smol-smoltalk", split=split, streaming=True)
        self.identity = []
        ident_path = os.path.expanduser("~/.cache/nanochat/identity_conversations.jsonl")
        if os.path.exists(ident_path):
            with open(ident_path) as f:
                self.identity = [json.loads(l) for l in f]
            print(f"Identity: {len(self.identity)} convos")
    def __iter__(self):
        for ex in self.data:
            msgs = ex["messages"]
            result = format_and_tokenize(msgs, self.max_len)
            if result is not None:
                for _ in range(3):
                    yield result
        for _ in range(5):
            for ex in self.identity:
                msgs = ex if isinstance(ex, list) else ex.get("messages", [])
                result = format_and_tokenize(msgs, self.max_len)
                if result is not None:
                    yield result

def collate_fn(batch):
    """Pad all sequences to exactly max_len (512) for torch.compile stability."""
    max_len = 512  # Fixed! No per-batch dynamic padding
    pad_id = tokenizer.eos_token_id
    pt = torch.full((len(batch), max_len), pad_id, dtype=torch.long)
    pl = torch.full((len(batch), max_len), -100, dtype=torch.long)
    for i, (t, l) in enumerate(batch):
        length = min(len(t), max_len)
        pt[i, :length] = t[:length]
        pl[i, :length] = l[:length]
    return pt, pl

# ---------------------------------------------------------------------------
BATCH_SIZE = 8
GRAD_ACCUM = 4
LR = 3e-5
NUM_STEPS = 50000             # 10x more training               # Fewer steps with smaller seq
WARMUP = 200

optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)

def get_lr(step):
    if step < WARMUP:
        return LR * (step + 1) / WARMUP
    p = (step - WARMUP) / max(NUM_STEPS - WARMUP, 1)
    return LR * 0.5 * (1 + math.cos(math.pi * min(p, 1.0)))

dataset = SFTDataset(split="train", max_len=512)
loader = DataLoader(dataset, batch_size=BATCH_SIZE, collate_fn=collate_fn, num_workers=0)

print(f"\nSFT: batch={BATCH_SIZE}, grad_accum={GRAD_ACCUM}, steps={NUM_STEPS}, seq_len=512")
model.train()
pbar = tqdm(total=NUM_STEPS, desc="SFT")
step = 0
optimizer.zero_grad()
data_iter = iter(loader)

while step < NUM_STEPS:
    try:
        tokens, labels = next(data_iter)
    except StopIteration:
        data_iter = iter(loader)
        continue
    tokens, labels = tokens.to(device), labels.to(device)
    outputs = model(tokens, labels=labels)
    loss = outputs["loss"] / GRAD_ACCUM
    loss.backward()
    if (step + 1) % GRAD_ACCUM == 0:
        eff = step // GRAD_ACCUM
        for g in optimizer.param_groups:
            g['lr'] = get_lr(eff)
        optimizer.step()
        optimizer.zero_grad()
        pbar.update(1)
        pbar.set_postfix({'loss': f'{loss.item() * GRAD_ACCUM:.4f}'})
        if eff > 0 and eff % 2000 == 0:
            sp = os.path.join(SAVE_DIR, f'sft_step_{eff}.pt')
            torch.save({'step': eff, 'model_state_dict': model.state_dict()}, sp)
            print(f"\nSaved {sp}")
    step += 1

pbar.close()
torch.save({'model_state_dict': model.state_dict()}, os.path.join(SAVE_DIR, 'sft_final.pt'))
print(f"\nDone! Model -> {SAVE_DIR}/sft_final.pt")
