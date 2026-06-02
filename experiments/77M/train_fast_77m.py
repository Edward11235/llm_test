#!/usr/bin/env python3
"""
Train 77M model from scratch with nanochat's 32768 tokenizer.
Combines ALL three speedups: small vocab + short seq + FP8.
~2-3× faster per step than the GPT-2 vocab version.
"""
import os, sys, json, math
os.environ["PYTORCH_ALLOC_CONF"] = "expandable_segments:True"
os.environ["PYTHONUNBUFFERED"] = "1"

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, IterableDataset
from datasets import load_dataset
from tqdm import tqdm

# ---------------------------------------------------------------------------
# Load nanochat's tokenizer (vocab 32768)
# ---------------------------------------------------------------------------
sys.path.insert(0, '/home/edward/Desktop/ternary_liquid_LLM_research/03_reference_implementations/nanochat')
from nanochat.tokenizer import get_tokenizer
tokenizer = get_tokenizer()
VOCAB = tokenizer.get_vocab_size()
print(f"Tokenier vocab: {VOCAB}")

# ---------------------------------------------------------------------------
# FP8 matmul
# ---------------------------------------------------------------------------
FP8_EPS = 1e-12
FP8_AVAILABLE = hasattr(torch, '_scaled_mm') and hasattr(torch, 'float8_e4m3fn')

class Float8Matmul(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight):
        ctx.save_for_backward(x, weight)
        fp8 = torch.float8_e4m3fn
        fpmax = torch.finfo(fp8).max
        amax_x = x.float().abs().max().double().clamp(min=FP8_EPS)
        sx = (fpmax / amax_x).float()
        amax_w = weight.float().abs().max().double().clamp(min=FP8_EPS)
        sw = (fpmax / amax_w).float()
        out = torch._scaled_mm(
            (x * sx).to(fp8), (weight * sw).to(fp8).T,
            scale_a=1.0/sx, scale_b=1.0/sw, bias=None, out_dtype=x.dtype
        )
        return out
    @staticmethod
    def backward(ctx, go):
        x, w = ctx.saved_tensors
        fp8 = torch.float8_e5m2
        fpmax = torch.finfo(fp8).max
        gof = go.float()
        amax_go = gof.abs().max().double().clamp(min=FP8_EPS)
        sg = (fpmax / amax_go).float()
        amax_x = x.float().abs().max().double().clamp(min=FP8_EPS)
        sx = (fpmax / amax_x).float()
        amax_w = w.float().abs().max().double().clamp(min=FP8_EPS)
        sw = (fpmax / amax_w).float()
        gw = torch._scaled_mm(
            (gof * sg).to(fp8), (x.float() * sx).to(fp8).T,
            scale_a=1.0/sg, scale_b=1.0/sx, bias=None, out_dtype=go.dtype
        )
        gx = torch._scaled_mm(
            (gof * sg).to(fp8), (w.float() * sw).to(fp8),
            scale_a=1.0/sg, scale_b=1.0/sw, bias=None, out_dtype=go.dtype
        )
        return gx, gw

# ---------------------------------------------------------------------------
class ModelConfig:
    vocab_size = VOCAB  # 32768
    n_positions = 512
    n_embd = 512
    n_layer = 8
    n_head = 8
    n_inner = 2048
    layer_norm_epsilon = 1e-5
    use_fp8 = FP8_AVAILABLE

class FP8Linear(nn.Linear):
    def forward(self, x):
        if ModelConfig.use_fp8 and min(x.size(0), x.size(-1)) >= 16:
            return Float8Matmul.apply(x, self.weight)
        return F.linear(x, self.weight)

class AttentionBlock(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.n_head = config.n_head
        self.n_embd = config.n_embd
        self.head_dim = config.n_embd // config.n_head
        self.c_attn = FP8Linear(config.n_embd, 3 * config.n_embd)
        self.c_proj = FP8Linear(config.n_embd, config.n_embd)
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
        self.c_fc = FP8Linear(config.n_embd, config.n_inner)
        self.c_proj = FP8Linear(config.n_inner, config.n_embd)
        self.act = nn.GELU(approximate='tanh')
        self.dropout = nn.Dropout(0.1)
    def forward(self, x):
        return x + self.dropout(self.c_proj(self.act(self.c_fc(self.ln_2(x)))))

class TransformerBlock(nn.Module):
    def __init__(self, config): super().__init__(); self.attn = AttentionBlock(config); self.mlp = MLPBlock(config)
    def forward(self, x): return self.mlp(self.attn(x))

class GPTModel(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.wte = nn.Embedding(config.vocab_size, config.n_embd)
        self.wpe = nn.Embedding(config.n_positions, config.n_embd)
        self.drop = nn.Dropout(0.1)
        self.blocks = nn.ModuleList([TransformerBlock(config) for _ in range(config.n_layer)])
        self.ln_f = nn.LayerNorm(config.n_embd, eps=config.layer_norm_epsilon)
        self.lm_head = FP8Linear(config.n_embd, config.vocab_size, bias=False)
        self.apply(self._init_weights)
    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            torch.nn.init.normal_(m.weight, 0.0, 0.02)
            if m.bias is not None: torch.nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            torch.nn.init.normal_(m.weight, 0.0, 0.02)
    def forward(self, input_ids, labels=None):
        B, T = input_ids.size()
        x = self.drop(self.wte(input_ids) + self.wpe(torch.arange(T, device=input_ids.device)))
        for b in self.blocks: x = b(x)
        x = self.ln_f(x)
        logits = self.lm_head(x)
        loss = None
        if labels is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), labels.view(-1), ignore_index=-100)
        return {"loss": loss, "logits": logits}

# ---------------------------------------------------------------------------
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Device: {device}\nGPU: {torch.cuda.get_device_name(0)}")

config = ModelConfig()
model = GPTModel(config).to(device)
model = torch.compile(model, dynamic=False)
model.train()
print(f"Model: {sum(p.numel() for p in model.parameters())/1e6:.1f}M params")
print(f"Config: seq_len={config.n_positions}, vocab={config.vocab_size}, fp8={config.use_fp8}")

# ---------------------------------------------------------------------------
# Pretraining data - use nanochat's dataloader for efficient streaming
# ---------------------------------------------------------------------------
from nanochat.dataloader import tokenizing_distributed_data_loader_bos_bestfit
print("\nSetting up dataloader...")

# We need a batch_size-compatible loader
# For simplicity, use nanochat's existing data pipeline
x, y, _ = next(tokenizing_distributed_data_loader_bos_bestfit(
    tokenizer, batch_size=32, sequence_length=512, split="train", device=device
))
print(f"Data shape: {x.shape}, batch_size={x.size(0)}, seq_len={x.size(1)}")

# ---------------------------------------------------------------------------
SAVE_DIR = "/home/edward/Desktop/ternary_liquid_LLM_research/50M_parameter_LLM_training/sft"
os.makedirs(SAVE_DIR, exist_ok=True)

BATCH_TOKENS = 32 * 512  # 16,384 tokens per micro-batch
TOTAL_BATCH = 262144     # 256K tokens per step
GRAD_ACCUM = TOTAL_BATCH // BATCH_TOKENS
LR = 3e-4
NUM_STEPS = 10000
WARMUP = 1000

optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.1)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=NUM_STEPS, eta_min=LR * 0.1)

print(f"\nPretraining: batch={BATCH_TOKENS:,} tokens/step, {GRAD_ACCUM} grad accum, {NUM_STEPS} steps")
print(f"Total tokens: {TOTAL_BATCH * NUM_STEPS / 1e9:.1f}B")

loader = tokenizing_distributed_data_loader_bos_bestfit(
    tokenizer, batch_size=32, sequence_length=512, split="train", device=device
)

step = 0
optimizer.zero_grad()
pbar = tqdm(total=NUM_STEPS, desc="Pretrain")

while step < NUM_STEPS:
    x, y, _ = next(loader)
    x, y = x.to(device), y.to(device)
    outputs = model(x, labels=y)
    loss = outputs["loss"] / GRAD_ACCUM
    loss.backward()
    
    if (step + 1) % GRAD_ACCUM == 0:
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad()
        pbar.update(1)
        pbar.set_postfix({'loss': f'{loss.item() * GRAD_ACCUM:.4f}'})
        
        eff = step // GRAD_ACCUM
        if eff > 0 and eff % 2000 == 0:
            sp = os.path.join(SAVE_DIR, f'pretrain_step_{eff}.pt')
            torch.save({'step': eff, 'model_state_dict': model.state_dict()}, sp)
            print(f"\nSaved {sp}")
    
    step += 1

pbar.close()
torch.save({'model_state_dict': model.state_dict()}, os.path.join(SAVE_DIR, 'pretrain_final.pt'))
print(f"\nDone!")
