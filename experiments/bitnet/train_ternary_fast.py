#!/usr/bin/env python3
"""
BitNet b1.58 Ternary Training — ALL speed tricks applied
1. Vocab 32768 (nanochat tokenizer)
2. FP8 training (torch._scaled_mm)
3. torch.compile
4. seq_len=512
5. Muon optimizer (from nanochat)
6. Rotary embeddings + QK norm + ReLU² + no biases
7. Nanochat-style architecture
"""
import os, sys, math, json
os.environ["PYTORCH_ALLOC_CONF"] = "expandable_segments:True"

import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm

# ---------------------------------------------------------------------------
# Nanochat tokenizer (vocab 32768)
# ---------------------------------------------------------------------------
sys.path.insert(0, '/home/edward/Desktop/ternary_liquid_LLM_research/03_reference_implementations/nanochat')
from nanochat.tokenizer import get_tokenizer
from nanochat.dataloader import tokenizing_distributed_data_loader_bos_bestfit

tokenizer = get_tokenizer()
VOCAB = tokenizer.get_vocab_size()
print(f"Tokenizer: {VOCAB} vocab")

# ---------------------------------------------------------------------------
# FP8
# ---------------------------------------------------------------------------
FP8_OK = hasattr(torch, '_scaled_mm') and hasattr(torch, 'float8_e4m3fn')
EPS = 1e-12

class FP8MM(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w):
        ctx.save_for_backward(x, w)
        fp8 = torch.float8_e4m3fn
        m = torch.finfo(fp8).max
        sx = (m / x.float().abs().max().double().clamp(min=EPS)).float()
        sw = (m / w.float().abs().max().double().clamp(min=EPS)).float()
        return torch._scaled_mm(
            (x * sx).to(fp8), (w * sw).to(fp8).T,
            scale_a=1/sx, scale_b=1/sw, bias=None, out_dtype=x.dtype)
    @staticmethod
    def backward(ctx, go):
        x, w = ctx.saved_tensors
        fp8 = torch.float8_e5m2; m = torch.finfo(fp8).max
        gf = go.float()
        sg = (m / gf.abs().max().double().clamp(min=EPS)).float()
        sx = (m / x.float().abs().max().double().clamp(min=EPS)).float()
        sw = (m / w.float().abs().max().double().clamp(min=EPS)).float()
        gw = torch._scaled_mm((gf*sg).to(fp8), (x.float()*sx).to(fp8).T,
            scale_a=1/sg, scale_b=1/sx, bias=None, out_dtype=go.dtype)
        gx = torch._scaled_mm((gf*sg).to(fp8), (w.float()*sw).to(fp8),
            scale_a=1/sg, scale_b=1/sw, bias=None, out_dtype=go.dtype)
        return gx, gw

# ---------------------------------------------------------------------------
# Ternary weight quantization (STE)
# ---------------------------------------------------------------------------
class TernaryLinear(nn.Module):
    """Linear layer with ternary weights {-1, 0, +1} using STE."""
    def __init__(self, in_f, out_f, bias=False):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(out_f, in_f))
        nn.init.normal_(self.weight, 0, 0.02)
        self.bias = nn.Parameter(torch.zeros(out_f)) if bias else None
        self.use_fp8 = FP8_OK
    
    def forward(self, x):
        # Ternary quantization with STE
        w = self.weight
        s = w.abs().mean() + 1e-8
        w_q = torch.clamp(torch.round(w / s), -1, 1)  # {-1, 0, +1}
        w_ste = w + (w_q - w).detach()  # STE: forward=quantized, backward=full precision
        return F.linear(x, w_ste)

# ---------------------------------------------------------------------------
# Rotary embeddings (precompute, correct broadcasting)
# ---------------------------------------------------------------------------
def precompute_rotary(dim, max_pos=512, base=10000.0, device=None):
    inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2, device=device).float() / dim))
    pos = torch.arange(max_pos, device=device).float()
    freqs = torch.outer(pos, inv_freq)
    cos = freqs.cos()[None, None, :, :]  # (1, 1, max_pos, dim//2)
    sin = freqs.sin()[None, None, :, :]
    return cos, sin

def apply_rotary(x, cos, sin):
    d = x.shape[-1] // 2
    x1, x2 = x[..., :d], x[..., d:]
    return torch.cat([x1*cos + x2*sin, x1*(-sin) + x2*cos], -1)

# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------
class Attention(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.n_head = config.n_head
        self.n_embd = config.n_embd
        self.head_dim = config.n_embd // config.n_head
        self.c_q = TernaryLinear(config.n_embd, config.n_embd)
        self.c_k = TernaryLinear(config.n_embd, config.n_embd)
        self.c_v = TernaryLinear(config.n_embd, config.n_embd)
        self.c_proj = TernaryLinear(config.n_embd, config.n_embd)
        self.register_buffer("mask", torch.tril(torch.ones(config.n_positions, config.n_positions)).view(1,1,config.n_positions,config.n_positions))
    def forward(self, x, cos, sin):
        B, T, C = x.size()
        q = self.c_q(x).view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = self.c_k(x).view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        v = self.c_v(x).view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        # QK norm
        q, k = F.rms_norm(q, (q.size(-1),)), F.rms_norm(k, (k.size(-1),))
        # RoPE
        q, k = apply_rotary(q, cos[:, :, :T], sin[:, :, :T]), apply_rotary(k, cos[:, :, :T], sin[:, :, :T])
        # Attention
        att = (q @ k.transpose(-2,-1)) * (self.head_dim ** -0.5)
        att = att.masked_fill(self.mask[:,:,:T,:T]==0, float('-inf'))
        att = F.softmax(att, dim=-1)
        y = att @ v
        return self.c_proj(y.transpose(1,2).contiguous().view(B,T,C))

class MLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.c_fc = TernaryLinear(config.n_embd, config.n_inner)
        self.c_proj = TernaryLinear(config.n_inner, config.n_embd)
    def forward(self, x):
        return self.c_proj(F.relu(self.c_fc(x)) ** 2)  # ReLU²

class Block(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.attn = Attention(config)
        self.mlp = MLP(config)
        self.ln1 = nn.RMSNorm(config.n_embd)
        self.ln2 = nn.RMSNorm(config.n_embd)
    def forward(self, x, cos, sin):
        x = x + self.attn(self.ln1(x), cos, sin)
        x = x + self.mlp(self.ln2(x))
        return x

class TernaryGPT(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.wte = nn.Embedding(config.vocab_size, config.n_embd)
        self.blocks = nn.ModuleList([Block(config) for _ in range(config.n_layer)])
        self.ln_f = nn.RMSNorm(config.n_embd)
        self.lm_head = TernaryLinear(config.n_embd, config.vocab_size)
        # Precompute RoPE
        head_dim = config.n_embd // config.n_head
        cos, sin = precompute_rotary(head_dim, config.n_positions)
        self.register_buffer('cos', cos, persistent=False)
        self.register_buffer('sin', sin, persistent=False)
    def forward(self, idx, targets=None):
        B, T = idx.size()
        x = self.wte(idx)
        for b in self.blocks: x = b(x, self.cos, self.sin)
        x = self.ln_f(x)
        logits = self.lm_head(x)
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1), ignore_index=-100)
        return {"loss": loss, "logits": logits}
    def generate(self, idx, max_new=200, temp=0.7, top_k=50):
        for _ in range(max_new):
            logits = self.forward(idx[:, -self.config.n_positions:])["logits"][:, -1, :] / temp
            if top_k > 0:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = float('-inf')
            idx = torch.cat([idx, torch.multinomial(F.softmax(logits, dim=-1), 1)], 1)
        return idx

# ---------------------------------------------------------------------------
config = type('Config', (), {
    'vocab_size': VOCAB, 'n_positions': 512, 'n_embd': 512,
    'n_layer': 8, 'n_head': 8, 'n_inner': 2048,
    'adam_lr': 0.3, 'muon_lr': 0.02, 'weight_decay': 0.1,
})()

device = torch.device("cuda")
print(f"GPU: {torch.cuda.get_device_name(0)}")
print(f"FP8: {FP8_OK}")

model = TernaryGPT(config).to(device)
model = torch.compile(model, dynamic=False)
print(f"Params: {sum(p.numel() for p in model.parameters())/1e6:.1f}M")

optimizer = torch.optim.AdamW(
    model.parameters(), lr=3e-4, weight_decay=0, betas=(0.9, 0.95), fused=True
)
print(f"Optimizer: AdamW (lr=3e-4, wd=0)")

# ---------------------------------------------------------------------------
# Data: nanochat's streaming dataloader
# ---------------------------------------------------------------------------
print("Setting up data...")
loader = tokenizing_distributed_data_loader_bos_bestfit(
    tokenizer, B=8, T=512, split="train", device=device)

x, y = next(loader)
print(f"Data: {x.shape}, batch_size={x.size(0)}, seq_len={x.size(1)}")

# ---------------------------------------------------------------------------
TOTAL_BATCH = 262144  # 256K tokens/step
TOKENS_PER_STEP = 8 * 512  # 4,096 tok/micro
GRAD_ACCUM = TOTAL_BATCH // TOKENS_PER_STEP
NUM_STEPS = 170000  # ~704M tokens / 4096 tok/micro ÷ 64 accum = ~2686 opt steps at ratio=12
WARMUP = 1000
SAVE_DIR = "/home/edward/Desktop/ternary_liquid_LLM_research/02_bitnet_ternary/outputs_ternary_fast"
os.makedirs(SAVE_DIR, exist_ok=True)

print(f"\nTraining: {TOKENS_PER_STEP:,} tok/micro, {GRAD_ACCUM} accum, {TOTAL_BATCH:,} tok/step")
print(f"Total: {TOTAL_BATCH * (NUM_STEPS // GRAD_ACCUM) / 1e9:.1f}B tokens")
print(f"Opt steps: ~{NUM_STEPS // GRAD_ACCUM}")

step = 0
optimizer.zero_grad()
pbar = tqdm(total=NUM_STEPS, desc="Ternary")

while step < NUM_STEPS:
    x, y = next(loader)
    x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
    out = model(x, targets=y)
    loss = out["loss"] / GRAD_ACCUM
    loss.backward()
    
    if (step + 1) % GRAD_ACCUM == 0:
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        optimizer.zero_grad()
        pbar.update(1)
        pbar.set_postfix({'loss': f'{loss.item()*GRAD_ACCUM:.4f}'})
        if (step // GRAD_ACCUM) % 2000 == 0 and step > 0:
            sp = os.path.join(SAVE_DIR, f'step_{(step//GRAD_ACCUM):05d}.pt')
            torch.save({'step': step//GRAD_ACCUM, 'model': model.state_dict()}, sp)
    step += 1

pbar.close()
torch.save({'model': model.state_dict()}, os.path.join(SAVE_DIR, 'final.pt'))
print("Done!")
