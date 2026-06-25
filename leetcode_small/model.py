#!/usr/bin/env python3
"""
leetcode_small/model.py — ~50M GPT model for LeetCode code generation.

Architecture (nanochat-inspired):
  - RoPE rotary embeddings (no learned position)
  - Grouped-Query Attention (GQA), 8 query heads, 2 KV heads
  - ReLU² activation in MLP
  - RMSNorm pre-normalization (no bias)
  - Untied embedding / lm_head

Config: vocab=512, d_model=576, n_layers=14, n_heads=8, n_kv=2, d_ff=2304
Params: ~49M
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x):
        variance = x.pow(2).mean(-1, keepdim=True)
        x = x * torch.rsqrt(variance + self.eps)
        return self.weight * x


def precompute_rotary(seq_len, head_dim, base=10000.0, device=None):
    """Precompute RoPE cos/sin tables."""
    theta = 1.0 / (base ** (torch.arange(0, head_dim, 2, device=device).float() / head_dim))
    pos = torch.arange(seq_len, device=device).float()
    freqs = torch.outer(pos, theta)
    cos = freqs.cos()[None, :, None, :]  # (1, seq_len, 1, head_dim//2)
    sin = freqs.sin()[None, :, None, :]
    return cos, sin


def apply_rotary(x, cos, sin):
    """Apply RoPE to x: (B, T, n_heads, head_dim)."""
    d = x.shape[3] // 2
    x1, x2 = x[..., :d], x[..., d:]
    y1 = x1 * cos[:, :x.size(1)] + x2 * sin[:, :x.size(1)]
    y2 = x1 * (-sin[:, :x.size(1)]) + x2 * cos[:, :x.size(1)]
    return torch.cat([y1, y2], 3)


class GQAAttention(nn.Module):
    """Grouped-Query Attention with RoPE and QK normalization."""

    def __init__(self, d_model, n_heads, n_kv_heads):
        super().__init__()
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.head_dim = d_model // n_heads
        self.n_rep = n_heads // n_kv_heads

        self.q_proj = nn.Linear(d_model, n_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(d_model, n_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(d_model, n_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)
        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)

    def forward(self, x, cos, sin):
        B, T, C = x.shape

        # Project
        q = self.q_proj(x).view(B, T, self.n_heads, self.head_dim)
        k = self.k_proj(x).view(B, T, self.n_kv_heads, self.head_dim)
        v = self.v_proj(x).view(B, T, self.n_kv_heads, self.head_dim)

        # RoPE
        q = apply_rotary(q, cos, sin)
        k = apply_rotary(k, cos, sin)

        # QK normalization
        q = self.q_norm(q)
        k = self.k_norm(k)

        # Expand KV heads for GQA
        k = k.unsqueeze(2).expand(-1, -1, self.n_rep, -1, -1).reshape(B, T, self.n_heads, self.head_dim)
        v = v.unsqueeze(2).expand(-1, -1, self.n_rep, -1, -1).reshape(B, T, self.n_heads, self.head_dim)

        # Attention: (B, n_heads, T, head_dim)
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(self.head_dim))

        # Causal mask
        mask = torch.triu(torch.ones(T, T, device=x.device, dtype=torch.bool), diagonal=1)
        att = att.masked_fill(mask[None, None, :, :], float('-inf'))
        att = F.softmax(att, dim=-1)

        y = (att @ v).transpose(1, 2).contiguous().view(B, T, C)
        return self.o_proj(y)


class MLP(nn.Module):
    """ReLU² MLP (faster than GELU, similar quality)."""

    def __init__(self, d_model, d_ff):
        super().__init__()
        self.w1 = nn.Linear(d_model, d_ff, bias=False)
        self.w2 = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x):
        return self.w2(F.relu(self.w1(x)).square())


class Block(nn.Module):
    def __init__(self, d_model, n_heads, n_kv_heads, d_ff, use_checkpoint=False):
        super().__init__()
        self.ln_1 = RMSNorm(d_model)
        self.attn = GQAAttention(d_model, n_heads, n_kv_heads)
        self.ln_2 = RMSNorm(d_model)
        self.mlp = MLP(d_model, d_ff)
        self.use_checkpoint = use_checkpoint

    def forward(self, x, cos, sin):
        if self.use_checkpoint and self.training:
            from torch.utils.checkpoint import checkpoint
            x = x + checkpoint(self.attn, self.ln_1(x), cos, sin, use_reentrant=False)
            x = x + checkpoint(self.mlp, self.ln_2(x), use_reentrant=False)
        else:
            x = x + self.attn(self.ln_1(x), cos, sin)
            x = x + self.mlp(self.ln_2(x))
        return x


class GPTConfig:
    def __init__(self, vocab_size=2048, n_positions=1024, n_embd=768,
                 n_layer=18, n_head=12, n_kv_head=4, n_inner=6144,
                 use_checkpoint=False):
        self.vocab_size = vocab_size
        self.n_positions = n_positions
        self.n_embd = n_embd
        self.n_layer = n_layer
        self.n_head = n_head
        self.n_kv_head = n_kv_head
        self.n_inner = n_inner
        self.use_checkpoint = use_checkpoint


class GPT(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config

        self.wte = nn.Embedding(config.vocab_size, config.n_embd)
        self.blocks = nn.ModuleList([
            Block(config.n_embd, config.n_head, config.n_kv_head, config.n_inner,
                  use_checkpoint=getattr(config, 'use_checkpoint', False))
            for _ in range(config.n_layer)
        ])
        self.ln_f = RMSNorm(config.n_embd)
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)

        # Precompute RoPE cache
        head_dim = config.n_embd // config.n_head
        cos, sin = precompute_rotary(config.n_positions, head_dim)
        self.register_buffer('cos', cos, persistent=False)
        self.register_buffer('sin', sin, persistent=False)

        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx, targets=None):
        B, T = idx.shape
        assert T <= self.config.n_positions, f"Seq {T} > max {self.config.n_positions}"

        h = self.wte(idx)
        for block in self.blocks:
            h = block(h, self.cos, self.sin)
        h = self.ln_f(h)
        logits = self.lm_head(h)

        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1),
                                   ignore_index=-1)
        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new=200, temp=0.7, top_k=50, eos_id=2):
        """Generate tokens autoregressively."""
        for _ in range(max_new):
            idx_cond = idx[:, -self.config.n_positions:]
            logits, _ = self.forward(idx_cond)
            logits = logits[:, -1, :] / temp
            if top_k > 0:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = float('-inf')
            probs = F.softmax(logits, dim=-1)
            next_token = torch.multinomial(probs, 1)
            idx = torch.cat([idx, next_token], dim=1)
            if eos_id is not None and (next_token == eos_id).all():
                break
        return idx

    def param_count(self):
        return sum(p.numel() for p in self.parameters())


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------

def make_model(vocab_size=2048, n_positions=1024, n_embd=768, n_layer=18,
               n_head=12, n_kv_head=4, n_inner=6144, use_relu2=False,
               use_checkpoint=False, device='cuda'):
    """Create a GPT model for LeetCode."""
    config = GPTConfig(
        vocab_size=vocab_size,
        n_positions=n_positions,
        n_embd=n_embd,
        n_layer=n_layer,
        n_head=n_head,
        n_kv_head=n_kv_head,
        n_inner=n_inner,
        use_checkpoint=use_checkpoint,
    )
    model = GPT(config).to(device)
    params = model.param_count()
    print(f"[model] {n_layer}L × {n_embd}D, {n_head}H/{n_kv_head}KV, "
          f"vocab={vocab_size}, params={params/1e6:.1f}M")
    return model, config


# ---------------------------------------------------------------------------
# Test
# ---------------------------------------------------------------------------
if __name__ == '__main__':
    model, config = make_model(device='cuda' if torch.cuda.is_available() else 'cpu')
    device = next(model.parameters()).device

    # Forward test
    x = torch.randint(0, 512, (4, 256), device=device)
    y = torch.randint(0, 512, (4, 256), device=device)
    logits, loss = model(x, targets=y)
    print(f"Forward: logits {logits.shape}, loss {loss.item():.4f}")

    # Generate test
    prompt = torch.randint(0, 512, (1, 10), device=device)
    gen = model.generate(prompt, max_new=50)
    print(f"Generate: {gen.shape}")

    # Backward test
    loss.backward()
    print(f"Backward: OK")
