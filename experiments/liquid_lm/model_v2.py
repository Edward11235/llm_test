"""
LiquidLM v2 — Liquid Feed-Forward Language Model
=================================================
Uses CfC-inspired ODE gating as a per-token activation function.
Each neuron has its OWN learned time constant that depends on the input.

This is fully parallelizable (no recurrence), compatible with nanochat's pipeline,
and genuinely different from standard activations like ReLU/GELU/SwiGLU.

Architecture per layer:
    Attention: GQA with RoPE (for token mixing)
    LiquidFF:  ODE-inspired gating (for per-token processing)

LiquidFF core formula (from CfC paper, Hasani et al. 2022):
    τ = sigmoid(W_τ(x))           ← learned time constant per neuron
    gate = 1 - exp(-1/τ)          ← how much new info to blend
    h = gate * tanh(W_h(x))       ← liquid-gated nonlinearity
"""

import math, torch, torch.nn as nn, torch.nn.functional as F

# ---------------------------------------------------------------------------
# Nanochat compat: Linear with dtype casting
# ---------------------------------------------------------------------------
class Linear(nn.Linear):
    def forward(self, x):
        return F.linear(x, self.weight.to(dtype=x.dtype))

def norm(x):
    return F.rms_norm(x, (x.size(-1),))

# ---------------------------------------------------------------------------
# Liquid Feed-Forward Block
# ---------------------------------------------------------------------------
class LiquidFF(nn.Module):
    """
    Liquid Feed-Forward: ODE-inspired gating as per-token activation.
    
    Unlike standard MLP (ReLU/GELU/SwiGLU), LiquidFF gives each 
    neuron an input-dependent time constant from liquid networks.
    """
    
    def __init__(self, n_embd, expansion=4):
        super().__init__()
        # Hidden projection
        self.W_h = Linear(n_embd, expansion * n_embd, bias=False)
        # Liquid time constant gate
        self.W_tau = Linear(n_embd, expansion * n_embd, bias=False)
        # Output projection
        self.W_out = Linear(expansion * n_embd, n_embd, bias=False)
    
    def forward(self, x):
        # x: (B, T, C)
        h = self.W_h(x)                         # (B, T, E*C)
        
        # Liquid time constant: each neuron gets its own τ ∈ (0, 1)
        tau = torch.sigmoid(self.W_tau(x))      # (B, T, E*C)
        
        # ODE-inspired blending gate
        # From CfC: h(t+Δt) = gate * tanh(h) where gate = 1 - exp(-1/τ)
        # Small τ → gate → 1 (fast dynamics, full nonlinearity)
        # Large τ → gate → 0 (slow dynamics, identity)
        gate = 1 - torch.exp(-1.0 / (tau + 1e-6))
        
        # Liquid nonlinearity
        h = gate * torch.tanh(h)
        
        return self.W_out(h)


# ---------------------------------------------------------------------------
# Attention (from nanochat)
# ---------------------------------------------------------------------------
class CausalSelfAttention(nn.Module):
    def __init__(self, n_embd, n_head, n_kv_head):
        super().__init__()
        self.n_head = n_head
        self.n_kv_head = n_kv_head
        self.head_dim = n_embd // n_head
        assert n_embd % n_head == 0
        assert n_kv_head <= n_head and n_head % n_kv_head == 0
        
        self.c_q = Linear(n_embd, n_head * self.head_dim, bias=False)
        self.c_k = Linear(n_embd, n_kv_head * self.head_dim, bias=False)
        self.c_v = Linear(n_embd, n_kv_head * self.head_dim, bias=False)
        self.c_proj = Linear(n_embd, n_embd, bias=False)
    
    def forward(self, x, cos, sin):
        B, T, C = x.shape
        q = self.c_q(x).view(B, T, self.n_head, self.head_dim)
        k = self.c_k(x).view(B, T, self.n_kv_head, self.head_dim)
        v = self.c_v(x).view(B, T, self.n_kv_head, self.head_dim)
        
        # RoPE
        q, k = apply_rotary(q, cos[:, :T], sin[:, :T]), apply_rotary(k, cos[:, :T], sin[:, :T])
        q, k = norm(q), norm(k)
        
        # GQA: expand KV heads
        n_rep = self.n_head // self.n_kv_head
        k = k[:, :, None, :, :].expand(-1, -1, n_rep, -1, -1).reshape(B, T, self.n_head, self.head_dim)
        v = v[:, :, None, :, :].expand(-1, -1, n_rep, -1, -1).reshape(B, T, self.n_head, self.head_dim)
        
        # Causal attention
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(self.head_dim))
        mask = torch.triu(torch.full((T, T), float('-inf'), device=x.device), diagonal=1)
        att = att + mask[None, None, :, :]
        att = F.softmax(att, dim=-1)
        y = (att @ v).transpose(1, 2).contiguous().view(B, T, C)
        return self.c_proj(y)


def apply_rotary(x, cos, sin):
    d = x.shape[-1] // 2
    x1, x2 = x[..., :d], x[..., d:]
    return torch.cat([x1 * cos + x2 * sin, x1 * (-sin) + x2 * cos], -1)


def precompute_rotary(seq_len, head_dim, base=10000.0):
    theta = 1.0 / (base ** (torch.arange(0, head_dim, 2).float() / head_dim))
    pos = torch.arange(seq_len).float()
    freqs = torch.outer(pos, theta)
    return freqs.cos()[None, :, None, :], freqs.sin()[None, :, None, :]


# ---------------------------------------------------------------------------
# Liquid Transformer Block
# ---------------------------------------------------------------------------
class LiquidBlock(nn.Module):
    """Transformer block with LiquidFF instead of standard MLP."""
    
    def __init__(self, config):
        super().__init__()
        self.attn = CausalSelfAttention(config.n_embd, config.n_head, config.n_kv_head)
        self.liquid = LiquidFF(config.n_embd, config.n_inner_mult)
    
    def forward(self, x, cos, sin):
        x = x + self.attn(norm(x), cos, sin)
        x = x + self.liquid(norm(x))
        return x


# ---------------------------------------------------------------------------
# LiquidGPT — Complete Model
# ---------------------------------------------------------------------------
class GPTConfig:
    def __init__(self, vocab_size=32768, n_positions=2048, n_embd=768, n_layer=12,
                 n_head=8, n_kv_head=4, n_inner_mult=4):
        self.vocab_size = vocab_size
        self.n_positions = n_positions
        self.n_embd = n_embd
        self.n_layer = n_layer
        self.n_head = n_head
        self.n_kv_head = n_kv_head
        self.n_inner_mult = n_inner_mult


class LiquidGPT(nn.Module):
    """GPT-style model with LiquidFF replacing standard MLP."""
    
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.wte = nn.Embedding(config.vocab_size, config.n_embd)
        self.blocks = nn.ModuleList([LiquidBlock(config) for _ in range(config.n_layer)])
        self.ln_f = nn.LayerNorm(config.n_embd)
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
        
        # RoPE cache
        head_dim = config.n_embd // config.n_head
        cos, sin = precompute_rotary(config.n_positions * 2, head_dim)
        self.register_buffer('cos', cos, persistent=False)
        self.register_buffer('sin', sin, persistent=False)
        
        self.apply(self._init_weights)
    
    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            std = 0.02
            if hasattr(module, 'SCALE_INIT'):
                std *= (2 * self.config.n_layer) ** -0.5
            torch.nn.init.normal_(module.weight, 0, std)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, 0, 1.0)
    
    def forward(self, idx, targets=None):
        B, T = idx.shape
        h = self.wte(idx)
        for block in self.blocks:
            h = block(h, self.cos, self.sin)
        h = self.ln_f(h)
        logits = self.lm_head(h).float()
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss
    
    @torch.no_grad()
    def generate(self, idx, max_new=200, temp=0.7, top_k=50):
        for _ in range(max_new):
            logits, _ = self.forward(idx[:, -self.config.n_positions:])
            logit = logits[:, -1, :] / temp
            if top_k > 0:
                v, _ = torch.topk(logit, min(top_k, logit.size(-1)))
                logit[logit < v[:, [-1]]] = float('-inf')
            tok = torch.multinomial(F.softmax(logit, dim=-1), 1)
            idx = torch.cat([idx, tok], 1)
        return idx


# ---------------------------------------------------------------------------
# Test
# ---------------------------------------------------------------------------
if __name__ == '__main__':
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    for cfg_name, n_embd, n_layer, n_head in [('125M', 512, 8, 4), ('300M', 768, 12, 6)]:
        n_kv = max(1, n_head // 4)
        config = GPTConfig(vocab_size=32768, n_embd=n_embd, n_layer=n_layer, 
                          n_head=n_head, n_kv_head=n_kv, n_inner_mult=4)
        with torch.device('meta'):
            model = LiquidGPT(config)
        p = sum(p.numel() for p in model.parameters())
        print(f'LiquidGPT {cfg_name:>5}: {p/1e6:.1f}M params')
        
        # Real test
        model = LiquidGPT(config).to(device)
        x = torch.randint(0, 32768, (2, 128), device=device)
        logits, loss = model(x, x)
        loss.backward()
        
        import time
        for _ in range(5): model(x, x)
        torch.cuda.synchronize()
        t0 = time.time()
        for _ in range(20): model(x, x)
        torch.cuda.synchronize()
        t = (time.time() - t0) / 20
        
        print(f'  loss={loss.item():.4f}, {t*1000:.1f}ms/forward, {2*128/t:.0f} tok/s')
    print('LiquidGPT v2 OK!')
