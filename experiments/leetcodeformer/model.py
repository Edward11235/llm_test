"""
LeetCodeFormer — 20M Transformer optimized for LeetCode problem-solving.

Key improvements over baseline model:
1. RoPE (Rotary Position Embedding) — better length extrapolation
2. SwiGLU FFN — proven better per-param efficiency than GELU
3. RMSNorm — simpler, more stable training
4. GQA with grouped-query attention
5. CP-decomposed FFN option for deeper models
"""
import math, torch, torch.nn as nn, torch.nn.functional as F
from typing import Optional

# ---------------------------------------------------------------------------
# RoPE
# ---------------------------------------------------------------------------

class RotaryEmbedding(nn.Module):
    """Rotary Position Embedding (RoPE)."""
    
    def __init__(self, dim, max_seq_len=2048, base=10000.0):
        super().__init__()
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2).float() / dim))
        self.register_buffer('inv_freq', inv_freq)
        self.max_seq_len = max_seq_len
        self.dim = dim
        
    def forward(self, x, offset=0):
        B, N, D = x.shape
        t = torch.arange(offset, offset + N, device=x.device).type_as(self.inv_freq)
        freqs = torch.einsum('i,j->ij', t, self.inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        return emb[:N]

def apply_rotary(x, cos, sin):
    """Apply rotary embedding to x (last dim must be even).
    x: (B, n_heads, N, head_dim) or (B, n_kv_heads, N, head_dim)
    cos, sin: (N, head_dim)
    """
    d = x.shape[-1]
    half = d // 2
    N = x.shape[-2]
    x1 = x[..., :half]
    x2 = x[..., half:]
    cos = cos[:N, :half].view(1, 1, N, half)
    sin = sin[:N, :half].view(1, 1, N, half)
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)


# ---------------------------------------------------------------------------
# RMSNorm
# ---------------------------------------------------------------------------

class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps
    
    def forward(self, x):
        rms = torch.sqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return x / rms * self.weight


# ---------------------------------------------------------------------------
# SwiGLU FFN
# ---------------------------------------------------------------------------

class SwiGLU(nn.Module):
    """
    SwiGLU FFN: output = (x·W_gate ⊙ swish(x·W_up))·W_down
    Standard FFN (GELU) uses 2 matrices: W1: d→ff, W2: ff→d  (2*d*ff params)
    SwiGLU uses 3: gate: d→ff, up: d→ff, down: ff→d   (3*d*ff params)
    To match params, SwiGLU uses ff = 2/3 * standard_ff ≈ 1365 for 2048.
    """
    def __init__(self, d_model, d_ff=None, d_ff_swiglu=None):
        super().__init__()
        if d_ff_swiglu is not None:
            ff = d_ff_swiglu
        else:
            # Default: match standard FFN param count
            ff = int(d_ff * 2 / 3) if d_ff is not None else int(d_model * 8 / 3)
        self.w_gate = nn.Linear(d_model, ff, bias=False)
        self.w_up = nn.Linear(d_model, ff, bias=False)
        self.w_down = nn.Linear(ff, d_model, bias=False)
    
    def forward(self, x):
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))


class CPFFN(nn.Module):
    """CP-decomposed FFN (tensor decomposition for param efficiency)."""
    def __init__(self, d_model, d_ff=2048, rank=64, activation='silu'):
        super().__init__()
        self.U1 = nn.Parameter(torch.randn(d_model, rank) * (d_model ** -0.5))
        self.V1 = nn.Parameter(torch.randn(d_ff, rank) * (d_ff ** -0.5))
        self.l1 = nn.Parameter(torch.ones(rank))
        self.b1 = nn.Parameter(torch.zeros(d_ff))
        self.U2 = nn.Parameter(torch.randn(d_ff, rank) * (d_ff ** -0.5))
        self.V2 = nn.Parameter(torch.randn(d_model, rank) * (d_model ** -0.5))
        self.l2 = nn.Parameter(torch.ones(rank))
        self.b2 = nn.Parameter(torch.zeros(d_model))
        self.rank = rank
        self.act = F.silu if activation == 'silu' else F.gelu
    
    def forward(self, x):
        h = x @ self.U1
        h = h * self.l1
        h = h @ self.V1.T + self.b1
        h = self.act(h)
        out = h @ self.U2
        out = out * self.l2
        out = out @ self.V2.T + self.b2
        return out


# ---------------------------------------------------------------------------
# LeetCodeFormer Block
# ---------------------------------------------------------------------------

class LeetCodeBlock(nn.Module):
    def __init__(self, d_model, n_heads, n_kv_heads=4, d_ff=2048, 
                 ffn_type='swiglu', cp_rank=64, dropout=0.1, max_seq_len=2048):
        super().__init__()
        self.d = d_model
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.head_dim = d_model // n_heads
        assert self.head_dim * n_heads == d_model
        
        self.n_groups = n_heads // n_kv_heads
        
        # QKV projections
        self.W_q = nn.Linear(d_model, d_model, bias=False)
        self.W_k = nn.Linear(d_model, n_kv_heads * self.head_dim, bias=False)
        self.W_v = nn.Linear(d_model, n_kv_heads * self.head_dim, bias=False)
        self.W_o = nn.Linear(d_model, d_model, bias=False)
        
        # RoPE
        self.rope = RotaryEmbedding(self.head_dim, max_seq_len)
        
        # FFN
        if ffn_type == 'swiglu':
            self.ffn = SwiGLU(d_model, d_ff)
        elif ffn_type == 'cp':
            self.ffn = CPFFN(d_model, d_ff, cp_rank)
        elif ffn_type == 'gelu':
            self.ffn = nn.Sequential(
                nn.Linear(d_model, d_ff), nn.GELU(),
                nn.Linear(d_ff, d_model),
            )
        else:
            raise ValueError(f'Unknown FFN type: {ffn_type}')
        
        self.norm1 = RMSNorm(d_model)
        self.norm2 = RMSNorm(d_model)
        self.drop = nn.Dropout(dropout)
        self.scale = self.head_dim ** -0.5
    
    def forward(self, x, rope_cos=None, rope_sin=None):
        B, N, D = x.shape
        
        # --- Attention with RoPE ---
        Q = self.W_q(x).view(B, N, self.n_heads, self.head_dim)
        K = self.W_k(x).view(B, N, self.n_kv_heads, self.head_dim)
        V = self.W_v(x).view(B, N, self.n_kv_heads, self.head_dim)
        
        # Apply RoPE
        if rope_cos is not None:
            # Reshape for head_dim
            Q = Q.transpose(1, 2)  # (B, n_heads, N, head_dim)
            K = K.transpose(1, 2)  # (B, n_kv_heads, N, head_dim)
            Q = apply_rotary(Q, rope_cos, rope_sin)
            K = apply_rotary(K, rope_cos, rope_sin)
            Q = Q.transpose(1, 2)
            K = K.transpose(1, 2)
        
        # GQA: expand KV heads
        if self.n_groups > 1:
            K = K.unsqueeze(2).expand(-1, -1, self.n_groups, -1, -1)
            K = K.reshape(B, N, self.n_heads, self.head_dim)
            V = V.unsqueeze(2).expand(-1, -1, self.n_groups, -1, -1)
            V = V.reshape(B, N, self.n_heads, self.head_dim)
        
        # Attention
        Q = Q.transpose(1, 2)
        K = K.transpose(1, 2)
        V = V.transpose(1, 2)
        
        attn = torch.matmul(Q, K.transpose(-2, -1)) * self.scale
        attn = F.softmax(attn, dim=-1)
        attn = self.drop(attn)
        
        out = torch.matmul(attn, V)
        out = out.transpose(1, 2).reshape(B, N, D)
        out = self.W_o(out)
        
        x = self.norm1(x + self.drop(out))
        
        # --- FFN ---
        ff = self.ffn(x)
        x = self.norm2(x + self.drop(ff))
        
        return x


# ---------------------------------------------------------------------------
# LeetCodeFormer
# ---------------------------------------------------------------------------

class LCConfig:
    def __init__(self, **kwargs):
        for k, v in kwargs.items():
            setattr(self, k, v)

configs = {
    'leetcodeformer-20M': LCConfig(
        vocab_size=8192, d_model=512, d_ff=1800, 
        n_layers=6, n_heads=8, n_kv_heads=4,
        max_seq_len=2048, dropout=0.1,
        ffn_type='swiglu', cp_rank=64,
        share_embeddings=True,
    ),
    'leetcodeformer-deep': LCConfig(
        vocab_size=8192, d_model=512, d_ff=2048,
        n_layers=12, n_heads=8, n_kv_heads=4,
        max_seq_len=2048, dropout=0.1,
        ffn_type='cp', cp_rank=64,
        share_embeddings=True,
    ),
    'leetcodeformer-baseline': LCConfig(
        vocab_size=8192, d_model=512, d_ff=2048,
        n_layers=6, n_heads=8, n_kv_heads=4,
        max_seq_len=2048, dropout=0.1,
        ffn_type='gelu', cp_rank=64,
        share_embeddings=True,
    ),
}


class LeetCodeFormer(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        
        self.embed = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.embed_drop = nn.Dropout(cfg.dropout)
        
        # RoPE (computed once per forward)
        self.rope = RotaryEmbedding(cfg.d_model // cfg.n_heads, cfg.max_seq_len)
        
        self.blocks = nn.ModuleList()
        for _ in range(cfg.n_layers):
            self.blocks.append(LeetCodeBlock(
                d_model=cfg.d_model, n_heads=cfg.n_heads,
                n_kv_heads=cfg.n_kv_heads, d_ff=cfg.d_ff,
                ffn_type=cfg.ffn_type, cp_rank=cfg.cp_rank,
                dropout=cfg.dropout, max_seq_len=cfg.max_seq_len,
            ))
        
        self.norm_out = RMSNorm(cfg.d_model)
        
        if cfg.share_embeddings:
            self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
            self.lm_head.weight = self.embed.weight
        else:
            self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
    
    def _compute_rope(self, N, device):
        """Compute RoPE cos/sin for given sequence length."""
        t = torch.arange(N, device=device).float()
        inv_freq = 1.0 / (10000.0 ** (torch.arange(0, self.cfg.d_model // self.cfg.n_heads, 2, device=device).float() / (self.cfg.d_model // self.cfg.n_heads)))
        freqs = torch.einsum('i,j->ij', t, inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)  # (N, head_dim)
        cos = emb.cos()
        sin = emb.sin()
        return cos, sin
    
    def forward(self, x, targets=None):
        B, N = x.shape
        h = self.embed(x) * (self.cfg.d_model ** 0.5)
        h = self.embed_drop(h)
        
        cos, sin = self._compute_rope(N, x.device)
        
        for block in self.blocks:
            h = block(h, cos, sin)
        
        h = self.norm_out(h)
        logits = self.lm_head(h)
        
        if targets is not None:
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                targets.view(-1),
                ignore_index=-1
            )
            return logits, loss
        return logits
    
    @torch.no_grad()
    def generate(self, x, max_new=100, temp=0.5, top_k=20):
        for _ in range(max_new):
            if x.size(1) > self.cfg.max_seq_len:
                x = x[:, -self.cfg.max_seq_len:]
            logits = self.forward(x)
            logits = logits[:, -1, :]
            
            if top_k > 0:
                vals, _ = torch.topk(logits, top_k)
                logits[logits < vals[:, -1:]] = -float('inf')
            
            probs = F.softmax(logits / temp, dim=-1)
            next_token = torch.multinomial(probs, 1)
            x = torch.cat([x, next_token], dim=1)
        return x


# ---------------------------------------------------------------------------
# Test
# ---------------------------------------------------------------------------

if __name__ == '__main__':
    for name, cfg in configs.items():
        model = LeetCodeFormer(cfg)
        total = sum(p.numel() for p in model.parameters())
        backbone = total - (sum(p.numel() for p in model.embed.parameters()) + 
                           (0 if model.lm_head.weight is model.embed.weight else sum(p.numel() for p in model.lm_head.parameters())))
        print(f'{name}: {total:,} ({total/1e6:.2f}M) total, ~{backbone/1e6:.2f}M backbone')
        
        x = torch.randint(0, cfg.vocab_size, (2, 128))
        tgt = torch.randint(0, cfg.vocab_size, (2, 128))
        logits, loss = model(x, targets=tgt)
        gen = model.generate(x[:, :32], max_new=16)
        print(f'  Forward: {logits.shape}, loss={loss:.4f}, gen={gen.shape}')
