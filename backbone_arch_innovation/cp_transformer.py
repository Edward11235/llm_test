"""
CP-Transformer: Transformer with CP-Decomposed (Tensor-Train) FFNs
==================================================================
Inspired by: Matrix Product States (quantum physics), Tensor Networks,
Tensor-Train Decomposition (Oseledets, 2011).

Key insight: The standard FFN (d_in × d_hidden × d_out) uses TWO dense matrices.
A CP decomposition approximates both as sums of rank-1 factors, reducing
parameters by 8-10x with minimal capacity loss. The saved parameters can be
reinvested into more layers or wider hidden states.

Total params (20M budget):
  - Embedding (tied): 8192 × 512 = 4.19M
  - 12 layers × (attention + CP-FFN): ~15M  
  - More layers = more compute per parameter
"""
import math, torch, torch.nn as nn, torch.nn.functional as F

# ---------------------------------------------------------------------------
# CP-Decomposed Feed-Forward Network
# ---------------------------------------------------------------------------

class CPFFN(nn.Module):
    """
    Feed-Forward Network with CP (CANDECOMP/PARAFAC) tensor decomposition.
    
    Standard FFN: x → GeLU(x·W₁ + b₁)·W₂ + b₂
      W₁: d_model × d_ff (dense, e.g., 512×2048 = 1,048,576 params)
      W₂: d_ff × d_model (dense, 2048×512 = 1,048,576 params)
    
    CP-FFN: approximates W₁ ≈ U₁·diag(λ₁)·V₁^T and W₂ ≈ U₂·diag(λ₂)·V₂^T
      U₁: d_model × rank (e.g., 512×64 = 32,768)
      V₁: d_ff × rank (e.g., 2048×64 = 131,072)
      λ₁: rank (64)
      Total: ~163,904 per layer vs 2,097,152 for standard = 12.8× savings!
      
    The CP decomposition factorizes a matrix into a sum of rank-1 components:
      W ≈ Σ_{k=1}^{rank} u_k ⊗ v_k = U·diag(λ)·V^T
      
    This means the first layer computation becomes:
      h = GeLU(x·U₁·diag(λ₁)·V₁^T + b₁)
    which is computed as:
      h_temp = x·U₁ (d_model→rank)
      h_temp = h_temp * λ₁ (element-wise scaling)
      h = GeLU(h_temp·V₁^T + b₁) (rank→d_ff)
      
    Total operations: d_model·rank + rank + rank·d_ff = rank·(d_model + d_ff + 1)
    vs dense: d_model·d_ff
    Ratio: rank/d_ff + rank/d_model ≈ 64/2048 + 64/512 ≈ 0.156 = 6.4× fewer FLOPs!
    """
    
    def __init__(self, d_model, d_ff, rank=64, activation='gelu', bias=True):
        super().__init__()
        assert isinstance(rank, int) and rank > 0
        
        # CP factors for first layer (d_model → d_ff)
        self.U1 = nn.Parameter(torch.randn(d_model, rank) * (d_model ** -0.5))
        self.V1 = nn.Parameter(torch.randn(d_ff, rank) * (d_ff ** -0.5))
        self.l1 = nn.Parameter(torch.ones(rank))
        if bias:
            self.b1 = nn.Parameter(torch.zeros(d_ff))
        
        # CP factors for second layer (d_ff → d_model)
        self.U2 = nn.Parameter(torch.randn(d_ff, rank) * (d_ff ** -0.5))
        self.V2 = nn.Parameter(torch.randn(d_model, rank) * (d_model ** -0.5))
        self.l2 = nn.Parameter(torch.ones(rank))
        if bias:
            self.b2 = nn.Parameter(torch.zeros(d_model))
        
        self.rank = rank
        self.activation = activation
        self.has_bias = bias
    
    def forward(self, x):
        # First layer: x → GeLU(x·U₁ · λ₁ · V₁^T + b₁)
        h = x @ self.U1  # (..., d_model) → (..., rank)
        h = h * self.l1  # scale by CP eigenvalues
        h = h @ self.V1.T  # (..., rank) → (..., d_ff)
        if self.has_bias:
            h = h + self.b1
        
        if self.activation == 'gelu':
            h = F.gelu(h)
        elif self.activation == 'relu':
            h = F.relu(h)
        elif self.activation == 'silu':
            h = F.silu(h)
        
        # Second layer: h → h·U₂ · λ₂ · V₂^T + b₂
        out = h @ self.U2
        out = out * self.l2
        out = out @ self.V2.T
        if self.has_bias:
            out = out + self.b2
        
        return out
    
    def extra_repr(self):
        return (f'd_model={self.U1.shape[0]}, d_ff={self.V1.shape[0]}, '
                f'rank={self.rank}, '
                f'params={sum(p.numel() for p in self.parameters())}, '
                f'effective={self.U1.shape[0]*self.V1.shape[0] + self.V1.shape[0]*self.U1.shape[0]}')


class TuckerFFN(nn.Module):
    """
    Tucker-2 decomposed FFN. More expressive than CP but more params.
    W₁ = U·G·V^T where G is a small core tensor.
    
    For d_model=512, d_ff=2048, rank1=32, rank2=128:
    Standard: 2,097,152 params
    Tucker: 512*32 + 32*128 + 2048*128 + 128*32 + 2048*128 + 512*32 = ~540K
    Savings: 3.9×
    """
    
    def __init__(self, d_model, d_ff, rank1=32, rank2=128, activation='gelu'):
        super().__init__()
        # First Tucker layer
        self.U1 = nn.Parameter(torch.randn(d_model, rank1) * (d_model ** -0.5))
        self.G1 = nn.Parameter(torch.randn(rank1, rank2) * (rank1 ** -0.5))
        self.V1 = nn.Parameter(torch.randn(d_ff, rank2) * (d_ff ** -0.5))
        self.b1 = nn.Parameter(torch.zeros(d_ff))
        
        # Second layer
        self.U2 = nn.Parameter(torch.randn(d_ff, rank2) * (d_ff ** -0.5))
        self.G2 = nn.Parameter(torch.randn(rank2, rank1) * (rank2 ** -0.5))
        self.V2 = nn.Parameter(torch.randn(d_model, rank1) * (d_model ** -0.5))
        self.b2 = nn.Parameter(torch.zeros(d_model))
        
        self.activation = activation
    
    def forward(self, x):
        # Layer 1: GeLU(x·U₁ · G₁ · V₁^T + b₁)
        h = x @ self.U1   # d_model → rank1
        h = h @ self.G1   # rank1 → rank2
        h = h @ self.V1.T # rank2 → d_ff
        h = F.gelu(h + self.b1)
        
        # Layer 2: h·U₂ · G₂ · V₂^T + b₂
        out = h @ self.U2  # d_ff → rank2
        out = out @ self.G2  # rank2 → rank1
        out = out @ self.V2.T  # rank1 → d_model
        out = out + self.b2
        return out


# ---------------------------------------------------------------------------
# CP-Transformer Block
# ---------------------------------------------------------------------------

class CPTransformerBlock(nn.Module):
    """Transformer block with CP-decomposed FFN."""
    
    def __init__(self, d_model, n_heads, d_ff=2048, cp_rank=64,
                 dropout=0.1, use_gqa=True, n_kv_heads=None, ffn_type='cp'):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        assert self.head_dim * n_heads == d_model
        
        n_kv_heads = n_kv_heads or n_heads
        
        # GQA attention
        self.W_q = nn.Linear(d_model, d_model, bias=False)
        self.W_k = nn.Linear(d_model, n_kv_heads * self.head_dim, bias=False)
        self.W_v = nn.Linear(d_model, n_kv_heads * self.head_dim, bias=False)
        self.W_o = nn.Linear(d_model, d_model, bias=False)
        
        self.n_kv_heads = n_kv_heads
        self.n_groups = n_heads // n_kv_heads
        
        # FFN (CP-decomposed or standard)
        if ffn_type == 'standard':
            self.cp_ffn = nn.Sequential(
                nn.Linear(d_model, d_ff), nn.GELU(),
                nn.Linear(d_ff, d_model),
            )
        else:
            self.cp_ffn = CPFFN(d_model, d_ff, rank=cp_rank)
        
        # Norms
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.drop = nn.Dropout(dropout)
        
        # Scale
        self.scale = self.head_dim ** -0.5
    
    def forward(self, x):
        B, N, D = x.shape
        
        # --- Attention ---
        Q = self.W_q(x).view(B, N, self.n_heads, self.head_dim).transpose(1, 2)
        K = self.W_k(x).view(B, N, self.n_kv_heads, self.head_dim).transpose(1, 2)
        V = self.W_v(x).view(B, N, self.n_kv_heads, self.head_dim).transpose(1, 2)
        
        # GQA: repeat KV heads for grouped query heads
        if self.n_groups > 1:
            K = K.unsqueeze(2).expand(-1, -1, self.n_groups, -1, -1)
            K = K.reshape(B, self.n_heads, N, self.head_dim)
            V = V.unsqueeze(2).expand(-1, -1, self.n_groups, -1, -1)
            V = V.reshape(B, self.n_heads, N, self.head_dim)
        
        attn = torch.matmul(Q, K.transpose(-2, -1)) * self.scale
        attn = F.softmax(attn, dim=-1)
        attn = self.drop(attn)
        
        out = torch.matmul(attn, V)
        out = out.transpose(1, 2).reshape(B, N, D)
        out = self.W_o(out)
        x = self.norm1(x + self.drop(out))
        
        # --- CP-FFN ---
        ff = self.cp_ffn(x)
        x = self.norm2(x + self.drop(ff))
        
        return x


# ---------------------------------------------------------------------------
# CP-Transformer Full Model
# ---------------------------------------------------------------------------

class CPTConfig:
    def __init__(self, **kwargs):
        for k, v in kwargs.items():
            setattr(self, k, v)

configs = {
    'cp_transformer': CPTConfig(
        vocab_size=8192, d_model=512, d_ff=2048, cp_rank=64,
        n_layers=12, n_heads=8, n_kv_heads=4,
        max_seq_len=1024, dropout=0.1, share_embeddings=True,
        ffn_type='cp', cp_rank1=32, cp_rank2=128,  # for Tucker
    ),
    'standard_transformer': CPTConfig(
        vocab_size=8192, d_model=512, d_ff=2048, cp_rank=256,
        n_layers=6, n_heads=8, n_kv_heads=4,
        max_seq_len=1024, dropout=0.1, share_embeddings=True,
        ffn_type='standard',
    ),
}


class CPTransformer(nn.Module):
    """
    Transformer with tensor-decomposed (CP) FFNs.
    Uses parameter savings from CP decomposition to add more layers.
    
    12 layers vs standard 6 → 2× more depth for similar parameter cost!
    """
    
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        
        self.embed = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.embed_drop = nn.Dropout(cfg.dropout)
        self.pos_embed = nn.Parameter(torch.randn(1, cfg.max_seq_len, cfg.d_model) * 0.02)
        
        self.blocks = nn.ModuleList()
        for _ in range(cfg.n_layers):
            ffn_type = getattr(cfg, 'ffn_type', 'cp')
            self.blocks.append(CPTransformerBlock(
                d_model=cfg.d_model, n_heads=cfg.n_heads,
                d_ff=cfg.d_ff, cp_rank=cfg.cp_rank,
                dropout=cfg.dropout, use_gqa=True,
                n_kv_heads=cfg.n_kv_heads, ffn_type=ffn_type
            ))
        
        self.norm_out = nn.LayerNorm(cfg.d_model)
        
        if cfg.share_embeddings:
            self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
            self.lm_head.weight = self.embed.weight
        else:
            self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
    
    def forward(self, x, targets=None):
        B, N = x.shape
        h = self.embed(x) * (self.cfg.d_model ** 0.5)
        h = h + self.pos_embed[:, :N, :]
        h = self.embed_drop(h)
        
        for block in self.blocks:
            h = block(h)
        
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
# Parameter counting and testing
# ---------------------------------------------------------------------------

def count_params(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable

def param_analysis(name, model):
    total, trainable = count_params(model)
    print(f'\n{name}: {total:,} params ({total/1e6:.2f}M)')
    
    # Count by component
    for n, p in model.named_parameters():
        pass  # too verbose
    
    embed = sum(p.numel() for p in model.embed.parameters())
    pos = model.pos_embed.numel()
    blocks = sum(p.numel() for p in model.blocks.parameters())
    head = sum(p.numel() for p in model.lm_head.parameters()) if model.lm_head is not None else 0
    norm = sum(p.numel() for p in [model.norm_out.weight, model.norm_out.bias])
    
    # Count CP-FFN params
    cp_ffn = 0
    attn = 0
    for b in model.blocks:
        cp_ffn += sum(p.numel() for p in b.cp_ffn.parameters())
        attn += sum(p.numel() for p in [b.W_q.weight, b.W_k.weight, b.W_v.weight, b.W_o.weight,
                                          b.norm1.weight, b.norm1.bias, b.norm2.weight, b.norm2.bias])
    
    print(f'  Embed: {embed:,} ({embed/total*100:.1f}%)')
    print(f'  Pos: {pos:,}')
    print(f'  {model.cfg.n_layers} blocks: {blocks:,} ({blocks/total*100:.1f}%)')
    print(f'    Attention: {attn:,}')
    print(f'    CP-FFN: {cp_ffn:,}')
    print(f'  Norm: {norm:,}')
    if head == 0:
        print(f'  LM Head: tied with embed')
    else:
        print(f'  LM Head: {head:,}')
    
    # Effective params (what standard FFN would use)
    eff_ffn = 2 * model.cfg.d_model * model.cfg.d_ff * model.cfg.n_layers
    actual_ffn = cp_ffn
    print(f'  ---')
    print(f'  FFN savings: {eff_ffn:,} → {actual_ffn:,} ({actual_ffn/eff_ffn*100:.1f}%)')
    print(f'  FFN params saved: {eff_ffn - actual_ffn:,} (reinvested into {model.cfg.n_layers} layers)')
    
    # Standard Transformer equivalent (6 layers, dense FFN)
    std_attn = 6 * (4 * model.cfg.d_model * model.cfg.d_model)  # Q,K,V,O
    std_ffn = 6 * eff_ffn // model.cfg.n_layers
    std_total = embed + std_attn + std_ffn + model.cfg.n_layers * 2 * model.cfg.d_model * 2 + model.cfg.d_model * 2
    print(f'  Standard 6-layer equiv: {std_total:,} ({std_total/1e6:.2f}M)')
    print(f'  Efficiency: {model.cfg.n_layers} layers at {total/1e6:.2f}M vs 6 layers at {std_total/1e6:.2f}M')


if __name__ == '__main__':
    for name in ['cp_transformer', 'standard_transformer']:
        cfg = configs[name]
        model = CPTransformer(cfg)
        param_analysis(name, model)
        
        # Forward test
        x = torch.randint(0, cfg.vocab_size, (2, 128))
        tgt = torch.randint(0, cfg.vocab_size, (2, 128))
        logits, loss = model(x, targets=tgt)
        print(f'  Forward: {logits.shape}, loss={loss.item():.4f}')
        
        # Generation test
        gen = model.generate(x[:, :32], max_new=16)
        print(f'  Generate: {gen.shape}')
