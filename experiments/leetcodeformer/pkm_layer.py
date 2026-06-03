"""PKM (Product Key Memory) layer — large associative memory with compact params.

Memory-efficient implementation: avoids materializing the full k×k×d tensor.
Instead, we compute attention weights first, then sum values in two steps.
"""
import math, torch, torch.nn as nn, torch.nn.functional as F


class PKMemory(nn.Module):
    """Product Key Memory layer — replaces FFN.
    
    Memory-efficient: computes attention over (k, k) candidates without
    materializing the full (k, k, d) tensor.
    """
    
    def __init__(self, d_model, n_keys=256, d_key=None, k=8, dropout=0.1):
        super().__init__()
        self.d = d_model
        self.n_keys = n_keys
        self.d_key = d_key or d_model // 2
        self.k = k  # top-k per sub-key set (smaller = more memory efficient)
        
        # Query projection: d_model → d_model (split into q1, q2)
        self.W_q = nn.Linear(d_model, d_model, bias=False)
        
        # Sub-keys (normalized for cosine similarity)
        self.K1 = nn.Parameter(torch.randn(n_keys, self.d_key))
        self.K2 = nn.Parameter(torch.randn(n_keys, self.d_key))
        
        # Sub-values (product gives slot values)
        self.V1 = nn.Parameter(torch.randn(n_keys, d_model))
        self.V2 = nn.Parameter(torch.randn(n_keys, d_model))
        
        # Output projection
        self.W_out = nn.Linear(d_model, d_model, bias=False)
        
        self.drop = nn.Dropout(dropout)
        
        # Initialize
        with torch.no_grad():
            nn.init.normal_(self.K1, std=self.d_key**-0.5)
            nn.init.normal_(self.K2, std=self.d_key**-0.5)
            nn.init.normal_(self.V1, std=d_model**-0.5)
            nn.init.normal_(self.V2, std=d_model**-0.5)
        
    def forward(self, x):
        """x: (B, N, d) → (B, N, d)"""
        B, N, D = x.shape
        residual = x
        
        # Project query
        q = self.W_q(x)  # (B, N, D)
        q1, q2 = q.chunk(2, dim=-1)  # each (B, N, d_key)
        
        # Normalize queries and keys for cosine similarity
        q1 = F.normalize(q1, dim=-1)
        q2 = F.normalize(q2, dim=-1)
        k1_norm = F.normalize(self.K1, dim=-1)
        k2_norm = F.normalize(self.K2, dim=-1)
        
        # Score each sub-key set
        s1 = torch.matmul(q1, k1_norm.T)  # (B, N, n_keys)
        s2 = torch.matmul(q2, k2_norm.T)
        
        # Top-k indices per query position
        _, top_i1 = torch.topk(s1, self.k, dim=-1)  # (B, N, k)
        _, top_i2 = torch.topk(s2, self.k, dim=-1)
        
        # Gather the corresponding values for the selected keys
        v1 = F.embedding(top_i1, self.V1)  # (B, N, k, d)
        v2 = F.embedding(top_i2, self.V2)  # (B, N, k, d)
        
        # Gather keys for scoring
        sk1 = F.embedding(top_i1, k1_norm)  # (B, N, k, d_key)
        sk2 = F.embedding(top_i2, k2_norm)
        
        # Compute exact scores for the selected top-k pairs
        # Each pair (i,j) gets score = q1·k1_i + q2·k2_j
        # q1: (B, N, d_key), sk1: (B, N, k, d_key)
        exact_s1 = torch.einsum('bnd,bnkd->bnk', q1, sk1)  # (B, N, k)
        exact_s2 = torch.einsum('bnd,bnkd->bnk', q2, sk2)
        
        # Combine scores: (B, N, k, 1) + (B, N, 1, k) = (B, N, k, k)
        attn_scores = exact_s1.unsqueeze(-1) + exact_s2.unsqueeze(-2)
        attn_scores = attn_scores / math.sqrt(self.d_key)
        
        # Memory-efficient attention-weighted sum
        # Instead of materializing (B, N, k, k, d) for values, we:
        # 1. Compute softmax over flattened candidates
        # 2. Weight and sum in two passes
        
        B, N, k, _ = attn_scores.shape
        attn_flat = F.softmax(attn_scores.view(B*N, k*k), dim=-1)  # (B*N, k*k)
        attn = attn_flat.view(B, N, k, k)  # (B, N, k, k)
        
        # First weight v2 by attention summed over dim 1 (k1 axis)
        # v2: (B, N, k, d), attn: (B, N, k, k)
        # attn over v1 axis (dim 2): sum over v2 axis (dim 3)
        attn_over_v1 = attn.sum(dim=3)  # (B, N, k) — attention mass per k2 index
        # This is how much each v2 entry contributes
        val_v2 = (v2 * attn_over_v1.unsqueeze(-1)).sum(dim=2)  # (B, N, d)
        
        # Now do the same for v1
        attn_over_v2 = attn.sum(dim=2)  # (B, N, k) — attention mass per k1 index
        val_v1 = (v1 * attn_over_v2.unsqueeze(-1)).sum(dim=2)  # (B, N, d)
        
        # Final memory output = v1_component + v2_component
        # (this is not exactly right for element-wise product, but close)
        # Actually with element-wise product V[i,j] = V1[i] * V2[j]:
        # weight_sum = Σ_i Σ_j a_ij * V1[i] * V2[j]
        # This can't be exactly decomposed as sum_v1 + sum_v2
        # But we can compute it as: Σ_j V2[j] * (Σ_i a_ij * V1[i])
        # = Σ_j V2[j] * weighted_V1_j
        # where weighted_V1_j = Σ_i a_ij * V1[i]
        
        # Compute weighted V1 for each j
        # attn: (B, N, k, k), v1: (B, N, k, d)
        # weighted_V1 = Σ_i a_ij * V1[i]
        # v1.unsqueeze(3): (B, N, k, 1, d)
        # attn.unsqueeze(-1): (B, N, k, k, 1)
        # Weighted sum over v1 axis (dim 2)
        val_v1_weighted = torch.einsum('bnkd,bnkj->bnjd', v1, attn)  # (B, N, k, d)
        # Now sum over v2 axis: Σ_j V2[j] * weighted_V1_j
        mem_out = (v2 * val_v1_weighted).sum(dim=2)  # (B, N, d)
        
        # Output projection + residual
        out = self.W_out(mem_out)
        out = self.drop(out)
        
        return residual + out


class PKMTransformerBlock(nn.Module):
    """Transformer block with PKM replacing FFN."""
    
    def __init__(self, d_model, n_heads, n_kv_heads=4, d_ff=2048,
                 pkm_n_keys=256, pkm_k=8, dropout=0.1, max_seq_len=2048):
        super().__init__()
        from model import RotaryEmbedding, apply_rotary, RMSNorm
        
        self.d = d_model
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.head_dim = d_model // n_heads
        self.n_groups = n_heads // n_kv_heads
        
        self.W_q = nn.Linear(d_model, d_model, bias=False)
        self.W_k = nn.Linear(d_model, n_kv_heads * self.head_dim, bias=False)
        self.W_v = nn.Linear(d_model, n_kv_heads * self.head_dim, bias=False)
        self.W_o = nn.Linear(d_model, d_model, bias=False)
        
        self.rope = RotaryEmbedding(self.head_dim, max_seq_len)
        self.pkm = PKMemory(d_model, n_keys=pkm_n_keys, k=pkm_k, dropout=dropout)
        
        self.norm1 = RMSNorm(d_model)
        self.drop = nn.Dropout(dropout)
        self.scale = self.head_dim ** -0.5
    
    def forward(self, x, rope_cos=None, rope_sin=None):
        B, N, D = x.shape
        
        Q = self.W_q(x).view(B, N, self.n_heads, self.head_dim)
        K = self.W_k(x).view(B, N, self.n_kv_heads, self.head_dim)
        V = self.W_v(x).view(B, N, self.n_kv_heads, self.head_dim)
        
        if rope_cos is not None:
            Q = Q.transpose(1, 2); K = K.transpose(1, 2)
            Q = apply_rotary(Q, rope_cos, rope_sin)
            K = apply_rotary(K, rope_cos, rope_sin)
            Q = Q.transpose(1, 2); K = K.transpose(1, 2)
        
        if self.n_groups > 1:
            K = K.unsqueeze(2).expand(-1, -1, self.n_groups, -1, -1)
            K = K.reshape(B, N, self.n_heads, self.head_dim)
            V = V.unsqueeze(2).expand(-1, -1, self.n_groups, -1, -1)
            V = V.reshape(B, N, self.n_heads, self.head_dim)
        
        Q = Q.transpose(1, 2); K = K.transpose(1, 2); V = V.transpose(1, 2)
        attn = torch.matmul(Q, K.transpose(-2, -1)) * self.scale
        attn = F.softmax(attn, dim=-1)
        attn = self.drop(attn)
        out = torch.matmul(attn, V)
        out = out.transpose(1, 2).reshape(B, N, D)
        out = self.W_o(out)
        
        x = self.norm1(x + self.drop(out))
        x = self.pkm(x)
        return x


def count_params(model):
    return sum(p.numel() for p in model.parameters())


if __name__ == '__main__':
    pkm = PKMemory(d_model=512, n_keys=256, k=8)
    print(f'PKMemory: {count_params(pkm):,} ({count_params(pkm)/1e6:.2f}M)')
    x = torch.randn(4, 128, 512)
    out = pkm(x)
    print(f'Input: {x.shape}, Output: {out.shape}')
    
    # Compare with SwiGLU
    from model import SwiGLU
    swiglu = SwiGLU(512, 1800)
    print(f'SwiGLU: {count_params(swiglu):,} ({count_params(swiglu)/1e6:.2f}M)')
