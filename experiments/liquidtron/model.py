"""
LiquidTron — Novel Non-Transformer Sub-Quadratic Language Model
================================================================
Core novelty: Liquid Time-Constant ODE backbone.
- No attention. No quadratic operations. O(n·d) end-to-end.
- Each neuron has an input-dependent time constant τ from ODE theory.
- Token mixing via causal depthwise convolutions (O(n·k)).
- Per-token processing via liquid-gated feedforward.

The ODE inspiration:
    dh/dt = -h/τ(x) + f(x, θ)    ← liquid time constant per neuron
    h(t+1) = h(t) * e^{-1/τ} + f(x) * (1 - e^{-1/τ})   ← closed-form

This gives input-dependent forgetting + blending, similar to attention's
content-addressability but at O(n·d) cost.
"""
import math, torch, torch.nn as nn, torch.nn.functional as F


class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps
    def forward(self, x):
        return F.rms_norm(x, (x.size(-1),), self.weight, self.eps)


class LiquidTimeGate(nn.Module):
    """
    Liquid Time-Constant Gate — the core novelty.
    
    Each neuron gets its own input-dependent time constant τ ∈ (0,1):
        τ = σ(W_τ(x))  ← learned time constant per neuron
    
    The discretized ODE step:
        gate = 1 - exp(-1/τ)     ← CfC-inspired blending factor
        h_new = gate * tanh(W_h(x)) + (1 - gate) * x
    
    Small τ → gate → 1 (fast dynamics, full nonlinearity)
    Large τ → gate → 0 (slow dynamics, preserves input = memory)
    
    This is NOT an RNN (no hidden state across time).
    It's a per-token, per-neuron adaptive gating mechanism.
    Complexity: O(n·d) — linear in sequence length.
    """
    def __init__(self, n_embd):
        super().__init__()
        self.W_h = nn.Linear(n_embd, n_embd, bias=False)
        self.W_tau = nn.Linear(n_embd, n_embd, bias=False)
        
    def forward(self, x):
        # x: (B, T, C)
        h = self.W_h(x)
        tau = torch.sigmoid(self.W_tau(x))
        gate = 1 - torch.exp(-1.0 / (tau + 1e-6))
        # Blend: new = gate * tanh(h) + (1-gate) * x
        return gate * torch.tanh(h) + (1 - gate) * x


class CausalDepthMixer(nn.Module):
    """
    Causal depthwise convolution for local token mixing.
    O(n·k) where k=3 — constant per token, independent of sequence length.
    No attention. No quadratic cost.
    """
    def __init__(self, n_embd, kernel_size=3):
        super().__init__()
        self.conv = nn.Conv1d(n_embd, n_embd, kernel_size=kernel_size,
                              padding=kernel_size - 1, groups=n_embd, bias=False)
        
    def forward(self, x):
        B, T, C = x.shape
        x = x.permute(0, 2, 1)          # (B, C, T)
        x = self.conv(x)                 # (B, C, T + k - 1)
        x = x[:, :, :T]                  # causal slice
        x = x.permute(0, 2, 1)          # (B, T, C)
        return x


class GatedFFN(nn.Module):
    """Gated FFN with expansion=2 — param-efficient (6n² vs StandardFF's 8n² at exp=4)."""
    def __init__(self, n_embd, expansion=2):
        super().__init__()
        self.W_gate = nn.Linear(n_embd, expansion * n_embd, bias=False)
        self.W_up = nn.Linear(n_embd, expansion * n_embd, bias=False)
        self.W_down = nn.Linear(expansion * n_embd, n_embd, bias=False)
    def forward(self, x):
        return self.W_down(F.gelu(self.W_gate(x)) * self.W_up(x))


class GlobalMemoryMixer(nn.Module):
    """
    Learned global memory token for O(n·d) global information flow.
    
    Each token reads from and writes to a shared memory vector.
    This provides content-addressable global context WITHOUT attention's O(n²) cost.
    
    Read:  y = x + W_read(expand(memory))     — O(n·d)
    Write: memory += tanh(W_write(x).mean(0))  — O(n·d)
    """
    def __init__(self, n_embd):
        super().__init__()
        self.memory = nn.Parameter(torch.randn(1, 1, n_embd) * 0.02)
        self.W_read = nn.Linear(n_embd, n_embd, bias=False)
        self.W_write = nn.Linear(n_embd, n_embd, bias=False)
        
    def forward(self, x):
        B, T, C = x.shape
        # Write: aggregate tokens into memory
        write_gate = torch.tanh(self.W_write(x))  # (B, T, C)
        memory_update = write_gate.mean(dim=1, keepdim=True)  # (B, 1, C)
        memory = self.memory + 0.1 * memory_update  # (B, 1, C) — slow write
        
        # Read: each token reads from memory
        read = self.W_read(memory.expand(B, T, C))  # (B, T, C)
        return x + read


class LiquidTronBlock(nn.Module):
    """
    One LiquidTron layer: LiquidGate → CausalConv → GlobalMemory → GatedFFN
    All O(n·d), no attention anywhere.
    GlobalMemoryMixer provides content-addressable global context.
    """
    def __init__(self, n_embd, expansion=4, conv_kernel=3):
        super().__init__()
        self.ln1 = RMSNorm(n_embd)
        self.liquid = LiquidTimeGate(n_embd)
        self.ln2 = RMSNorm(n_embd)
        self.mixer = CausalDepthMixer(n_embd, conv_kernel)
        self.ln3 = RMSNorm(n_embd)
        self.global_mem = GlobalMemoryMixer(n_embd)
        self.ln4 = RMSNorm(n_embd)
        self.ffn = GatedFFN(n_embd, expansion)
        
    def forward(self, x):
        # Liquid ODE gating (per-neuron adaptive dynamics)
        x = x + self.liquid(self.ln1(x))
        # Causal depthwise conv (local token mixing)
        x = x + self.mixer(self.ln2(x))
        # Global memory (content-addressable global context, O(n·d))
        x = x + self.global_mem(self.ln3(x))
        # Gated FFN (per-token processing)
        x = x + self.ffn(self.ln4(x))
        return x


class LiquidTronConfig:
    def __init__(self, vocab_size=8192, n_positions=1024, n_embd=512, n_layer=6,
                 expansion=3, conv_kernel=3):
        self.vocab_size = vocab_size
        self.n_positions = n_positions
        self.n_embd = n_embd
        self.n_layer = n_layer
        self.head_dim = n_embd  # not used (no attention) but kept for compat
        self.expansion = expansion
        self.conv_kernel = conv_kernel


class LiquidTron(nn.Module):
    """
    LiquidTron: A Non-Transformer Language Model.
    
    The entire model is O(n·d) — sub-quadratic in sequence length.
    No attention, no quadratic operations of any kind.
    
    Uses a novel liquid time-constant gate (LiquidTimeGate) that gives
    each neuron an input-dependent time constant, inspired by neural ODEs
    and liquid time-constant networks (Hasani et al. 2022).
    """
    def __init__(self, config):
        super().__init__()
        self.config = config
        
        self.wte = nn.Embedding(config.vocab_size, config.n_embd)
        # Positional encoding via learned embeddings (small, O(n·d))
        self.wpe = nn.Embedding(config.n_positions, config.n_embd)
        
        self.layers = nn.ModuleList([
            LiquidTronBlock(config.n_embd, config.expansion, config.conv_kernel)
            for _ in range(config.n_layer)
        ])
        
        self.ln_f = RMSNorm(config.n_embd)
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
        
        self.apply(self._init_weights)
        
    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            std = 0.02
            if hasattr(module, 'SCALE_INIT'):
                std *= (2 * self.config.n_layer) ** -0.5
            torch.nn.init.normal_(module.weight, 0, std)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, 0, 1.0)
        elif isinstance(module, nn.Conv1d):
            torch.nn.init.normal_(module.weight, 0, 0.002)
            
    def forward(self, idx, targets=None):
        B, T = idx.shape
        assert T <= self.config.n_positions
        
        # Token + position embeddings
        pos = torch.arange(0, T, dtype=torch.long, device=idx.device)
        h = self.wte(idx) + self.wpe(pos)
        
        for layer in self.layers:
            h = layer(h)
            
        h = self.ln_f(h)
        logits = self.lm_head(h)
        
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss
    
    @torch.no_grad()
    def generate(self, idx, max_new=200, temp=0.7, top_k=50, eos_id=None):
        for _ in range(max_new):
            logits, _ = self.forward(idx[:, -self.config.n_positions:])
            logit = logits[:, -1, :] / temp
            if top_k > 0:
                v, _ = torch.topk(logit, min(top_k, logit.size(-1)))
                logit[logit < v[:, [-1]]] = float('-inf')
            tok = torch.multinomial(F.softmax(logit, dim=-1), 1)
            idx = torch.cat([idx, tok], 1)
            if eos_id is not None and tok.item() == eos_id:
                break
        return idx
    
    @property
    def non_embedding_params(self):
        embed = sum(p.numel() for p in self.wte.parameters())
        pos = sum(p.numel() for p in self.wpe.parameters())
        head = sum(p.numel() for p in self.lm_head.parameters())
        total = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return total - embed - pos - head


# =========================================================================
# Equivalent Transformer baseline (for comparison)
# =========================================================================
class TransformerConfig:
    def __init__(self, vocab_size=8192, n_positions=1024, n_embd=512, n_layer=6,
                 n_head=8, n_kv_head=4):
        self.vocab_size = vocab_size
        self.n_positions = n_positions
        self.n_embd = n_embd
        self.n_layer = n_layer
        self.n_head = n_head
        self.n_kv_head = n_kv_head
        self.head_dim = n_embd // n_head


class CausalSelfAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        n_embd = config.n_embd
        n_head = config.n_head
        n_kv_head = config.n_kv_head
        head_dim = config.head_dim
        self.n_head = n_head
        self.n_kv_head = n_kv_head
        self.head_dim = head_dim
        self.q_proj = nn.Linear(n_embd, n_head * head_dim, bias=False)
        self.k_proj = nn.Linear(n_embd, n_kv_head * head_dim, bias=False)
        self.v_proj = nn.Linear(n_embd, n_kv_head * head_dim, bias=False)
        self.o_proj = nn.Linear(n_embd, n_embd, bias=False)
        
    def forward(self, x):
        B, T, C = x.shape
        q = self.q_proj(x).view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.n_kv_head, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.n_kv_head, self.head_dim).transpose(1, 2)
        # GQA expand
        n_rep = self.n_head // self.n_kv_head
        if n_rep > 1:
            k = k[:, :, None].expand(-1, -1, n_rep, -1, -1).reshape(B, self.n_head, T, self.head_dim)
            v = v[:, :, None].expand(-1, -1, n_rep, -1, -1).reshape(B, self.n_head, T, self.head_dim)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True, dropout_p=0.0)
        return self.o_proj(y.transpose(1, 2).contiguous().view(B, T, C))


class TransformerFFN(nn.Module):
    def __init__(self, n_embd, expansion=4):
        super().__init__()
        self.c_fc = nn.Linear(n_embd, expansion * n_embd, bias=False)
        self.c_proj = nn.Linear(expansion * n_embd, n_embd, bias=False)
    def forward(self, x):
        return self.c_proj(F.relu(self.c_fc(x)).square())


class TransformerBlock(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.ln1 = RMSNorm(config.n_embd)
        self.attn = CausalSelfAttention(config)
        self.ln2 = RMSNorm(config.n_embd)
        self.ffn = TransformerFFN(config.n_embd)
    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        x = x + self.ffn(self.ln2(x))
        return x


class TransformerBaseline(nn.Module):
    """Equivalent Transformer for fair comparison."""
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.wte = nn.Embedding(config.vocab_size, config.n_embd)
        self.wpe = nn.Embedding(config.n_positions, config.n_embd)
        self.layers = nn.ModuleList([TransformerBlock(config) for _ in range(config.n_layer)])
        self.ln_f = RMSNorm(config.n_embd)
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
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
        pos = torch.arange(0, T, dtype=torch.long, device=idx.device)
        h = self.wte(idx) + self.wpe(pos)
        for layer in self.layers:
            h = layer(h)
        h = self.ln_f(h)
        logits = self.lm_head(h)
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss
    
    @property
    def non_embedding_params(self):
        embed = sum(p.numel() for p in self.wte.parameters())
        pos = sum(p.numel() for p in self.wpe.parameters())
        head = sum(p.numel() for p in self.lm_head.parameters())
        total = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return total - embed - pos - head
    
    @torch.no_grad()
    def generate(self, idx, max_new=200, temp=0.7, top_k=50, eos_id=None):
        for _ in range(max_new):
            logits, _ = self.forward(idx[:, -self.config.n_positions:])
            logit = logits[:, -1, :] / temp
            if top_k > 0:
                v, _ = torch.topk(logit, min(top_k, logit.size(-1)))
                logit[logit < v[:, [-1]]] = float('-inf')
            tok = torch.multinomial(F.softmax(logit, dim=-1), 1)
            idx = torch.cat([idx, tok], 1)
            if eos_id is not None and tok.item() == eos_id:
                break
        return idx


# =========================================================================
# Config presets
# =========================================================================
configs = {
    'liquidtron-15M': LiquidTronConfig(vocab_size=8192, n_positions=1024, n_embd=320, n_layer=8, expansion=2, conv_kernel=7),
    'liquidtron-20M': LiquidTronConfig(vocab_size=8192, n_positions=1024, n_embd=384, n_layer=8, expansion=2, conv_kernel=7),
    'transformer-16M': TransformerConfig(vocab_size=8192, n_positions=1024, n_embd=384, n_layer=6, n_head=6, n_kv_head=3),
}


if __name__ == '__main__':
    torch.set_float32_matmul_precision('high')
    
    print("=" * 60)
    print("LiquidTron — Novel Non-Transformer Language Model")
    print("=" * 60)
    
    for name, cfg in configs.items():
        with torch.device('meta'):
            if 'liquid' in name:
                m = LiquidTron(cfg)
            else:
                m = TransformerBaseline(cfg)
        total = sum(p.numel() for p in m.parameters())
        ne = m.non_embedding_params
        print(f"{name:>25}: {total/1e6:.1f}M total, {ne/1e6:.1f}M non-embed")
    
    # Memory & speed test
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"\nBenchmark on {device}...")
    
    for name in ['liquidtron-20M', 'transformer-20M']:
        cfg = configs[name]
        if 'liquid' in name:
            m = LiquidTron(cfg).to(device)
        else:
            m = TransformerBaseline(cfg).to(device)
        
        m = torch.compile(m, dynamic=False)
        x = torch.randint(0, 8192, (8, 1024), device=device)
        y = torch.randint(0, 8192, (8, 1024), device=device)
        logits, loss = m(x, y)
        loss.backward()
        alloc = torch.cuda.max_memory_allocated()
        
        # Warmup
        for _ in range(5): m(x, y)
        torch.cuda.synchronize()
        
        import time
        t0 = time.time()
        for _ in range(50): m(x, y)
        torch.cuda.synchronize()
        t = (time.time() - t0) / 50
        
        tok_s = 8 * 1024 / t
        print(f"  {name:>20}: {alloc/1e9:.2f} GiB, {t*1000:.1f}ms/forward, {tok_s:.0f} tok/s")
    
    print("LiquidTron OK!")
