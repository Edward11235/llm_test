"""
Complete Architecture Comparison: Mamba, Kalman, Ternary, LiquidTron, Transformer
=================================================================================
All architectures < 20M params, all sub-quadratic (except Transformer baseline).

Architectures:
1. MambaBlock  — Selective SSM with input-dependent dynamics (Mamba-style)
2. KalmanBlock — Kalman filter backbone: predict→observe→update (novel)
3. TernaryLT   — LiquidTron with ternary {-1,0,+1} weights via STE
4. LiquidTron  — LTC-Gate ODE backbone (existing)
5. Transformer — GQA attention (baseline)
"""
import math, torch, torch.nn as nn, torch.nn.functional as F

# =====================================================================
# Common Components
# =====================================================================
class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps
    def forward(self, x):
        return F.rms_norm(x, (x.size(-1),), self.weight, self.eps)

class GatedFFN(nn.Module):
    """Gated FFN with expansion=2 — param-efficient."""
    def __init__(self, n_embd, expansion=2):
        super().__init__()
        self.W_gate = nn.Linear(n_embd, expansion*n_embd, bias=False)
        self.W_up = nn.Linear(n_embd, expansion*n_embd, bias=False)
        self.W_down = nn.Linear(expansion*n_embd, n_embd, bias=False)
    def forward(self, x):
        return self.W_down(F.gelu(self.W_gate(x)) * self.W_up(x))

class CausalConv(nn.Module):
    """Causal depthwise convolution (local mixing, O(n·k))."""
    def __init__(self, n_embd, k=7):
        super().__init__()
        self.conv = nn.Conv1d(n_embd, n_embd, k, padding=k-1, groups=n_embd, bias=False)
    def forward(self, x):
        B,T,C=x.shape; x=x.permute(0,2,1); x=self.conv(x)[:,:,:T]; return x.permute(0,2,1)

# =====================================================================
# 1. MAMBA-STYLE BLOCK — Selective State Space Model
# =====================================================================
class MambaBlock(nn.Module):
    """
    Simplified selective SSM block (Mamba-inspired).
    
    Core idea: input-dependent dynamics via selective scan.
    h_t = A(x_t) * h_{t-1} + B(x_t) * x_t    ← state evolves based on input
    y_t = C(x_t) * h_t                        ← output based on state
    
    For simplicity, we use a sequential scan (not parallel).
    O(n·d²) total for the block, sub-quadratic in n.
    """
    def __init__(self, n_embd, d_state=16):
        super().__init__()
        self.d_state = d_state
        # Input projection: expand to d_state dimension for SSM
        self.W_in = nn.Linear(n_embd, d_state, bias=False)
        # Selective parameters (input-dependent)
        self.W_log_A = nn.Linear(d_state, d_state, bias=False)  # log A
        self.W_B = nn.Linear(d_state, d_state, bias=False)      # B
        self.W_C = nn.Linear(d_state, d_state, bias=False)      # C
        # Output: project back
        self.W_out = nn.Linear(d_state, n_embd, bias=False)
        # Gate
        self.W_gate = nn.Linear(n_embd, n_embd, bias=False)
        self.conv = CausalConv(n_embd, k=4)
        self.ln = RMSNorm(n_embd)
        
    def forward(self, x):
        B, T, C = x.shape
        # Local mixing
        x = x + self.conv(self.ln(x))
        gate = F.silu(self.W_gate(x))
        
        # Project to state dimension
        u = self.W_in(x)  # (B, T, d_state)
        
        # Selective scan over time
        h = torch.zeros(B, self.d_state, device=x.device)
        outputs = []
        for t in range(T):
            u_t = u[:, t]  # (B, d_state)
            log_A = self.W_log_A(u_t)
            B_t = self.W_B(u_t)
            C_t = self.W_C(u_t)
            A_t = torch.exp(-F.softplus(log_A))  # A in (0,1)
            
            h = A_t * h + B_t * u_t  # h_t = A*h_{t-1} + B*u_t
            y_t = C_t * h             # y_t = C*h_t
            outputs.append(y_t)
        
        ssm_out = torch.stack(outputs, dim=1)  # (B, T, d_state)
        out = self.W_out(ssm_out) * gate
        return out


# =====================================================================
# 2. KALMAN FILTER BLOCK — Predict→Observe→Update (NOVEL)
# =====================================================================
class KalmanBlock(nn.Module):
    """
    Kalman Filter Backbone for Language Models (novel contribution).
    
    Each token is processed as a Kalman update cycle:
    1. PREDICT: h_pred = A(h_prev) * h_prev + B * x_t
       - Predict next hidden state from previous state and current observation
    2. OBSERVE: innovation = x_t - C * h_pred
       - Difference between observed token and prediction
    3. UPDATE: K = σ(NN([x_t, h_pred])) — learned Kalman gain
       h_t = h_pred + K * innovation
       - Blend prediction and observation based on learned confidence
    
    From control theory: Kalman filter optimally combines prediction 
    and observation weighted by uncertainty. Our neural version learns
    the gain directly from data.
    
    Complexity: O(n·d²) — sub-quadratic in sequence length.
    """
    def __init__(self, n_embd):
        super().__init__()
        # Dynamics: A(h_prev) — how state evolves
        self.W_A = nn.Linear(n_embd, n_embd, bias=False)
        self.W_B = nn.Linear(n_embd, n_embd, bias=False)
        # Observation model: C
        self.W_C = nn.Linear(n_embd, n_embd, bias=False)
        # Kalman gain network: K = σ(MLP([x_t, h_pred]))
        self.W_K = nn.Linear(2*n_embd, n_embd, bias=False)
        # Output
        self.W_out = nn.Linear(n_embd, n_embd, bias=False)
        self.ln = RMSNorm(n_embd)
        
    def forward(self, x):
        B, T, C = x.shape
        h = torch.zeros(B, C, device=x.device)
        outputs = []
        
        for t in range(T):
            x_t = x[:, t]  # (B, C) — current observation
            
            # 1. PREDICT: h_pred = A(h_prev) * h_prev + B * x_t
            A_t = torch.sigmoid(self.W_A(h))  # dynamics weight ∈ (0,1)
            h_pred = A_t * h + self.W_B(x_t)   # state prediction
            
            # 2. OBSERVE: innovation = x_t - C * h_pred
            C_h = self.W_C(h_pred)
            innovation = x_t - torch.tanh(C_h)  # bounded innovation
            
            # 3. KALMAN GAIN: K = σ(NN([x_t, h_pred]))
            K = torch.sigmoid(self.W_K(torch.cat([x_t, h_pred], dim=-1)))
            
            # 4. UPDATE: h = h_pred + K * innovation
            h = h_pred + K * innovation
            
            outputs.append(h)
        
        hidden = torch.stack(outputs, dim=1)  # (B, T, C)
        return self.W_out(hidden)


# =====================================================================
# 3. TERNARY QUANTIZATION — BitNet b1.58-style
# =====================================================================
def ternary_weights(w):
    """Quantize weights to {-1, 0, +1} with STE. Clamped for stability."""
    scale = w.abs().mean().clamp(min=1e-6) * 0.7  # reduced scale factor
    w_q = torch.clamp(torch.round(w / scale), -1, 1)
    return w + (w_q - w).detach()  # STE

class TernaryLinear(nn.Module):
    """Linear layer with ternary weights during forward."""
    def __init__(self, in_f, out_f, bias=False):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(out_f, in_f) * 0.02)
        self.bias = nn.Parameter(torch.zeros(out_f)) if bias else None
    def forward(self, x):
        w_tern = ternary_weights(self.weight)
        return F.linear(x, w_tern, self.bias)

class TernaryLiquidBlock(nn.Module):
    """LiquidTron block with ternary weights (BitNet b1.58 style)."""
    def __init__(self, n_embd):
        super().__init__()
        self.ln1 = RMSNorm(n_embd)
        self.W_h = TernaryLinear(n_embd, n_embd)
        self.W_tau = TernaryLinear(n_embd, n_embd)
        self.conv = CausalConv(n_embd, k=7)
        self.ln2 = RMSNorm(n_embd)
        # FFN
        self.W_g = TernaryLinear(n_embd, 2*n_embd)
        self.W_u = TernaryLinear(n_embd, 2*n_embd)
        self.W_d = TernaryLinear(2*n_embd, n_embd)
        
    def forward(self, x):
        # Liquid gate with ternary weights
        residual = x
        x = self.ln1(x)
        h_val = self.W_h(x)
        tau = torch.sigmoid(self.W_tau(x))
        gate = 1 - torch.exp(-1.0 / (tau + 1e-6))
        x = residual + gate * torch.tanh(h_val) + (1 - gate) * x
        # Conv (not quantized — it's tiny)
        x = x + self.conv(self.ln2(x))
        # Gated FFN with ternary weights
        g = F.gelu(self.W_g(x))
        u = self.W_u(x)
        x = x + self.W_d(g * u)
        return x


# =====================================================================
# Model wrappers
# =====================================================================
class ArchConfig:
    def __init__(self, vocab_size=8192, n_positions=1024, n_embd=384, n_layer=8):
        self.vocab_size = vocab_size
        self.n_positions = n_positions
        self.n_embd = n_embd
        self.n_layer = n_layer

class ArchLM(nn.Module):
    """Wrapper for any block architecture."""
    def __init__(self, config, block_fn):
        super().__init__()
        self.config = config
        self.wte = nn.Embedding(config.vocab_size, config.n_embd)
        self.wpe = nn.Embedding(config.n_positions, config.n_embd)
        self.layers = nn.ModuleList([block_fn(config.n_embd) for _ in range(config.n_layer)])
        self.ln_f = RMSNorm(config.n_embd)
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
        self.apply(self._init_weights)
    
    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, 0, 0.02)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, 0, 1.0)
        elif isinstance(m, nn.Conv1d):
            nn.init.normal_(m.weight, 0, 0.002)
    
    def forward(self, idx, targets=None):
        B,T = idx.shape
        pos = torch.arange(T, device=idx.device)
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
    def generate(self, idx, max_new=200, temp=0.7, top_k=50):
        for _ in range(max_new):
            logits,_ = self.forward(idx[:,-self.config.n_positions:])
            logit = logits[:,-1,:]/temp
            if top_k>0:
                v,_=torch.topk(logit,min(top_k,logit.size(-1)))
                logit[logit<v[:,[-1]]]=float('-inf')
            tok = torch.multinomial(F.softmax(logit,dim=-1),1)
            idx = torch.cat([idx,tok],1)
        return idx
    
    @property
    def non_embedding_params(self):
        e=sum(p.numel() for p in self.wte.parameters())+sum(p.numel() for p in self.wpe.parameters())
        h=sum(p.numel() for p in self.lm_head.parameters())
        return sum(p.numel() for p in self.parameters() if p.requires_grad)-e-h


# =====================================================================
# Configs: all < 20M with n_embd=384, n_layer=8
# =====================================================================
ARCH_CONFIGS = {
    # Block constructor   Name                   n_embd  n_layer  Note
    'mamba':      (lambda d: MambaBlock(d, d_state=8),     'Mamba-SSM',    320, 8),
    'kalman':     (lambda d: KalmanBlock(d),               'Kalman-Filter',384, 8),
    'ternary':    (lambda d: TernaryLiquidBlock(d),        'Ternary-LT',   320, 8),
    # Existing for comparison
    'transformer':(lambda d: None,                         'Transformer',  384, 8),
}

# Build function
def build_model(arch_name, vocab_size=8192, n_positions=1024):
    if arch_name == 'transformer':
        from model import TransformerBaseline, TransformerConfig as TC
        cfg = TC(vocab_size=vocab_size, n_positions=n_positions, n_embd=384, n_layer=6, n_head=6, n_kv_head=3)
        return TransformerBaseline(cfg)
    
    block_fn, name, n_embd, n_layer = ARCH_CONFIGS[arch_name]
    if arch_name == 'mamba':
        n_embd = 320  # Keep under 20M
        cfg = ArchConfig(vocab_size, n_positions, n_embd, 8)
        block_fn = lambda d: MambaBlock(d, d_state=8)
    elif arch_name == 'ternary':
        n_embd = 320
        cfg = ArchConfig(vocab_size, n_positions, n_embd, 8)
        block_fn = lambda d: TernaryLiquidBlock(d)
    else:
        cfg = ArchConfig(vocab_size, n_positions, n_embd, 8)
    
    return ArchLM(cfg, block_fn)


# =====================================================================
# Test
# =====================================================================
if __name__ == '__main__':
    for name in ARCH_CONFIGS:
        try:
            m = build_model(name)
            p = sum(p.numel() for p in m.parameters())/1e6
            ne = m.non_embedding_params/1e6
            print(f'{name:20s}: {p:.2f}M total, {ne:.2f}M non-embed {"✅" if p<20 else "❌"}')
        except Exception as e:
            print(f'{name:20s}: FAILED — {e}')
    
    # Forward test
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f'\nForward tests on {device}...')
    for name in ['kalman', 'mamba', 'ternary']:
        try:
            m = build_model(name).to(device)
            x = torch.randint(0,8192,(2,256),device=device)
            y = torch.randint(0,8192,(2,256),device=device)
            l,ls = m(x,targets=y); ls.backward()
            mem = torch.cuda.max_memory_allocated()
            torch.cuda.reset_peak_memory_stats()
            print(f'  {name:15s}: loss={ls.item():.3f}, memory={mem/1e9:.2f} GiB')
        except Exception as e:
            print(f'  {name:15s}: FAILED — {str(e)[:60]}')
