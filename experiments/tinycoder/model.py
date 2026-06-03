"""
TinyCoder — 50M Python Code Model
==================================
Hybrid GatedConv + GQA backbone with code-optimized 8K vocab.
Designed for fast training on RTX 5080.

Architecture: CCACCCAC (6 conv + 2 attention), StandardFF (ReLU²)
Params: ~50M total with 8K vocab, 1024 context
"""
import math, torch, torch.nn as nn, torch.nn.functional as F

class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps
    def forward(self, x):
        return F.rms_norm(x, (x.size(-1),), self.weight, self.eps)

def precompute_rotary(seq_len, head_dim, base=10000.0, device=None):
    theta = 1.0 / (base ** (torch.arange(0, head_dim, 2, device=device).float() / head_dim))
    pos = torch.arange(seq_len, device=device).float()
    freqs = torch.outer(pos, theta)
    cos = freqs.cos()[None, :, None, :]
    sin = freqs.sin()[None, :, None, :]
    return cos, sin

def apply_rotary(x, cos, sin):
    assert x.ndim == 4
    d = x.shape[3] // 2
    x1, x2 = x[..., :d], x[..., d:]
    y1 = x1 * cos + x2 * sin
    y2 = x1 * (-sin) + x2 * cos
    return torch.cat([y1, y2], 3)

class GatedConvBlock(nn.Module):
    def __init__(self, n_embd, kernel_size=3):
        super().__init__()
        self.c_fc = nn.Linear(n_embd, 3 * n_embd, bias=False)
        self.conv = nn.Conv1d(n_embd, n_embd, kernel_size=kernel_size,
                              padding=kernel_size - 1, groups=n_embd, bias=False)
        self.c_proj = nn.Linear(n_embd, n_embd, bias=False)
    def forward(self, x):
        B, T, C = x.shape
        x_proj = self.c_fc(x)
        B_g, C_g, h_tilde = x_proj.chunk(3, dim=-1)
        y = torch.sigmoid(B_g) * h_tilde
        y = y.permute(0, 2, 1); y = self.conv(y); y = y[:, :, :T]; y = y.permute(0, 2, 1)
        z = torch.sigmoid(C_g) * y
        return self.c_proj(z)

class GQAAttention(nn.Module):
    def __init__(self, n_embd, n_head, n_kv_head):
        super().__init__()
        self.n_head = n_head
        self.n_kv_head = n_kv_head
        self.head_dim = n_embd // n_head
        assert n_kv_head <= n_head and n_head % n_kv_head == 0
        self.q_proj = nn.Linear(n_embd, n_head * self.head_dim, bias=False)
        self.k_proj = nn.Linear(n_embd, n_kv_head * self.head_dim, bias=False)
        self.v_proj = nn.Linear(n_embd, n_kv_head * self.head_dim, bias=False)
        self.o_proj = nn.Linear(n_embd, n_embd, bias=False)
        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)

    def forward(self, x, cos, sin):
        B, T, C = x.shape
        q = self.q_proj(x).view(B, T, self.n_head, self.head_dim)
        k = self.k_proj(x).view(B, T, self.n_kv_head, self.head_dim)
        v = self.v_proj(x).view(B, T, self.n_kv_head, self.head_dim)
        q = apply_rotary(q, cos[:, :T], sin[:, :T])
        k = apply_rotary(k, cos[:, :T], sin[:, :T])
        q = self.q_norm(q) * 1.2
        k = self.k_norm(k) * 1.2
        n_rep = self.n_head // self.n_kv_head
        if n_rep > 1:
            k = k[:, :, None, :, :].expand(-1, -1, n_rep, -1, -1).reshape(B, T, self.n_head, self.head_dim)
            v = v[:, :, None, :, :].expand(-1, -1, n_rep, -1, -1).reshape(B, T, self.n_head, self.head_dim)
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        y = F.scaled_dot_product_attention(
            q.contiguous(), k.contiguous(), v.contiguous(),
            attn_mask=None, dropout_p=0.0, is_causal=True,
            scale=1.0 / math.sqrt(self.head_dim),
        )
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.o_proj(y)

class StandardFF(nn.Module):
    def __init__(self, n_embd, expansion=4):
        super().__init__()
        self.c_fc = nn.Linear(n_embd, expansion * n_embd, bias=False)
        self.c_proj = nn.Linear(expansion * n_embd, n_embd, bias=False)
    def forward(self, x):
        return self.c_proj(F.relu(self.c_fc(x)).square())

class HybridBlock(nn.Module):
    def __init__(self, n_embd, n_head, n_kv_head, layer_type='C'):
        super().__init__()
        self.layer_type = layer_type
        self.mixer = GatedConvBlock(n_embd) if layer_type == 'C' else GQAAttention(n_embd, n_head, n_kv_head)
        self.ff = StandardFF(n_embd)
        self.ln1 = RMSNorm(n_embd)
        self.ln2 = RMSNorm(n_embd)

    def forward(self, x, cos, sin):
        if self.layer_type == 'A':
            x = x + self.mixer(self.ln1(x), cos, sin)
        else:
            x = x + self.mixer(self.ln1(x))
        x = x + self.ff(self.ln2(x))
        return x

# ---------------------------------------------------------------------------
# Configs
# ---------------------------------------------------------------------------
class TinyCoderConfig:
    def __init__(self, vocab_size=8192, n_positions=1024, n_embd=512, n_layer=8,
                 n_head=8, n_kv_head=4, layout="CCACCCAC"):
        self.vocab_size = vocab_size
        self.n_positions = n_positions
        self.n_embd = n_embd
        self.n_layer = n_layer
        self.n_head = n_head
        self.n_kv_head = n_kv_head
        self.head_dim = n_embd // n_head
        self.layout = layout

class TinyCoder(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.wte = nn.Embedding(config.vocab_size, config.n_embd)
        layout = config.layout
        layers = []
        for i in range(config.n_layer):
            layers.append(HybridBlock(config.n_embd, config.n_head, config.n_kv_head, layout[i % len(layout)]))
        self.layers = nn.ModuleList(layers)
        self.ln_f = RMSNorm(config.n_embd)
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
        cos, sin = precompute_rotary(config.n_positions * 2, config.head_dim)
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
        elif isinstance(module, nn.Conv1d):
            torch.nn.init.normal_(module.weight, 0, 0.002)

    def forward(self, idx, targets=None):
        B, T = idx.shape
        assert T <= self.config.n_positions
        h = self.wte(idx)
        for layer in self.layers:
            h = layer(h, self.cos, self.sin)
        h = self.ln_f(h)
        logits = self.lm_head(h)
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

    @property
    def non_embedding_params(self):
        embed = sum(p.numel() for p in self.wte.parameters())
        head = sum(p.numel() for p in self.lm_head.parameters())
        return sum(p.numel() for p in self.parameters() if p.requires_grad) - embed - head

# Configs
configs = {
    '50M': TinyCoderConfig(vocab_size=8192, n_positions=1024, n_embd=512, n_layer=8, n_head=8, n_kv_head=4, layout="CCACCCAC"),
    '35M': TinyCoderConfig(vocab_size=8192, n_positions=1024, n_embd=384, n_layer=8, n_head=6, n_kv_head=3, layout="CCACCCAC"),
    '75M': TinyCoderConfig(vocab_size=8192, n_positions=1024, n_embd=640, n_layer=10, n_head=8, n_kv_head=4, layout="CCACCCACCAAC"),
}

if __name__ == '__main__':
    for name, cfg in configs.items():
        with torch.device('meta'):
            m = TinyCoder(cfg)
        total = sum(p.numel() for p in m.parameters())
        ne = m.non_embedding_params
        print(f"TinyCoder-{name:>4}: {total/1e6:.1f}M total, {ne/1e6:.1f}M non-embedding | layout={cfg.layout}")
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    torch.cuda.empty_cache()
    print(f"\nMemory test on {device}...")
    m = TinyCoder(configs['50M']).to(device)
    x = torch.randint(0, 8192, (16, 1024), device=device)
    y = torch.randint(0, 8192, (16, 1024), device=device)
    logits, loss = m(x, y)
    loss.backward()
    alloc = torch.cuda.max_memory_allocated()
    print(f"  50M B=16 T=1024 + backward: {alloc/1e9:.2f} GiB")
    print("TinyCoder OK!")
