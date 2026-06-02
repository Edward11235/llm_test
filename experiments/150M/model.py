"""
150M GPT-2 style model incorporating nanochat-inspired ideas:
- RoPE (no learned position embeddings)
- Grouped-Query Attention (GQA)
- ReLU² activation
- QK RMSNorm
- Pre-LN with RMSNorm
- No bias in Linear layers
- Untied embedding / lm_head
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

class GQAAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.n_head = config.n_head
        self.n_kv_head = config.n_kv_head
        self.n_embd = config.n_embd
        self.head_dim = config.n_embd // config.n_head
        assert self.n_kv_head <= self.n_head and self.n_head % self.n_kv_head == 0
        self.q_proj = nn.Linear(self.n_embd, self.n_head * self.head_dim, bias=False)
        self.k_proj = nn.Linear(self.n_embd, self.n_kv_head * self.head_dim, bias=False)
        self.v_proj = nn.Linear(self.n_embd, self.n_kv_head * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.n_embd, self.n_embd, bias=False)
        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)

    def forward(self, x, cos, sin, mask=None):
        B, T, C = x.shape
        q = self.q_proj(x).view(B, T, self.n_head, self.head_dim)
        k = self.k_proj(x).view(B, T, self.n_kv_head, self.head_dim)
        v = self.v_proj(x).view(B, T, self.n_kv_head, self.head_dim)

        # RoPE
        q, k = apply_rotary(q, cos[:, :T], sin[:, :T]), apply_rotary(k, cos[:, :T], sin[:, :T])

        # QK norm
        q = self.q_norm(q) * 1.2
        k = self.k_norm(k) * 1.2

        # GQA: expand KV heads to match Q heads
        n_rep = self.n_head // self.n_kv_head
        k = k[:, :, None, :, :].expand(-1, -1, n_rep, -1, -1).reshape(B, T, self.n_head, self.head_dim)
        v = v[:, :, None, :, :].expand(-1, -1, n_rep, -1, -1).reshape(B, T, self.n_head, self.head_dim)

        # Standard causal attention (no FA3 on 5080)
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(self.head_dim))
        if mask is not None:
            att = att.masked_fill(mask[:, :, :T, :T] == 0, float('-inf'))
        att = F.softmax(att, dim=-1)
        y = (att @ v).transpose(1, 2).contiguous().view(B, T, C)
        return self.o_proj(y)

class MLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.c_fc = nn.Linear(config.n_embd, config.n_inner, bias=False)
        self.c_proj = nn.Linear(config.n_inner, config.n_embd, bias=False)

    def forward(self, x):
        return self.c_proj(F.relu(self.c_fc(x)).square())

class Block(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.ln_1 = RMSNorm(config.n_embd)
        self.attn = GQAAttention(config)
        self.ln_2 = RMSNorm(config.n_embd)
        self.mlp = MLP(config)

    def forward(self, x, cos, sin, mask):
        x = x + self.attn(self.ln_1(x), cos, sin, mask)
        x = x + self.mlp(self.ln_2(x))
        return x

class GPTConfig:
    def __init__(self, vocab_size=32768, n_positions=1024, n_embd=768, n_layer=16,
                 n_head=12, n_kv_head=3, n_inner=3072):
        self.vocab_size = vocab_size
        self.n_positions = n_positions
        self.n_embd = n_embd
        self.n_layer = n_layer
        self.n_head = n_head
        self.n_kv_head = n_kv_head
        self.n_inner = n_inner

class GPT(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.wte = nn.Embedding(config.vocab_size, config.n_embd)
        self.blocks = nn.ModuleList([Block(config) for _ in range(config.n_layer)])
        self.ln_f = RMSNorm(config.n_embd)
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
        # Causal mask (cached)
        mask = torch.tril(torch.ones(config.n_positions, config.n_positions))
        self.register_buffer('mask', mask.view(1, 1, config.n_positions, config.n_positions), persistent=False)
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
            torch.nn.init.normal_(module.weight, 0, 1.0)  # nanochat-style: std=1.0

    def param_count(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def forward(self, idx, targets=None, use_ckpt=False):
        B, T = idx.shape
        assert T <= self.config.n_positions, f"Sequence length {T} exceeds max {self.config.n_positions}"
        h = self.wte(idx)
        for block in self.blocks:
            if use_ckpt and self.training:
                h = torch.utils.checkpoint.checkpoint(block, h, self.cos, self.sin, self.mask, use_reentrant=False)
            else:
                h = block(h, self.cos, self.sin, self.mask)
        h = self.ln_f(h)
        logits = self.lm_head(h).float()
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


# ---------------------------------------------------------------------------
# Quick test
# ---------------------------------------------------------------------------
if __name__ == '__main__':
    c = GPTConfig()
    m = GPT(c)
    print(f"Model params: {m.param_count()/1e6:.1f}M")
    # Forward test
    x = torch.randint(0, c.vocab_size, (2, 128))
    y = torch.randint(0, c.vocab_size, (2, 128))
    logits, loss = m(x, y)
    print(f"Forward OK: logits {logits.shape}, loss {loss.item():.4f}")
    # Generate test
    gen = m.generate(x[:1, :10], max_new=20)
    print(f"Generate OK: {gen.shape}")
