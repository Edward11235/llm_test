"""
TRM model v2 — Fully parallel position processing.

Instead of looping over positions (O(N × n_recursion)), compute
prefix means for all positions simultaneously via cumulative sum,
then process all positions in parallel (O(n_recursion)).
"""
import math, torch, torch.nn as nn, torch.nn.functional as F

class TRMCell(nn.Module):
    """TRM cell — processes all positions in parallel."""
    def __init__(self, d_model, d_latent=512, d_ff=1024):
        super().__init__()
        self.norm_x = nn.LayerNorm(d_model)
        self.norm_y = nn.LayerNorm(d_model)
        self.norm_z = nn.LayerNorm(d_latent)
        self.fuse = nn.Linear(d_model + d_model + d_latent, d_ff)
        self.act = nn.GELU()
        self.z_up = nn.Linear(d_ff, d_latent)
        self.y_up = nn.Linear(d_ff, d_model)
        self.drop = nn.Dropout(0.1)
    
    def forward(self, x, y, z):
        """x: (B, N, D), y: (B, N, D), z: (B, N, Dz) -> z_new, y_new"""
        xn = self.norm_x(x); yn = self.norm_y(y); zn = self.norm_z(z)
        fused = torch.cat([xn, yn, zn], dim=-1)
        h = self.act(self.fuse(fused))
        h = self.drop(h)
        z_new = z + self.z_up(h)
        y_new = y + self.y_up(h)
        return z_new, y_new
    
    def readout(self, y, z, d_out):
        """y: (B, N, D), z: (B, N, Dz) -> (B, N, d_out)"""
        return nn.Linear(y.size(-1) + z.size(-1), d_out, device=y.device)(torch.cat([y, z], dim=-1))


class TRMModel(nn.Module):
    """Parallel TRM for code generation."""
    def __init__(self, vocab_size=8192, d_model=512, d_latent=384, 
                 n_recursion=8, d_ff=1024, max_seq_len=1024):
        super().__init__()
        self.d = d_model
        self.dz = d_latent
        self.n_recursion = n_recursion
        
        self.embed = nn.Embedding(vocab_size, d_model)
        self.pos_embed = nn.Parameter(torch.randn(1, max_seq_len, d_model) * 0.02)
        self.cell = TRMCell(d_model, d_latent, d_ff)
        
        self.norm_out = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.lm_head.weight = self.embed.weight
        
        # Learnable readout projection
        self.readout_proj = nn.Linear(d_model + d_latent, d_model)
    
    def forward(self, x, targets=None):
        B, N = x.shape
        h = self.embed(x) * (self.d ** 0.5) + self.pos_embed[:, :N, :]
        
        # Compute prefix means for ALL positions in parallel
        # ctx[i] = mean of h[:, :i+1, :]
        cumsum = torch.cumsum(h, dim=1)  # (B, N, D)
        counts = torch.arange(1, N+1, device=x.device).float().view(1, N, 1)  # (1, N, 1)
        ctx = cumsum / counts  # (B, N, D)
        
        # Initialize y and z for all positions
        y = torch.zeros_like(ctx)
        z = torch.zeros(B, N, self.dz, device=x.device)
        
        # Recursive refinement — ALL positions in parallel
        for _ in range(self.n_recursion):
            z, y = self.cell(ctx, y, z)
        
        # Readout
        out = self.readout_proj(torch.cat([y, z], dim=-1))  # (B, N, D)
        out = self.norm_out(out)
        logits = self.lm_head(out)
        
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)),
                                   targets.view(-1), ignore_index=-1)
            return logits, loss
        return logits
    
    @torch.no_grad()
    def generate(self, x, max_new=100, temp=0.5, top_k=20):
        for _ in range(max_new):
            if x.size(1) > 1024: x = x[:, -1024:]
            logits = self.forward(x)
            logits = logits[:, -1, :]
            if top_k > 0:
                vals, _ = torch.topk(logits, top_k)
                logits[logits < vals[:, -1:]] = -float('inf')
            probs = F.softmax(logits / temp, dim=-1)
            next_token = torch.multinomial(probs, 1)
            x = torch.cat([x, next_token], dim=1)
        return x


if __name__ == '__main__':
    model = TRMModel(n_recursion=8).cuda()
    t = sum(p.numel() for p in model.parameters())
    print(f'TRM v2: {t:,} ({t/1e6:.2f}M) params')
    
    import time
    x = torch.randint(0, 8192, (4, 128)).cuda()
    y = torch.randint(0, 8192, (4, 128)).cuda()
    
    for _ in range(5): _, l = model(x, targets=y)
    torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(50): _, l = model(x, targets=y)
    torch.cuda.synchronize()
    print(f'Speed: {(time.time()-t0)/50*1000:.1f}ms/step, loss={l.item():.4f}')
    
    gen = model.generate(x[:, :16], max_new=16)
    print(f'Generate: {list(gen.shape)}')
