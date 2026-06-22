"""
TRM model — Tiny Recursive Model for LeetCode code generation.

Based on paper: "Less is More: Recursive Reasoning with Tiny Networks" (2510.04871v1)

Architecture:
1. Embed input x (function signature)
2. Recurrent cell f_θ applied N times per token:
   - z_{t+1} = f_z(x, y_t, z_t) — latent state update
   - y_{t+1} = f_y(x, y_t, z_t) — answer update  
3. After N recursion steps, predict next token from final state

This gives N× the effective depth with the SAME parameters.
"""
import math, torch, torch.nn as nn, torch.nn.functional as F

class TRMCell(nn.Module):
    """
    TRM recurrent cell: processes (x, y_t, z_t) → (z_{t+1}, y_{t+1})
    
    x: embedded input (fixed, from problem description)
    y_t: current prediction state (evolves across recursion steps)
    z_t: latent reasoning state (evolves across recursion steps)
    
    Architecture: 2-layer MLP with residual connections
    """
    def __init__(self, d_model, d_latent=512, d_ff=1024):
        super().__init__()
        self.d = d_model
        self.dz = d_latent
        
        # Layer norms
        self.norm_x = nn.LayerNorm(d_model)
        self.norm_y = nn.LayerNorm(d_model)
        self.norm_z = nn.LayerNorm(d_latent)
        
        # Fuse x, y, z into combined representation
        self.fuse = nn.Linear(d_model + d_model + d_latent, d_ff)
        self.act = nn.GELU()
        
        # Update z (latent state)
        self.z_up = nn.Linear(d_ff, d_latent)
        
        # Update y (prediction state) 
        self.y_up = nn.Linear(d_ff, d_model)
        
        # Output projection for final answer
        self.out_proj = nn.Linear(d_model + d_latent, d_model)
    
    def forward(self, x, y, z):
        """Single recursion step.
        x: (B, D) — mean-pooled input
        y: (B, D) — current answer state
        z: (B, Dz) — current latent state
        Returns: (z_new, y_new)
        """
        # Normalize
        x_n = self.norm_x(x)
        y_n = self.norm_y(y)
        z_n = self.norm_z(z)
        
        # Fuse
        fused = torch.cat([x_n, y_n, z_n], dim=-1)
        h = self.act(self.fuse(fused))
        
        # Update z with residual
        dz = self.z_up(h)
        z_new = z + dz  # residual connection on latent
        
        # Update y with residual  
        dy = self.y_up(h)
        y_new = y + dy  # residual connection on answer
        
        return z_new, y_new
    
    def readout(self, y, z):
        """Read final answer from state."""
        out = self.out_proj(torch.cat([y, z], dim=-1))
        return out


class TRMModel(nn.Module):
    """
    Tiny Recursive Model for code generation.
    
    For each token position:
    1. Get input embedding (prefix tokens)
    2. Run TRMCell for N_recursion steps
    3. Predict next token from final state
    """
    
    def __init__(self, vocab_size=8192, d_model=512, d_latent=512, 
                 n_recursion=8, max_seq_len=1024):
        super().__init__()
        self.d = d_model
        self.dz = d_latent
        self.n_recursion = n_recursion
        
        # Embedding
        self.embed = nn.Embedding(vocab_size, d_model)
        self.pos_embed = nn.Parameter(torch.randn(1, max_seq_len, d_model) * 0.02)
        
        # TRM cell (reused across all recursion steps and all token positions!)
        self.cell = TRMCell(d_model, d_latent)
        
        # Output
        self.norm_out = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        
        # Share embeddings
        self.lm_head.weight = self.embed.weight
        
        self.max_seq_len = max_seq_len
    
    def forward(self, x, targets=None):
        B, N = x.shape
        
        # Embed input
        h = self.embed(x) * (self.d ** 0.5)
        h = h + self.pos_embed[:, :N, :]
        
        # Process each position with recursive refinement
        outputs = []
        for pos in range(N):
            # Get prefix: all tokens up to current position
            prefix = h[:, :pos+1, :]
            
            # Mean pool to get fixed-size input
            x_ctx = prefix.mean(dim=1)  # (B, D)
            
            # Initialize y and z
            y = torch.zeros_like(x_ctx)  # (B, D)
            z = torch.zeros(B, self.dz, device=x.device)  # (B, Dz)
            
            # Recursive refinement steps
            for _ in range(self.n_recursion):
                z, y = self.cell(x_ctx, y, z)
            
            # Read out next-token prediction
            out = self.cell.readout(y, z)  # (B, D)
            outputs.append(out)
        
        # Stack outputs
        out_h = torch.stack(outputs, dim=1)  # (B, N, D)
        out_h = self.norm_out(out_h)
        logits = self.lm_head(out_h)
        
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
            if x.size(1) > self.max_seq_len:
                x = x[:, -self.max_seq_len:]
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
# Parameter-counting test
# ---------------------------------------------------------------------------

if __name__ == '__main__':
    # 20M budget: 4.2M embed + 15.8M backbone
    # TRM: embed = 4.2M, cell ≈ 2 × (fuse: 512+512+512→1024 = 1.5M, 
    #      z_up: 1024→512 = 0.5M, y_up: 1024→512 = 0.5M, 
    #      norms: 3 × 512 = 1.5K, readout: 512+512→512 = 0.5M)
    #      Total per cell: ~3M
    # All recursion steps share the same cell → 3M total for reasoning!
    # Total: 4.2M + 3M + norms + head ≈ 7.5M — well under 20M!
    
    model = TRMModel(vocab_size=8192, d_model=512, d_latent=512, n_recursion=8)
    total = sum(p.numel() for p in model.parameters())
    embed = sum(p.numel() for p in model.embed.parameters())
    cell = sum(p.numel() for p in model.cell.parameters())
    print(f'TRM model: {total:,} ({total/1e6:.2f}M) total')
    print(f'  Embed: {embed:,} ({embed/1e6:.2f}M)')
    print(f'  Cell (shared across recursion): {cell:,} ({cell/1e6:.2f}M)')
    print(f'  Effective depth: {model.n_recursion} recursion steps per token')
    print(f'  Total params on RTX 5080: {total}, fit: {total < 16e9}')
    
    # Forward test
    x = torch.randint(0, 8192, (2, 32))
    tgt = torch.randint(0, 8192, (2, 32))
    logits, loss = model(x, targets=tgt)
    print(f'  Forward: {list(logits.shape)}, loss={loss.item():.4f}')
    
    # Generation test
    gen = model.generate(x[:, :16], max_new=16)
    print(f'  Generate: {list(gen.shape)}')
    
    # Recursion test: more recursion = better?
    print('\nRecursion depth test:')
    for r in [1, 2, 4, 8, 16]:
        m = TRMModel(d_model=512, d_latent=512, n_recursion=r)
        t = sum(p.numel() for p in m.parameters())
        _, l = m(x, targets=tgt)
        print(f'  n_recursion={r}: params={t/1e6:.2f}M, loss={l.item():.4f}')
