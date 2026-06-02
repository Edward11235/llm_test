"""
LiquidLM — Language Model with Liquid CfC Blocks
=================================================
Integrates Closed-form Continuous-time (CfC) cells into a language model.
Each layer pairs a CfC RNN block with an MLP, giving the model
continuous-time ODE-inspired dynamics per token.

Architecture:
    Embedding → Norm → [CfC Block → Norm → MLP] × N → Norm → LM Head

The CfC processes tokens as an RNN (hidden state propagated through time),
providing liquid-style gating with learned time constants per neuron.

Reference: Hasani et al. "Closed-form Continuous-time Neural Networks" (2022)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from ncps.torch import CfC, LTC


def norm(x):
    return F.rms_norm(x, (x.size(-1),))


class LiquidBlock(nn.Module):
    """One layer of the Liquid LM: CfC RNN + MLP with pre-norm."""
    
    def __init__(self, n_embd, layer_idx, backbone_units=256, backbone_layers=1, mix_mem=True):
        super().__init__()
        self.layer_idx = layer_idx
        
        # CfC RNN: processes (B, T, E) → (B, T, E) with hidden state
        self.cfc = CfC(
            n_embd, n_embd,
            batch_first=True,
            return_sequences=True,
            mixed_memory=mix_mem,
            backbone_units=backbone_units,
            backbone_layers=backbone_layers,
            backbone_dropout=0.0,
        )
        
        # MLP: ReLU² activation (nanochat-style)
        self.c_fc = nn.Linear(n_embd, 4 * n_embd, bias=False)
        self.c_proj = nn.Linear(4 * n_embd, n_embd, bias=False)
    
    def forward(self, x, hidden=None):
        # Pre-norm for CfC
        x = x + self._apply_cfc(norm(x), hidden)
        # Pre-norm for MLP
        x = x + self._apply_mlp(norm(x))
        return x
    
    def _apply_cfc(self, x, hidden):
        B, T, E = x.shape
        if hidden is None:
            h0 = torch.zeros(B, self.cfc.state_size, device=x.device)
            if getattr(self.cfc, 'use_mixed', True):
                hidden = (h0, torch.zeros_like(h0))
            else:
                hidden = h0
        
        out, new_hidden = self.cfc(x, hidden)
        return out
    
    def _apply_mlp(self, x):
        h = self.c_fc(x)
        h = F.relu(h).square()
        h = self.c_proj(h)
        return h


class LiquidLM(nn.Module):
    """
    Liquid Language Model.
    
    Uses CfC RNN blocks for sequence processing instead of attention.
    Each layer processes tokens as a continuous-time liquid RNN.
    """
    
    def __init__(self, vocab_size=32768, n_embd=768, n_layer=12, 
                 max_seq_len=2048, backbone_units=256, backbone_layers=1, 
                 mix_mem=True):
        super().__init__()
        self.n_embd = n_embd
        self.n_layer = n_layer
        self.max_seq_len = max_seq_len
        self.vocab_size = vocab_size
        
        # Token embedding
        self.wte = nn.Embedding(vocab_size, n_embd)
        
        # Liquid layers: each has CfC RNN + MLP
        self.layers = nn.ModuleList([
            LiquidBlock(n_embd, i, backbone_units, backbone_layers, mix_mem)
            for i in range(n_layer)
        ])
        
        # Output
        self.ln_f = nn.LayerNorm(n_embd)
        self.lm_head = nn.Linear(n_embd, vocab_size, bias=False)
        
        # Initialize
        self.apply(self._init_weights)
    
    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, 0, 0.02)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, 0, 1.0)
    
    def forward(self, idx, targets=None):
        B, T = idx.shape
        assert T <= self.max_seq_len
        
        # Embed
        x = self.wte(idx)  # (B, T, E)
        x = norm(x)
        
        # Process through liquid layers with fresh hidden state per call
        for layer in self.layers:
            x = layer(x, hidden=None)
        
        # Final norm
        x = self.ln_f(x)
        
        # Project to vocab
        logits = self.lm_head(x).float()
        
        # Compute loss
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        
        return logits, loss
    
    @torch.no_grad()
    def generate(self, idx, max_new=200, temp=0.7, top_k=50):
        """Naive autoregressive generation."""
        for _ in range(max_new):
            logits, _ = self.forward(idx[:, -self.max_seq_len:])
            logit = logits[:, -1, :] / temp
            if top_k > 0:
                v, _ = torch.topk(logit, min(top_k, logit.size(-1)))
                logit[logit < v[:, [-1]]] = float('-inf')
            tok = torch.multinomial(F.softmax(logit, dim=-1), 1)
            idx = torch.cat([idx, tok], 1)
        return idx


# Test
if __name__ == '__main__':
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = LiquidLM(vocab_size=32768, n_embd=512, n_layer=6).to(device)
    x = torch.randint(0, 32768, (2, 128), device=device)
    y = torch.randint(0, 32768, (2, 128), device=device)
    logits, loss = model(x, y)
    print(f'LiquidLM: {sum(p.numel() for p in model.parameters())/1e6:.1f}M params')
    print(f'Forward: loss={loss.item():.4f}')
    
    # Benchmark speed
    import time
    for _ in range(5):
        logits, _ = model(x, y)
    torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(10):
        logits, _ = model(x, y)
    torch.cuda.synchronize()
    t = (time.time() - t0) / 10
    print(f'Speed: {t*1000:.1f}ms per forward, {2*128/t:.0f} tok/s')
