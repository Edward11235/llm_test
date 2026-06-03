"""
Fourier Neural Mixer (FNM)
==========================
A non-Transformer backbone architecture inspired by Neural PDE / Fourier Neural Operator.

Core idea: replace attention with the Fourier Transform.
The FFT is an integral transform — every frequency coefficient is computed from ALL 
tokens simultaneously. This gives global mixing in O(N log N) instead of O(N²).

Unlike FNet which uses a fixed FFT + ReLU, this architecture:
1. Uses LEARNED frequency-domain filters (amplitude + phase per frequency)
2. Preserves only the most important frequency modes (low-pass / band-pass)
3. Stacks multiple FFT blocks with per-token FFNs for nonlinearity

Parameter efficiency: the frequency filter is just (n_modes × d_model × 2) per block,
which is tiny (~16K for n_modes=16, d=512).

Complexity: O(N log N + N·d·n_modes) per block, vs O(N²·h) for attention.
At N=1024: ~10K ops (FNM) vs ~1M ops (attention) — 100x cheaper.

Inspiration: Neural Fourier Operator (Li et al., 2020), FNet (Lee-Thorp et al., 2022),
Spectral methods for PDEs, Signal Processing.
"""
import math, torch, torch.nn as nn, torch.nn.functional as F

# ---------------------------------------------------------------------------
# Fourier Block
# ---------------------------------------------------------------------------

class FourierBlock(nn.Module):
    """
    Token mixing via learned Fourier-domain filtering.
    
    Forward: x → FFT → learnable filter (complex) → IFFT → residual → FFN
    The FFT provides global mixing. The filter selects informative frequencies.
    """
    
    def __init__(self, d_model, d_ff=2048, n_modes=16, dropout=0.1):
        super().__init__()
        self.d = d_model
        self.n_modes = n_modes
        
        # Learnable frequency-domain filter (amplitude + phase per mode per channel)
        # rfft gives N//2 + 1 frequencies, we keep only n_modes of them
        self.freq_filter_real = nn.Parameter(torch.randn(n_modes, d_model) * 0.02)
        self.freq_filter_imag = nn.Parameter(torch.randn(n_modes, d_model) * 0.02)
        
        # Learnable bias in frequency domain
        self.freq_bias_real = nn.Parameter(torch.zeros(n_modes, d_model))
        self.freq_bias_imag = nn.Parameter(torch.zeros(n_modes, d_model))
        
        # Gating: which frequencies to keep (learned soft mask)
        self.freq_gate = nn.Parameter(torch.ones(n_modes))
        
        # Per-token FFN (reaction term / nonlinear processing)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout)
        )
        
        # Norms
        self.norm_in = nn.LayerNorm(d_model)
        self.norm_out = nn.LayerNorm(d_model)
        
        # Learnable scale for stable training
        self.scale = nn.Parameter(torch.tensor(0.1))
    
    def forward(self, x):
        B, N, D = x.shape
        
        # FFT along sequence dimension
        x_fft = torch.fft.rfft(x, dim=1)  # (B, N//2+1, D) complex
        
        # Number of frequency components from rfft
        n_freq = x_fft.shape[1]
        k = min(self.n_modes, n_freq)
        
        # Create complex filter: (real + bias_real) + i·(imag + bias_imag)
        filter_real = self.freq_filter_real[:k] + self.freq_bias_real[:k]  # (k, D)
        filter_imag = self.freq_filter_imag[:k] + self.freq_bias_imag[:k]
        freq_filter = torch.complex(filter_real, filter_imag)  # (k, D)
        
        # Gate: how much to keep of each frequency
        gate = torch.sigmoid(self.freq_gate[:k])  # (k,)
        
        # Apply filter: keep first k modes with learned filter + gate, zero out rest
        filtered = torch.zeros_like(x_fft)
        filtered[:, :k] = x_fft[:, :k] * freq_filter.unsqueeze(0) * gate.unsqueeze(0).unsqueeze(-1)
        
        # Inverse FFT
        x_mix = torch.fft.irfft(filtered, n=N, dim=1)  # (B, N, D)
        
        # Residual + norm + FFN
        x = self.norm_in(x + self.scale * x_mix)
        x = x + self.ffn(x)
        x = self.norm_out(x)
        
        return x


# ---------------------------------------------------------------------------
# Hierarchical Fourier Block (multi-scale)
# ---------------------------------------------------------------------------

class HierarchicalFourierBlock(nn.Module):
    """
    Processes sequence at multiple frequency scales.
    Low frequencies = coarse structure, high frequencies = fine details.
    Each scale has its own filter.
    """
    
    def __init__(self, d_model, d_ff=2048, n_scales=3, modes_per_scale=8, dropout=0.1):
        super().__init__()
        self.n_scales = n_scales
        self.modes_per_scale = modes_per_scale
        
        # Separate filter per scale
        self.filters = nn.ModuleList()
        for s in range(n_scales):
            n_modes = modes_per_scale * (s + 1)  # more modes at higher scales
            filt_real = nn.Parameter(torch.randn(n_modes, d_model) * 0.02)
            filt_imag = nn.Parameter(torch.randn(n_modes, d_model) * 0.02)
            gate = nn.Parameter(torch.ones(n_modes))
            self.filters.append(nn.ParameterDict({
                'real': filt_real, 'imag': filt_imag, 'gate': gate
            }))
        
        # Scale mixing: combine outputs from different scales
        self.scale_mix = nn.Parameter(torch.ones(n_scales) / n_scales)
        
        # FFN + norms
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff), nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model), nn.Dropout(dropout)
        )
        self.norm_in = nn.LayerNorm(d_model)
        self.norm_out = nn.LayerNorm(d_model)
        self.scale_factor = nn.Parameter(torch.tensor(0.1))
    
    def forward(self, x):
        B, N, D = x.shape
        x_fft = torch.fft.rfft(x, dim=1)  # (B, M, D)
        n_freq = x_fft.shape[1]
        
        # Process each scale
        scale_outputs = []
        for s, filt in enumerate(self.filters):
            k = min(filt['real'].shape[0], n_freq)
            gate = torch.sigmoid(filt['gate'][:k])
            freq_filter = torch.complex(filt['real'][:k], filt['imag'][:k])
            
            filtered = torch.zeros_like(x_fft)
            filtered[:, :k] = x_fft[:, :k] * freq_filter.unsqueeze(0) * gate.unsqueeze(0).unsqueeze(-1)
            scale_out = torch.fft.irfft(filtered, n=N, dim=1)
            scale_outputs.append(scale_out)
        
        # Combine scales with learned weights
        weights = torch.softmax(self.scale_mix, dim=0)
        x_mix = sum(w * out for w, out in zip(weights, scale_outputs))
        
        x = self.norm_in(x + self.scale_factor * x_mix)
        x = x + self.ffn(x)
        x = self.norm_out(x)
        return x


# ---------------------------------------------------------------------------
# 1D Convolutional Mixer (alternative — local mixing only)
# ---------------------------------------------------------------------------

class ConvMixerBlock(nn.Module):
    """
    Pure convolutional mixing — DEPTHWISE convolution over sequence dimension.
    O(k·d) where k is kernel size. Multiple stacked blocks give increasing receptive field.
    Inspired by ConvNeXt, but applied to sequence.
    """
    
    def __init__(self, d_model, d_ff=2048, kernel_size=7, dropout=0.1):
        super().__init__()
        # Depthwise conv over sequence dimension (each channel mixed independently)
        self.conv = nn.Conv1d(d_model, d_model, kernel_size=kernel_size,
                              padding=kernel_size//2, groups=d_model, bias=False)
        # Pointwise: channel mixing after depthwise
        self.pw = nn.Linear(d_model, d_model)
        
        # Learnable gating for the conv output
        self.gate = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.Sigmoid()
        )
        
        self.norm_conv = nn.LayerNorm(d_model)
        self.norm_ffn = nn.LayerNorm(d_model)
        
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff), nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model), nn.Dropout(dropout)
        )
    
    def forward(self, x):
        B, N, D = x.shape
        
        # Depthwise conv (B, D, N) → (B, D, N) — local sequence mixing per channel
        x_conv = self.conv(x.transpose(1, 2)).transpose(1, 2)  # (B, N, D)
        
        # Gating
        x_conv = x_conv * self.gate(x)
        
        # Pointwise channel mixing
        x_conv = self.pw(x_conv)
        
        x = self.norm_conv(x + x_conv)
        x = x + self.ffn(x)
        x = self.norm_ffn(x)
        return x


# ---------------------------------------------------------------------------
# Fourier Neural Mixer — Full Model
# ---------------------------------------------------------------------------

class FNMConfig:
    def __init__(self, **kwargs):
        for k, v in kwargs.items():
            setattr(self, k, v)

configs = {
    'fnm-20M': FNMConfig(
        vocab_size=8192, d_model=512, d_ff=2048,
        n_layers=6, max_seq_len=1024,
        mixer_type='fourier', n_modes=16,
        dropout=0.1, share_embeddings=True,
    ),
    'fnm-hierarchical': FNMConfig(
        vocab_size=8192, d_model=512, d_ff=2048,
        n_layers=6, max_seq_len=1024,
        mixer_type='hierarchical_fourier',
        n_scales=3, modes_per_scale=8,
        dropout=0.1, share_embeddings=True,
    ),
    'fnm-conv-20M': FNMConfig(
        vocab_size=8192, d_model=512, d_ff=2048,
        n_layers=6, max_seq_len=1024,
        mixer_type='conv', kernel_size=15,
        dropout=0.1, share_embeddings=True,
    ),
    'fnm-hybrid': FNMConfig(
        vocab_size=8192, d_model=512, d_ff=2048,
        n_layers=6, max_seq_len=1024,
        mixer_type='hybrid', n_modes=8, kernel_size=15,
        dropout=0.1, share_embeddings=True,
    ),
}


class FourierNeuralMixer(nn.Module):
    """
    Fourier Neural Mixer — a non-Transformer LLM backbone.
    
    Replaces attention with Fourier-domain mixing (global, O(N log N)).
    Composed of stacked blocks, each with:
      1. Fourier mixer (global mixing via learned frequency filter)
      2. Per-token FFN (nonlinear processing)
    """
    
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        
        self.embed = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.embed_drop = nn.Dropout(cfg.dropout)
        
        # Position encoding: sinusoidal (no learned params needed)
        pos = torch.zeros(1, cfg.max_seq_len, cfg.d_model)
        for p in range(cfg.max_seq_len):
            for i in range(cfg.d_model):
                if i % 2 == 0:
                    pos[0, p, i] = math.sin(p / (10000 ** (i / cfg.d_model)))
                else:
                    pos[0, p, i] = math.cos(p / (10000 ** ((i-1) / cfg.d_model)))
        self.register_buffer('pos_embed', pos)
        
        # Blocks
        self.blocks = nn.ModuleList()
        for _ in range(cfg.n_layers):
            if cfg.mixer_type == 'fourier':
                mixer = FourierBlock(cfg.d_model, cfg.d_ff, cfg.n_modes, cfg.dropout)
            elif cfg.mixer_type == 'hierarchical_fourier':
                mixer = HierarchicalFourierBlock(
                    cfg.d_model, cfg.d_ff, 
                    cfg.n_scales, cfg.modes_per_scale, cfg.dropout
                )
            elif cfg.mixer_type == 'conv':
                mixer = ConvMixerBlock(cfg.d_model, cfg.d_ff, cfg.kernel_size, cfg.dropout)
            elif cfg.mixer_type == 'hybrid':
                # Fourier for global + Conv for local
                n_fourier_layers = cfg.n_layers // 2
                if len(self.blocks) < n_fourier_layers:
                    mixer = FourierBlock(cfg.d_model, cfg.d_ff, cfg.n_modes, cfg.dropout)
                else:
                    mixer = ConvMixerBlock(cfg.d_model, cfg.d_ff, cfg.kernel_size, cfg.dropout)
            self.blocks.append(mixer)
        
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
# Test
# ---------------------------------------------------------------------------

if __name__ == '__main__':
    for name, cfg in configs.items():
        if name == 'fnm-hybrid':
            continue  # tested separately
        model = FourierNeuralMixer(cfg)
        total = sum(p.numel() for p in model.parameters())
        print(f'\n{name}: {total:,} params ({total/1e6:.2f}M)')
        
        x = torch.randint(0, cfg.vocab_size, (2, 128))
        tgt = torch.randint(0, cfg.vocab_size, (2, 128))
        logits, loss = model(x, targets=tgt)
        gen = model.generate(x[:, :32], max_new=16)
        print(f'  Forward: {logits.shape}, loss={loss:.4f}, gen={gen.shape}')
        
        if hasattr(model.blocks[0], 'freq_filter_real'):
            print(f'  Frequency filter shape: {model.blocks[0].freq_filter_real.shape}')
    
    # Hybrid
    cfg = configs['fnm-hybrid']
    model = FourierNeuralMixer(cfg)
    total = sum(p.numel() for p in model.parameters())
    print(f'\nfnm-hybrid: {total:,} params ({total/1e6:.2f}M)')
    print(f'  Fourier layers: {cfg.n_layers//2}, Conv layers: {cfg.n_layers//2}')
