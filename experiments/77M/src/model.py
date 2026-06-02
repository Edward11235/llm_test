"""
50M Parameter GPT-2 style model with NF4 quantization support
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import GPT2Config, GPT2Model
import bitsandbytes as bnb


class QuantizedLinear(nn.Module):
    """
    Linear layer with NF4 quantization using bitsandbytes
    """
    def __init__(self, in_features, out_features, bias=True, use_nf4=True):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        
        if use_nf4:
            # NF4 quantized linear layer (updated API)
            self.linear = bnb.nn.Linear4bit(
                in_features,
                out_features,
                bias=bias,
                quant_type="nf4",
                compute_dtype=torch.bfloat16  # Use BF16 for computation
            )
        else:
            # Standard FP16 linear layer
            self.linear = nn.Linear(in_features, out_features, bias=bias)
    
    def forward(self, x):
        return self.linear(x)


class AttentionBlock(nn.Module):
    """
    Multi-head self-attention with NF4 quantized projections
    """
    def __init__(self, config):
        super().__init__()
        self.n_head = config.n_head
        self.n_embd = config.n_embd
        self.head_dim = self.n_embd // self.n_head
        
        # Quantized attention projections
        self.c_attn = QuantizedLinear(self.n_embd, 3 * self.n_embd, use_nf4=config.use_nf4)
        self.c_proj = QuantizedLinear(self.n_embd, self.n_embd, use_nf4=config.use_nf4)
        
        # Layer normalization (keep in FP16 for stability)
        self.ln_1 = nn.LayerNorm(self.n_embd)
        
        # Dropout
        self.attn_dropout = nn.Dropout(0.1)
        self.resid_dropout = nn.Dropout(0.1)
        
        # Causal mask
        self.register_buffer(
            "mask",
            torch.tril(torch.ones(config.n_positions, config.n_positions))
            .view(1, 1, config.n_positions, config.n_positions)
        )
    
    def forward(self, x):
        B, T, C = x.size()
        
        # Layer norm
        h = self.ln_1(x)
        
        # Attention projections
        qkv = self.c_attn(h)
        q, k, v = qkv.split(self.n_embd, dim=2)
        
        # Reshape for multi-head attention
        q = q.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        
        # Attention scores
        att = (q @ k.transpose(-2, -1)) * (1.0 / (self.head_dim ** 0.5))
        att = att.masked_fill(self.mask[:, :, :T, :T] == 0, float('-inf'))
        att = F.softmax(att, dim=-1)
        att = self.attn_dropout(att)
        
        # Attention output
        y = att @ v
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        
        # Output projection
        y = self.resid_dropout(self.c_proj(y))
        
        return x + y


class MLPBlock(nn.Module):
    """
    MLP block with NF4 quantized layers
    """
    def __init__(self, config):
        super().__init__()
        self.n_embd = config.n_embd
        self.n_inner = config.n_inner
        
        # Layer norm (FP16)
        self.ln_2 = nn.LayerNorm(self.n_embd)
        
        # Quantized MLP layers
        self.c_fc = QuantizedLinear(self.n_embd, self.n_inner, use_nf4=config.use_nf4)
        self.c_proj = QuantizedLinear(self.n_inner, self.n_embd, use_nf4=config.use_nf4)
        
        # Activation and dropout
        self.act = nn.GELU()
        self.dropout = nn.Dropout(0.1)
    
    def forward(self, x):
        h = self.ln_2(x)
        h = self.c_fc(h)
        h = self.act(h)
        h = self.c_proj(h)
        h = self.dropout(h)
        return x + h


class TransformerBlock(nn.Module):
    """
    Single transformer block (attention + MLP)
    """
    def __init__(self, config):
        super().__init__()
        self.attn = AttentionBlock(config)
        self.mlp = MLPBlock(config)
    
    def forward(self, x):
        x = self.attn(x)
        x = self.mlp(x)
        return x


class GPT50M(nn.Module):
    """
    50M parameter GPT model with NF4 quantization
    """
    def __init__(self, config):
        super().__init__()
        self.config = config
        
        # Token and position embeddings (keep in FP16 for stability)
        self.wte = nn.Embedding(config.vocab_size, config.n_embd)
        self.wpe = nn.Embedding(config.n_positions, config.n_embd)
        self.drop = nn.Dropout(0.1)
        
        # Transformer blocks
        self.blocks = nn.ModuleList([
            TransformerBlock(config) for _ in range(config.n_layer)
        ])
        
        # Final layer norm
        self.ln_f = nn.LayerNorm(config.n_embd)
        
        # Output projection (quantized)
        self.lm_head = QuantizedLinear(
            config.n_embd, 
            config.vocab_size, 
            bias=False, 
            use_nf4=config.use_nf4
        )
        
        # Initialize weights
        self.apply(self._init_weights)
        
        # Calculate parameter count
        self._count_parameters()
    
    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, nn.LayerNorm):
            torch.nn.init.zeros_(module.bias)
            torch.nn.init.ones_(module.weight)
    
    def _count_parameters(self):
        total = 0
        quantized = 0
        
        for name, param in self.named_parameters():
            if param is not None:
                total += param.numel()
        
        # Count quantized parameters (stored in 4-bit)
        for module in self.modules():
            if isinstance(module, QuantizedLinear):
                quantized += module.in_features * module.out_features
        
        print(f"Total parameters (FP16): {total:,}")
        print(f"Quantized parameters (NF4): {quantized:,}")
        print(f"Effective parameter count: ~{total:,} (50M target)")
    
    def forward(self, input_ids, labels=None):
        B, T = input_ids.size()
        
        # Get embeddings
        tok_emb = self.wte(input_ids)
        pos = torch.arange(0, T, dtype=torch.long, device=input_ids.device)
        pos_emb = self.wpe(pos)
        x = self.drop(tok_emb + pos_emb)
        
        # Transformer blocks
        for block in self.blocks:
            x = block(x)
        
        # Final layer norm
        x = self.ln_f(x)
        
        # Language model head
        logits = self.lm_head(x)
        
        # Calculate loss if labels provided
        loss = None
        if labels is not None:
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                labels.view(-1),
                ignore_index=-100
            )
        
        return {"loss": loss, "logits": logits}
    
    def generate(self, input_ids, max_new_tokens=100, temperature=1.0, top_k=50):
        """
        Simple text generation
        """
        for _ in range(max_new_tokens):
            # Get logits for last token
            outputs = self.forward(input_ids)
            logits = outputs["logits"][:, -1, :]
            
            # Apply temperature
            logits = logits / temperature
            
            # Top-k filtering
            if top_k > 0:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = float('-inf')
            
            # Sample
            probs = F.softmax(logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)
            
            # Append
            input_ids = torch.cat([input_ids, next_token], dim=1)
        
        return input_ids


def create_model(config):
    """
    Create 50M parameter model with NF4 quantization
    """
    model = GPT50M(config)
    
    # Note: gradient checkpointing not needed for this custom implementation
    # Memory is already optimized via NF4 quantization
    
    return model


if __name__ == "__main__":
    # Test model creation
    from config import Config
    
    print("Creating 50M parameter model with NF4 quantization...")
    model = create_model(Config)
    
    # Move to CUDA first (required for NF4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Moving model to {device}...")
    model = model.to(device)
    
    # Test forward pass
    print("\nTesting forward pass...")
    test_input = torch.randint(0, Config.vocab_size, (2, 128)).to(device)
    outputs = model(test_input)
    
    print(f"Input shape: {test_input.shape}")
    print(f"Logits shape: {outputs['logits'].shape}")
    print(f"Model created successfully!")