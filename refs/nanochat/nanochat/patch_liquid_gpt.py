#!/usr/bin/env python3
"""
Patch to add Liquid AI Gated Conv Hybrid architecture to nanochat's GPT.

Usage:
    python patch_liquid_gpt.py    # applies the patch
    python patch_liquid_gpt.py --check  # verifies it's applied
"""
import os, sys

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
GPT_PATH = os.path.join(SCRIPT_DIR, 'nanochat/gpt.py')

# The GatedConvBlock class to inject after CausalSelfAttention
GATED_CONV_BLOCK = '''
class GatedConvBlock(nn.Module):
    """Liquid AI-style gated short convolution block (LFM2).
    
    From LFM2 Technical Report (Liquid AI, Nov 2025):
    Gated short convolution with input-dependent gating.
    
    Architecture:
        (B, C, h_tilde) = Linear(x)     # split into 3 parts
        y = sigmoid(B) * h_tilde         # input gate
        z = Conv1D_k(y)                  # depthwise causal conv
        o = sigmoid(C) * z               # output gate
        return Linear_out(o)
    
    Interface matches CausalSelfAttention for drop-in replacement.
    """

    def __init__(self, config, layer_idx):
        super().__init__()
        self.layer_idx = layer_idx
        n_embd = config.n_embd
        kernel_size = getattr(config, 'conv_kernel_size', 3)

        # Projection: n_embd -> 3*n_embd (B, C, h_tilde)
        self.c_fc = nn.Linear(n_embd, 3 * n_embd, bias=False)
        # Depthwise causal conv1d along sequence dimension
        # padding = kernel_size - 1, then slice first T for causality
        self.conv = nn.Conv1d(n_embd, n_embd, kernel_size=kernel_size,
                              padding=kernel_size - 1, groups=n_embd, bias=False)
        # Output projection
        self.c_proj = nn.Linear(n_embd, n_embd, bias=False)

    def forward(self, x, ve=None, cos_sin=None, window_size=None, kv_cache=None):
        B, T, C = x.shape

        # Linear projection and split into 3 gates
        x_proj = self.c_fc(x)  # (B, T, 3C)
        B_gate, C_gate, h_tilde = x_proj.chunk(3, dim=-1)

        # Input gate: y = sigmoid(B) * h_tilde
        y = torch.sigmoid(B_gate) * h_tilde

        # Causal depthwise conv along sequence
        y = y.permute(0, 2, 1)        # (B, C, T) for Conv1d
        y = self.conv(y)               # (B, C, T + padding - (k-1)) = (B, C, T + k - 1)
        y = y[:, :, :T]                # slice for causality: first T outputs
        y = y.permute(0, 2, 1)        # (B, T, C)

        # Output gate: z = sigmoid(C) * conv_result
        z = torch.sigmoid(C_gate) * y

        # Output projection
        o = self.c_proj(z)
        return o
'''


def check_patch():
    """Check if the patch is already applied."""
    with open(GPT_PATH) as f:
        content = f.read()
    if 'class GatedConvBlock' in content:
        print("GatedConvBlock already present in gpt.py")
        return True
    print("GatedConvBlock NOT found in gpt.py")
    return False


def apply_patch():
    """Apply GatedConvBlock to gpt.py."""
    with open(GPT_PATH) as f:
        content = f.read()

    if 'class GatedConvBlock' in content:
        print("Already patched.")
        return True

    # Find insertion point: after CausalSelfAttention class and MLP class,
    # before the Block class
    # Look for "class Block" and insert before it
    insert_marker = "class Block(nn.Module):"
    assert insert_marker in content, f"Could not find '{insert_marker}' in gpt.py"
    
    # Insert GatedConvBlock before Block class
    new_content = content.replace(
        insert_marker,
        GATED_CONV_BLOCK.strip() + '\n\n\n' + insert_marker,
        1
    )

    # Modify Block.__init__ to support hybrid arch
    # Find: "self.attn = CausalSelfAttention(config, layer_idx)"
    old_attn = "        self.attn = CausalSelfAttention(config, layer_idx)"
    new_attn = '''        # Support hybrid arch: GatedConvBlock for conv layers, CausalSelfAttention for attn layers
        if hasattr(config, 'hybrid_layout') and config.hybrid_layout:
            # hybrid_layout is a string: 'C' = conv, 'A' = attention, tiled across layers
            layout = config.hybrid_layout
            layer_char = layout[layer_idx % len(layout)]
            if layer_char == 'C':
                self.attn = GatedConvBlock(config, layer_idx)
            else:
                self.attn = CausalSelfAttention(config, layer_idx)
        else:
            self.attn = CausalSelfAttention(config, layer_idx)'''
    assert old_attn in new_content, f"Could not find CausalSelfAttention assignment"
    new_content = new_content.replace(old_attn, new_attn, 1)

    # Modify init_weights to handle GatedConvBlock
    # In init_weights, we need to add initialization for conv blocks
    # The existing code does:
    #   torch.nn.init.uniform_(block.attn.c_q.weight, -s, s)
    #   ...
    #   torch.nn.init.zeros_(block.attn.c_proj.weight)
    # We need to handle conv blocks differently
    
    # Add conv block init after the attn init section
    old_init_attn = "for block in self.transformer.h:"
    new_init_attn = '''for block in self.transformer.h:
            if isinstance(block.attn, GatedConvBlock):
                # Conv block init
                torch.nn.init.uniform_(block.attn.c_fc.weight, -s, s)
                torch.nn.init.zeros_(block.attn.c_proj.weight)
                # Conv1d weights: uniform init
                torch.nn.init.uniform_(block.attn.conv.weight, -s * 0.1, s * 0.1)
                continue'''
    new_content = new_content.replace(old_init_attn, new_init_attn, 1)

    with open(GPT_PATH, 'w') as f:
        f.write(new_content)

    print("Patch applied successfully!")
    return True


if __name__ == '__main__':
    if '--check' in sys.argv:
        check_patch()
    else:
        apply_patch()
