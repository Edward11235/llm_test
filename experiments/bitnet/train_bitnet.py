#!/usr/bin/env python3
"""
BitNet Training Script - Optimized for RTX 5080
Uses W2A8 quantization (2-bit weights, 8-bit activations)

Expected training time: ~2-3 hours (faster than FP8 due to quantization)
"""

import torch
import numpy as np
import math
import argparse
from torch.utils.data import Dataset, DataLoader
from transformers import GPT2Tokenizer
import sys
import os
import glob
sys.path.append('src')
from bitnet_training import create_bitnet_model
from tqdm import tqdm

class TokenDataset(Dataset):
    def __init__(self, tokens_path, seq_len=512):
        print(f"Loading tokens from {tokens_path}...")
        self.tokens = np.load(tokens_path)
        self.seq_len = seq_len
        print(f"Loaded {len(self.tokens):,} tokens")

    def __len__(self):
        return len(self.tokens) // self.seq_len

    def __getitem__(self, idx):
        start = idx * self.seq_len
        end = start + self.seq_len + 1
        chunk = self.tokens[start:end]
        return {
            'input_ids': torch.tensor(chunk[:-1], dtype=torch.long),
            'labels': torch.tensor(chunk[1:], dtype=torch.long)
        }

def train(resume=False):
    device = torch.device("cuda")
    print(f"Using device: {device}")
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB\n")
    
    # Create model
    print("Creating BitNet model...")
    model, config = create_bitnet_model(size='50M', vocab_size=50257)
    model = model.to(device)
    model = model.to(torch.bfloat16)
    
    # Compile for speed
    print("Compiling model with torch.compile...")
    model = torch.compile(model, mode="default", dynamic=True)
    
    # Optimizer
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=3e-4,
        weight_decay=0.01,
        fused=True
    )
    
    # Scheduler
    max_steps = 152588
    warmup_steps = 2000
    
    def lr_lambda(step):
        if step < warmup_steps:
            return step / warmup_steps
        progress = (step - warmup_steps) / (max_steps - warmup_steps)
        return 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * progress))
    
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    
    # Data
    print("\nLoading data...")
    # Use absolute path to training data
    data_path = "/home/edward/Desktop/ternary_liquid_LLM_research/50M_parameter_LLM_training/data/train_tokens.npy"
    dataset = TokenDataset(data_path, seq_len=512)
    dataloader = DataLoader(
        dataset,
        batch_size=32,
        shuffle=True,
        num_workers=16,
        pin_memory=True,
        prefetch_factor=4,
        persistent_workers=True
    )
    
    accumulation_steps = 4
    
    # Output directory
    import datetime
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = f'outputs_bitnet_{timestamp}'
    os.makedirs(output_dir, exist_ok=True)
    
    losses = []
    steps = []
    
    print(f"\n{'='*60}")
    print(f"BITNET W2A8 TRAINING")
    print(f"{'='*60}")
    print(f"Training for 1 epoch ({len(dataloader)} steps)")
    print(f"Batch size: 32 × 4 = 128 effective")
    print(f"Workers: 16")
    print(f"Precision: W2A8 (2-bit weights, 8-bit activations)")
    print(f"torch.compile: ENABLED")
    print(f"{'='*60}\n")
    
    model.train()
    optimizer.zero_grad(set_to_none=True)
    
    pbar = tqdm(enumerate(dataloader), total=len(dataloader))
    
    for batch_idx, batch in pbar:
        input_ids = batch['input_ids'].to(device, non_blocking=True)
        labels = batch['labels'].to(device, non_blocking=True)
        
        # Forward
        with torch.autocast(device_type='cuda', dtype=torch.bfloat16):
            outputs = model(input_ids, labels=labels)
            loss = outputs['loss'] / accumulation_steps
        
        # Backward
        loss.backward()
        
        # Update
        if (batch_idx + 1) % accumulation_steps == 0:
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
        
        pbar.set_postfix({
            'loss': f'{loss.item() * accumulation_steps:.4f}',
            'lr': f'{scheduler.get_last_lr()[0]:.6f}',
            'it/s': f'{pbar.format_dict.get("rate", 0) or 0:.1f}'
        })
        
        # Track loss
        if (batch_idx + 1) % 100 == 0:
            losses.append(loss.item() * accumulation_steps)
            steps.append(batch_idx + 1)
        
        # Save checkpoint
        if (batch_idx + 1) % 5000 == 0:
            torch.save({
                'step': batch_idx + 1,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'loss': loss.item() * accumulation_steps
            }, f'{output_dir}/checkpoint_step_{batch_idx+1}.pt')
            print(f"\nSaved checkpoint at step {batch_idx+1}")
            
            # Plot loss
            import matplotlib
            matplotlib.use('Agg')
            import matplotlib.pyplot as plt
            
            plt.figure(figsize=(10, 6))
            plt.plot(steps, losses)
            plt.xlabel('Steps')
            plt.ylabel('Loss')
            plt.title('BitNet Training Loss')
            plt.grid(True)
            plt.savefig(f'{output_dir}/loss_curve_live.png', dpi=150)
            plt.close()
            
            import json
            with open(f'{output_dir}/loss_history.json', 'w') as f:
                json.dump({'steps': steps, 'losses': losses}, f)
    
    # Save final model
    torch.save(model.state_dict(), f'{output_dir}/final_model_bitnet.pt')
    
    print("\n✓ Training complete!")
    print(f"Model saved to: {output_dir}/final_model_bitnet.pt")

if __name__ == "__main__":
    train()