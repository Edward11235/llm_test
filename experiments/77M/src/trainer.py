"""
Training loop for 50M parameter LLM with NF4 quantization
"""

import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.cuda.amp import autocast, GradScaler
import wandb
from tqdm import tqdm
import os
import sys

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from config import Config
from model import create_model
from dataset import create_dataloader
from tokenizer import load_tokenizer


class Trainer:
    def __init__(self, config):
        self.config = config
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        print(f"Using device: {self.device}")
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
        
        # Initialize model
        print("\nInitializing model with NF4 quantization...")
        self.model = create_model(config).to(self.device)
        
        # Initialize tokenizer
        self.tokenizer = load_tokenizer(config.tokenizer_path)
        
        # Initialize optimizer
        self.optimizer = AdamW(
            self.model.parameters(),
            lr=config.learning_rate,
            betas=(config.adam_beta1, config.adam_beta2),
            weight_decay=config.weight_decay
        )
        
        # Learning rate scheduler
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer,
            T_max=config.max_steps,
            eta_min=config.min_lr
        )
        
        # Gradient scaler for mixed precision
        self.scaler = GradScaler()
        
        # Training state
        self.global_step = 0
        self.best_loss = float('inf')
        
        # Initialize wandb
        if config.use_wandb:
            wandb.init(
                project=config.wandb_project,
                config=vars(config)
            )
    
    def train(self, train_loader, val_loader=None):
        """
        Main training loop
        """
        print(f"\nStarting training...")
        print(f"Total steps: {self.config.max_steps}")
        print(f"Warmup steps: {self.config.warmup_steps}")
        print(f"Effective batch size: {self.config.effective_batch_size}")
        
        self.model.train()
        
        # Training loop
        pbar = tqdm(total=self.config.max_steps, desc="Training")
        
        while self.global_step < self.config.max_steps:
            for batch_idx, (inputs, targets) in enumerate(train_loader):
                # Move to device
                inputs = inputs.to(self.device)
                targets = targets.to(self.device)
                
                # Forward pass with mixed precision
                with autocast(dtype=torch.bfloat16):
                    outputs = self.model(inputs, labels=targets)
                    loss = outputs["loss"]
                
                # Scale loss for gradient accumulation
                loss = loss / self.config.gradient_accumulation_steps
                
                # Backward pass
                self.scaler.scale(loss).backward()
                
                # Gradient accumulation
                if (batch_idx + 1) % self.config.gradient_accumulation_steps == 0:
                    # Gradient clipping
                    self.scaler.unscale_(self.optimizer)
                    torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(),
                        max_norm=1.0
                    )
                    
                    # Optimizer step
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                    self.optimizer.zero_grad()
                    
                    # Learning rate warmup
                    if self.global_step < self.config.warmup_steps:
                        lr = self.config.learning_rate * (self.global_step / self.config.warmup_steps)
                        for param_group in self.optimizer.param_groups:
                            param_group['lr'] = lr
                    else:
                        self.scheduler.step()
                    
                    # Logging
                    current_lr = self.optimizer.param_groups[0]['lr']
                    
                    if self.global_step % 100 == 0:
                        # Get actual loss (not scaled)
                        actual_loss = loss.item() * self.config.gradient_accumulation_steps
                        
                        print(f"\nStep {self.global_step}: loss={actual_loss:.4f}, lr={current_lr:.6f}")
                        
                        if self.config.use_wandb:
                            wandb.log({
                                "train/loss": actual_loss,
                                "train/lr": current_lr,
                                "train/step": self.global_step
                            })
                    
                    # Evaluation
                    if val_loader and self.global_step % self.config.eval_every == 0:
                        val_loss = self.evaluate(val_loader)
                        print(f"\nValidation loss: {val_loss:.4f}")
                        
                        if self.config.use_wandb:
                            wandb.log({
                                "val/loss": val_loss,
                                "val/step": self.global_step
                            })
                        
                        # Save best model
                        if val_loss < self.best_loss:
                            self.best_loss = val_loss
                            self.save_checkpoint("best_model")
                    
                    # Save checkpoint
                    if self.global_step % self.config.save_every == 0:
                        self.save_checkpoint(f"step_{self.global_step}")
                    
                    self.global_step += 1
                    pbar.update(1)
                    
                    if self.global_step >= self.config.max_steps:
                        break
        
        pbar.close()
        
        # Save final model
        self.save_checkpoint("final_model")
        
        print("\nTraining complete!")
        
        if self.config.use_wandb:
            wandb.finish()
    
    def evaluate(self, dataloader):
        """
        Evaluate model on validation set
        """
        self.model.eval()
        total_loss = 0
        num_batches = 0
        
        with torch.no_grad():
            for inputs, targets in dataloader:
                inputs = inputs.to(self.device)
                targets = targets.to(self.device)
                
                with autocast(dtype=torch.bfloat16):
                    outputs = self.model(inputs, labels=targets)
                    total_loss += outputs["loss"].item()
                    num_batches += 1
                
                # Only evaluate on subset
                if num_batches >= 100:
                    break
        
        self.model.train()
        return total_loss / num_batches
    
    def save_checkpoint(self, name):
        """
        Save model checkpoint
        """
        checkpoint_path = os.path.join(self.config.checkpoint_dir, name)
        os.makedirs(checkpoint_path, exist_ok=True)
        
        # Save model state
        torch.save(
            self.model.state_dict(),
            os.path.join(checkpoint_path, "model.pt")
        )
        
        # Save optimizer state
        torch.save(
            self.optimizer.state_dict(),
            os.path.join(checkpoint_path, "optimizer.pt")
        )
        
        # Save training state
        torch.save(
            {
                "global_step": self.global_step,
                "best_loss": self.best_loss,
                "config": vars(self.config)
            },
            os.path.join(checkpoint_path, "training_state.pt")
        )
        
        print(f"Saved checkpoint: {checkpoint_path}")
    
    def load_checkpoint(self, checkpoint_path):
        """
        Load model from checkpoint
        """
        # Load model state
        self.model.load_state_dict(
            torch.load(os.path.join(checkpoint_path, "model.pt"))
        )
        
        # Load optimizer state
        self.optimizer.load_state_dict(
            torch.load(os.path.join(checkpoint_path, "optimizer.pt"))
        )
        
        # Load training state
        state = torch.load(os.path.join(checkpoint_path, "training_state.pt"))
        self.global_step = state["global_step"]
        self.best_loss = state["best_loss"]
        
        print(f"Loaded checkpoint from step {self.global_step}")


def main():
    """
    Main training entry point
    """
    config = Config()
    
    # Check for existing data
    data_path = os.path.join(config.data_dir, "train_tokens.npy")
    
    if not os.path.exists(data_path):
        print("ERROR: No training data found!")
        print("Please run data preparation first:")
        print("  python prepare_data.py")
        return
    
    # Create dataloaders
    print("Creating dataloaders...")
    train_loader = create_dataloader(
        data_path,
        load_tokenizer(config.tokenizer_path),
        batch_size=config.batch_size,
        block_size=config.n_positions
    )
    
    # Initialize trainer
    trainer = Trainer(config)
    
    # Start training
    trainer.train(train_loader)
    
    print("\nDone! Model saved to:", config.model_path)


if __name__ == "__main__":
    main()