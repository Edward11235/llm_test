"""
SmolLM-Corpus dataset loader - Fineweb-Edu + Cosmopedia v2
High-quality educational data for 50M parameter LLM
"""

import torch
from torch.utils.data import Dataset, DataLoader, IterableDataset
from transformers import GPT2Tokenizer
import numpy as np
import os
import time
from datasets import load_dataset, interleave_datasets
from tqdm import tqdm


class SmolLMCorpusDataset(IterableDataset):
    """
    Streaming dataset for SmolLM-Corpus (Fineweb-Edu + Cosmopedia v2)
    """
    def __init__(self, tokenizer, max_tokens=2_500_000_000, split="train", 
                 use_mixed=True, fineweb_ratio=0.5, cache_dir="data/cache"):
        self.tokenizer = tokenizer
        self.max_tokens = max_tokens
        self.split = split
        self.use_mixed = use_mixed
        self.fineweb_ratio = fineweb_ratio
        self.cache_dir = cache_dir
        
        os.makedirs(cache_dir, exist_ok=True)
        
        print(f"Loading SmolLM-Corpus...")
        print(f"  Max tokens: {max_tokens:,}")
        print(f"  Mixed mode: {use_mixed}")
        
        # Load datasets
        self._load_datasets()
    
    def _load_datasets(self):
        """
        Load Fineweb-Edu and Cosmopedia v2 from SmolLM-Corpus
        """
        if self.use_mixed:
            # Load both datasets with streaming
            print("  Loading Fineweb-Edu...")
            fineweb = load_dataset(
                "HuggingFaceTB/SmolLM-Corpus",
                "fineweb-edu-dedup",
                split=self.split,
                streaming=True,
                trust_remote_code=True,
                cache_dir=self.cache_dir
            )
            
            print("  Loading Cosmopedia v2...")
            cosmopedia = load_dataset(
                "HuggingFaceTB/SmolLM-Corpus",
                "cosmopedia-v2",
                split=self.split,
                streaming=True,
                trust_remote_code=True,
                cache_dir=self.cache_dir
            )
            
            # Interleave with specified ratios
            self.dataset = interleave_datasets(
                [fineweb, cosmopedia],
                probabilities=[self.fineweb_ratio, 1 - self.fineweb_ratio],
                seed=42
            )
            
            print(f"  Mixed: {self.fineweb_ratio*100:.0f}% Fineweb-Edu + {(1-self.fineweb_ratio)*100:.0f}% Cosmopedia")
        else:
            # Load only Fineweb-Edu
            print("  Loading Fineweb-Edu only...")
            self.dataset = load_dataset(
                "HuggingFaceTB/SmolLM-Corpus",
                "fineweb-edu-dedup",
                split=self.split,
                streaming=True,
                trust_remote_code=True,
                cache_dir=self.cache_dir
            )
    
    def __iter__(self):
        """
        Iterate over tokenized examples
        """
        total_tokens = 0
        
        for example in self.dataset:
            # Get text
            text = example.get("text", "")
            
            # Skip empty
            if len(text) < 50:
                continue
            
            # Tokenize
            tokens = self.tokenizer.encode(text)
            
            # Update count
            total_tokens += len(tokens)
            
            # Yield tokens
            yield tokens
            
            # Stop when we have enough
            if total_tokens >= self.max_tokens:
                print(f"\n  Reached target: {total_tokens:,} tokens")
                break


class TokenizedDataset(Dataset):
    """
    Dataset for pre-tokenized data (saved to disk)
    """
    def __init__(self, data_path, block_size=2048):
        self.block_size = block_size
        
        print(f"Loading tokenized data from {data_path}...")
        self.data = np.load(data_path, allow_pickle=True)
        print(f"  Loaded {len(self.data):,} tokens")
    
    def __len__(self):
        return (len(self.data) - 1) // self.block_size
    
    def __getitem__(self, idx):
        start = idx * self.block_size
        end = start + self.block_size
        
        x = torch.tensor(self.data[start:end], dtype=torch.long)
        y = torch.tensor(self.data[start+1:end+1], dtype=torch.long)
        
        return x, y


def prepare_and_save_dataset(config, output_path="data/train_tokens.npy"):
    """
    Download and tokenize SmolLM-Corpus, save to disk
    """
    tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
    tokenizer.pad_token = tokenizer.eos_token
    
    print("=" * 60)
    print("PREPARING SmolLM-Corpus DATASET")
    print("=" * 60)
    
    # Create streaming dataset
    stream_dataset = SmolLMCorpusDataset(
        tokenizer=tokenizer,
        max_tokens=config.max_tokens,
        use_mixed=config.use_mixed_data,
        fineweb_ratio=config.fineweb_ratio,
        cache_dir=config.cache_dir
    )
    
    # Collect tokens in chunks to minimize RAM usage
    chunk_size = 50_000_000  # 50M tokens per chunk (~200MB)
    chunk_tokens = []
    total_tokens = 0
    chunk_num = 0
    temp_dir = os.path.join(os.path.dirname(output_path), "temp_chunks")
    os.makedirs(temp_dir, exist_ok=True)
    
    # Progress tracking
    target_tokens = config.max_tokens
    start_time = time.time()
    
    print(f"\nTarget: {target_tokens:,} tokens")
    print("Tokenizing and collecting in chunks...\n")
    
    # Create progress bar with token count and time estimate
    pbar = tqdm(total=target_tokens, unit='tokens', unit_scale=True, 
                desc="Processing", ncols=100)
    
    for tokens in stream_dataset:
        chunk_tokens.extend(tokens)
        total_tokens += len(tokens)
        pbar.update(len(tokens))
        
        # Update progress bar description with time estimate
        elapsed = time.time() - start_time
        if total_tokens > 0:
            tokens_per_sec = total_tokens / elapsed
            remaining_tokens = target_tokens - total_tokens
            eta_seconds = remaining_tokens / tokens_per_sec if tokens_per_sec > 0 else 0
            eta_str = f"ETA: {int(eta_seconds//60)}m {int(eta_seconds%60)}s"
            pbar.set_postfix_str(f"{tokens_per_sec/1e6:.2f}M tok/s | {eta_str}")
        
        # Save chunk to disk when full
        if len(chunk_tokens) >= chunk_size:
            chunk_path = os.path.join(temp_dir, f"chunk_{chunk_num:04d}.npy")
            np.save(chunk_path, np.array(chunk_tokens, dtype=np.int32))
            pbar.write(f"  Saved chunk {chunk_num}: {len(chunk_tokens):,} tokens (RAM freed)")
            chunk_tokens = []  # Clear RAM
            chunk_num += 1
    
    pbar.close()
    
    # Save final partial chunk
    if chunk_tokens:
        chunk_path = os.path.join(temp_dir, f"chunk_{chunk_num:04d}.npy")
        np.save(chunk_path, np.array(chunk_tokens, dtype=np.int32))
        print(f"  Saved final chunk {chunk_num}: {len(chunk_tokens):,} tokens")
    
    # Merge all chunks into final file
    print(f"\nMerging {chunk_num + 1} chunks into {output_path}...")
    all_tokens = []
    for i in tqdm(range(chunk_num + 1), desc="Merging chunks", ncols=100):
        chunk_path = os.path.join(temp_dir, f"chunk_{i:04d}.npy")
        all_tokens.append(np.load(chunk_path))
        os.remove(chunk_path)  # Clean up immediately
    
    os.rmdir(temp_dir)
    final_tokens = np.concatenate(all_tokens)
    np.save(output_path, final_tokens)
    
    elapsed_total = time.time() - start_time
    print(f"\nDone! Total tokens: {len(final_tokens):,}")
    print(f"Total time: {int(elapsed_total//60)}m {int(elapsed_total%60)}s")
    print(f"Average speed: {len(final_tokens)/elapsed_total/1e6:.2f}M tokens/sec")
    
    return len(all_tokens)


def create_streaming_dataloader(config, tokenizer):
    """
    Create streaming dataloader (no disk save)
    """
    stream_dataset = SmolLMCorpusDataset(
        tokenizer=tokenizer,
        max_tokens=config.max_tokens,
        use_mixed=config.use_mixed_data,
        fineweb_ratio=config.fineweb_ratio,
        cache_dir=config.cache_dir
    )
    
    # Batch tokens dynamically
    def collate_fn(batch):
        # batch is list of token lists
        # Pad to same length
        max_len = min(max(len(t) for t in batch), config.n_positions)
        
        input_ids = []
        labels = []
        
        for tokens in batch:
            # Truncate or pad
            if len(tokens) > max_len:
                tokens = tokens[:max_len]
            
            # Pad
            padded = tokens + [tokenizer.pad_token_id] * (max_len - len(tokens))
            
            input_ids.append(padded[:-1])
            labels.append(padded[1:])
        
        return (
            torch.tensor(input_ids, dtype=torch.long),
            torch.tensor(labels, dtype=torch.long)
        )
    
    dataloader = DataLoader(
        stream_dataset,
        batch_size=config.batch_size,
        collate_fn=collate_fn,
        num_workers=0  # Streaming requires 0
    )
    
    return dataloader


def create_dataloader(data_path, tokenizer, batch_size=16, block_size=2048, shuffle=True):
    """
    Create DataLoader from saved tokenized data
    """
    dataset = TokenizedDataset(data_path, block_size)
    
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=4,
        pin_memory=True
    )
    
    print(f"Dataset: {len(dataset):,} examples")
    print(f"Batch size: {batch_size}")
    print(f"Total batches: {len(dataloader):,}")
    
    return dataloader


if __name__ == "__main__":
    # Test dataset loading
    from config import Config
    
    config = Config()
    tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
    
    print("Testing SmolLM-Corpus loading...")
    
    # Test streaming
    dataset = SmolLMCorpusDataset(
        tokenizer=tokenizer,
        max_tokens=100_000,  # Small test
        use_mixed=True
    )
    
    # Get first few examples
    count = 0
    for tokens in dataset:
        count += 1
        print(f"Example {count}: {len(tokens)} tokens")
        if count >= 5:
            break
    
    print("\nDataset test passed!")