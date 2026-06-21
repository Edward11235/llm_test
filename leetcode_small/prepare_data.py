#!/usr/bin/env python3
"""
leetcode_small/prepare_data.py — Download and prepare Python code dataset.

Downloads LeetCode + CodeParrot, normalizes variables, tokenizes,
and saves as .pt files for fast training.
"""

import os, sys, random, pickle, time
from typing import List

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from tokenizer import LeetCodeTokenizer, normalize_variables, BOS_ID, EOS_ID, PAD_ID

# ---------------------------------------------------------------------------
# Download
# ---------------------------------------------------------------------------

def download_leetcode():
    """Download LeetCode dataset from HuggingFace."""
    from datasets import load_dataset
    print("[data] Downloading LeetCode dataset...", flush=True)
    ds = load_dataset('newfacade/LeetCodeDataset', split='train')
    codes = []
    for ex in ds:
        code = ex.get('completion') or ex.get('solution') or ex.get('code') or ''
        if len(code) > 20 and ('def ' in code or 'class ' in code):
            codes.append(code)
    print(f"[data] LeetCode: {len(codes)} valid solutions")
    return codes


def download_codeparrot(n=5000):
    """Download CodeParrot Python subset."""
    from datasets import load_dataset
    print(f"[data] Downloading CodeParrot (target: {n} samples)...", flush=True)
    ds = load_dataset('codeparrot/codeparrot-clean', split='train', streaming=True)
    codes = []
    for ex in ds:
        code = ex.get('content', ex.get('code', ''))
        if not code or len(code) < 30:
            continue
        if 'def ' in code or 'import ' in code or 'class ' in code:
            codes.append(code)
            if len(codes) >= n:
                break
            if len(codes) % 1000 == 0:
                print(f"  {len(codes)}...", flush=True)
    print(f"[data] CodeParrot: {len(codes)} samples")
    return codes


# ---------------------------------------------------------------------------
# Process
# ---------------------------------------------------------------------------

def process_codes(codes: List[str], tokenizer: LeetCodeTokenizer,
                  min_tokens=10, max_tokens=1024) -> List[List[int]]:
    """
    Normalize, tokenize, and filter code samples.
    Returns list of token ID sequences.
    """
    sequences = []
    failed = 0
    total = len(codes)
    
    for i, code in enumerate(codes):
        try:
            # Normalize variable names
            norm_code, _ = normalize_variables(code)
            
            # Tokenize
            ids = tokenizer.encode(norm_code)
            
            # Filter by length
            if min_tokens <= len(ids) <= max_tokens:
                sequences.append(ids)
            else:
                failed += 1
        except Exception:
            failed += 1
        
        if (i + 1) % 2000 == 0:
            print(f"  Processed {i+1}/{total}...", flush=True)
    
    print(f"[data] Kept {len(sequences)}/{total} sequences "
          f"(filtered {failed} — too short/long or parse error)")
    return sequences


def augment_sequences(sequences: List[List[int]], n_augment=3) -> List[List[int]]:
    """
    Augment by shuffling VAR slot assignments.
    Each sequence gets n_augment-1 additional variants.
    """
    augmented = list(sequences)
    for seq in sequences:
        # Find all VAR token IDs in the sequence
        var_positions = {}
        for i, tid in enumerate(seq):
            # VAR_START is 79, BUILTIN_START is 179, so VAR tokens are 79-178
            if 79 <= tid < 179:
                var_positions.setdefault(tid, []).append(i)
        
        if len(var_positions) <= 1:
            continue
        
        # Create shuffled variants
        var_ids = sorted(var_positions.keys())
        for _ in range(n_augment - 1):
            shuffled = list(var_ids)
            random.shuffle(shuffled)
            mapping = {old: new for old, new in zip(var_ids, shuffled)}
            
            new_seq = list(seq)
            for old_id, positions in var_positions.items():
                new_id = mapping[old_id]
                for pos in positions:
                    new_seq[pos] = new_id
            
            augmented.append(new_seq)
    
    print(f"[data] Augmented: {len(sequences)} → {len(augmented)} sequences")
    return augmented


def save_sequences(sequences, out_path):
    """Save tokenized sequences to disk."""
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, 'wb') as f:
        pickle.dump(sequences, f)
    total_tokens = sum(len(s) for s in sequences)
    print(f"[data] Saved {len(sequences)} sequences ({total_tokens:,} tokens) to {out_path}")


def load_sequences(path):
    """Load tokenized sequences from disk."""
    with open(path, 'rb') as f:
        return pickle.load(f)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', default='data/sequences.pkl')
    parser.add_argument('--leetcode-only', action='store_true')
    parser.add_argument('--no-leetcode', action='store_true')
    parser.add_argument('--cp-n', type=int, default=5000, help='CodeParrot samples')
    parser.add_argument('--augment', type=int, default=3)
    parser.add_argument('--max-tokens', type=int, default=1024)
    args = parser.parse_args()
    
    t0 = time.time()
    tokenizer = LeetCodeTokenizer()
    
    all_codes = []
    
    # LeetCode
    if not args.no_leetcode:
        lc = download_leetcode()
        all_codes.extend(lc)
    
    # CodeParrot
    if not args.leetcode_only:
        cp = download_codeparrot(args.cp_n)
        all_codes.extend(cp)
    
    print(f"\n[data] Total raw codes: {len(all_codes)}")
    
    # Process
    sequences = process_codes(all_codes, tokenizer, max_tokens=args.max_tokens)
    
    # Augment  
    if args.augment > 1:
        sequences = augment_sequences(sequences, args.augment)
    
    # Shuffle
    random.shuffle(sequences)
    
    # Save
    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), args.out)
    save_sequences(sequences, out_path)
    
    elapsed = time.time() - t0
    print(f"\n[data] Done in {elapsed:.0f}s")
    print(f"[data] Run: python3 train.py --data {args.out}")


if __name__ == '__main__':
    main()
