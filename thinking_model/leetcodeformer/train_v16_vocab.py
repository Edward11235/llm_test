"""
train_v16_small_vocab.py — Use 1024-token vocabulary to free backbone params.

Key insight: the 8192 vocab costs 4.19M in embedding (25% of budget).
A 1024 vocab costs only 0.52M, freeing 3.67M for the backbone.
The model can't memorize whole tokens like 'enumerate' — it must learn
to compose 'enum' + 'erate' from subwords. This forces generalization.

Also: smaller vocab means the lm_head is smaller, saving more params
for the actual computation.
"""
import sys, math, time, random, json, os, torch, torch.nn.functional as F
sys.path.insert(0, 'experiments/tinycoder')
sys.path.insert(0, 'experiments/leetcodeformer')

import importlib.util

# First, test if we can train a smaller tokenizer
# For now, let's just modify the model to use a smaller vocab
# We'll take the first 1024 tokens of the current 8192 tokenizer

spec_t = importlib.util.spec_from_file_location('tok', 'experiments/tinycoder/tokenizer.py')
tm = importlib.util.module_from_spec(spec_t); spec_t.loader.exec_module(tm)
orig_tok = tm.TinyCoderTokenizer()

print(f'Original vocab: {orig_tok.vocab_size}')

# =====================================================================
# Create a wrapper that maps to a 1024-token vocab
# =====================================================================

SMALL_VOCAB = 1024

# Get the most common tokens
# Tokenizer has tokenizer.json with vocab
import json
with open('experiments/tinycoder/tokenizer.json', 'r') as f:
    tokenizer_data = json.load(f)

# Get vocab sorted by frequency (if available) or just take first 1024
vocab = tokenizer_data.get('model', {}).get('vocab', {})
# vocab is dict: {token: id}
# We'll keep tokens with IDs 0-1023 (the most common ones)
kept_ids = set(range(min(SMALL_VOCAB, len(vocab))))
print(f'Keeping {len(kept_ids)} tokens')

# Build a lookup: original_id → new_id (0-1023) or -1 for OOV
id_map = {}
for i in range(SMALL_VOCAB):
    id_map[i] = i
for i in range(SMALL_VOCAB, max(vocab.values()) + 1):
    id_map[i] = -1  # out of vocabulary

# =====================================================================
# Build model with small vocab
# =====================================================================

# We need a custom model with vocab=1024
# Instead of modifying the LeetCodeFormer, let's build a wrapper

class SmallVocabModel(torch.nn.Module):
    """Wrapper that maps 1024-vocab to LeetCodeFormer's 8192-vocab."""
    
    def __init__(self, base_model, id_map_tensor):
        super().__init__()
        self.base = base_model
        self.register_buffer('id_map', id_map_tensor)
    
    def forward(self, x, targets=None):
        # x has tokens 0-1023, map to original vocab (or 0 for OOV)
        x_orig = self.id_map[x.clamp(0, SMALL_VOCAB-1)]
        if targets is not None:
            return self.base(x_orig, targets=targets)
        return self.base(x_orig)
    
    @torch.no_grad()
    def generate(self, x, max_new=100, temp=0.5, top_k=20):
        for _ in range(max_new):
            if x.size(1) > 1024: x = x[:, -1024:]
            x_orig = self.id_map[x.clamp(0, SMALL_VOCAB-1)]
            logits = self.base(x_orig)
            logits = logits[:, -1, :]
            
            # Map logits back to small vocab
            # Take the max logit over tokens that map to each small vocab id
            small_logits = []
            for i in range(SMALL_VOCAB):
                orig_ids = [oid for oid, nid in id_map.items() if nid == i]
                if orig_ids:
                    small_logits.append(logits[:, orig_ids].max(dim=-1, keepdim=True)[0])
                else:
                    small_logits.append(torch.full((logits.size(0), 1), -float('inf'), device=logits.device))
            
            logits_small = torch.cat(small_logits, dim=-1)
            
            if top_k > 0:
                vals, _ = torch.topk(logits_small, top_k)
                logits_small[logits_small < vals[:, -1:]] = -float('inf')
            
            probs = F.softmax(logits_small / temp, dim=-1)
            next_token = torch.multinomial(probs, 1)
            x = torch.cat([x, next_token], dim=1)
        return x

# But wait — this approach is complex and the id_map has many collisions.
# Multiple original tokens map to the same small vocab id, which means
# the model can't distinguish them. This will HURT performance, not help.

print('\nThis approach has a fundamental issue: token collision.')
print('Multiple original tokens share the same small-vocab ID.')
print('The model CANNOT distinguish between them.')

# Let me count collisions
from collections import Counter
small_ids = []
for oid in range(min(SMALL_VOCAB, len(vocab))):
    small_ids.append(oid)
for oid in range(SMALL_VOCAB, max(vocab.values()) + 1):
    small_ids.append(-1)  # OOV

collisions = Counter(list(id_map.values()))
oov_count = sum(1 for v in id_map.values() if v == -1)
print(f'OOV tokens: {oov_count}')
print(f'Collisions: {sum(c for k, c in collisions.items() if k >= 0 and c > 1)}')

# This approach won't work well due to collisions.
# The right way: train a new tokenizer with vocab=1024.
# Let me check if we can do that easily.

print('\nNeed to train a new tokenizer with vocab=1024.')
print('This requires the tokenizer library (tiktoken/tokenizers).')

# Check if we can train a new tokenizer
try:
    from tokenizers import Tokenizer, trainers, models, pre_tokenizers, decoders
    print('tokenizers library available! Can train new tokenizer.')
except ImportError:
    print('tokenizers library NOT available.')
